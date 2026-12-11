"""Main ML categorizer using LightGBM."""

import contextlib
import json
import pickle
import warnings
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.sparse import hstack as sparse_hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sqlalchemy.orm import Session

from ..core.config import MLConfig
from ..core.database import CategoryORM, ModelMetadataORM
from ..core.models import ModelMetrics, PredictionDetail, TransactionInput, TransactionPrediction
from .calibration import TemperatureScaler, oof_probs
from .feature_extractor import FeatureExtractor
from .human_labels import HUMAN_LABEL_WEIGHT, training_labels
from .linear_classifier import _fit_tfidf_safe, _transform_tfidf_safe
from .merchant_mapper import RULE_OVERRIDE_CONFIDENCE, MerchantMapper
from .model_identity import IncompatibleModelError, model_fingerprint, probs_by_category

SINGLE_MODEL_VERSION = "2.0"
"""Format of the saved single-model categorizer; older versions must be retrained."""


@contextlib.contextmanager
def _lgbm_predict() -> Iterator[None]:
    """Silence LightGBM's feature-name warning.

    The model is fitted and scored on plain arrays, yet LightGBM's
    scikit-learn wrapper records placeholder feature names at fit time and
    scikit-learn then warns on every array it scores. Nothing is mismatched.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="X does not have valid feature names", category=UserWarning)
        yield


class TransactionCategorizer:
    """Main ML model for transaction categorization."""

    def __init__(self, session: Session, config: MLConfig):
        self.session = session
        self.config = config
        self.feature_extractor = FeatureExtractor()
        self.merchant_mapper = MerchantMapper(session)

        # ML components — field-separated merchant and purpose TF-IDF -> SVD + type OHE
        self.char_vectorizer = TfidfVectorizer(**config.tfidf_char_params)
        self.word_vectorizer: TfidfVectorizer | None = TfidfVectorizer(**config.tfidf_word_params)
        self.svd: TruncatedSVD | None = TruncatedSVD(n_components=config.svd_n_components, random_state=42)
        self.name_char_vectorizer: TfidfVectorizer | None = TfidfVectorizer(**config.tfidf_char_params)
        self.name_word_vectorizer: TfidfVectorizer | None = TfidfVectorizer(**config.tfidf_word_params)
        self.purpose_word_vectorizer: TfidfVectorizer | None = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            max_features=1500,
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w{2,}\b",
        )
        self.name_svd: TruncatedSVD | None = TruncatedSVD(
            n_components=min(config.name_svd_components, config.svd_n_components), random_state=42
        )
        self.purpose_svd: TruncatedSVD | None = TruncatedSVD(
            n_components=min(config.purpose_svd_components, config.svd_n_components), random_state=42
        )
        self.type_encoder: OneHotEncoder | None = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self._use_separated_text = True
        self.label_encoder = LabelEncoder()
        self.classifier = LGBMClassifier(**config.lgbm_params)
        self.calibrator: TemperatureScaler | None = None
        """Temperature fitted on out-of-fold predictions; None scores raw."""

        # Model metadata
        self.feature_names: list[str] = []
        self.numerical_feature_names_: list[str] = []
        self.classes_: np.ndarray | None = None
        self._single_class = False
        self.is_trained = False
        self.model_version = SINGLE_MODEL_VERSION
        self.model_id = "untrained"

    def prepare_training_data(self) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """Prepare training data from the Human Labels and Trusted Auto-accepts.

        Fresh auto-accepts and bulk approves are left out; see
        :mod:`fafycat.ml.human_labels`.

        Returns:
            The features, the category ids, and the training weights (1 for a
            Human Label, less for a Trusted Auto-accept).
        """
        weighted = training_labels(self.session)
        transactions = [txn for txn, _ in weighted]
        weight_by_id = {txn.id: weight for txn, weight in weighted}

        if len(transactions) < self.config.min_training_samples:
            raise ValueError(
                f"Not enough training data. Need at least {self.config.min_training_samples} transactions."
            )

        # Filter out categories with too few samples for cross-validation.
        # Each class must survive both the outer train_test_split (test_size=0.2)
        # and the 5 calibration folds on the train slice, so we need
        # ceil(5 / 0.8) = 7 samples per class.
        min_samples_per_category = 7

        # Count transactions per category
        category_counts = {}
        for txn in transactions:
            category_counts[txn.category_id] = category_counts.get(txn.category_id, 0) + 1

        # Filter categories with enough samples
        valid_categories = {cat_id for cat_id, count in category_counts.items() if count >= min_samples_per_category}

        if len(valid_categories) < 2:
            raise ValueError(f"Need at least 2 categories with {min_samples_per_category}+ samples each for training.")

        # Filter transactions to only include valid categories
        filtered_transactions = [txn for txn in transactions if txn.category_id in valid_categories]

        # Log filtering results
        excluded_categories = set(category_counts.keys()) - valid_categories
        if excluded_categories:
            excluded_names = []
            for cat_id in excluded_categories:
                category = self.session.query(CategoryORM).filter(CategoryORM.id == cat_id).first()
                if category:
                    excluded_names.append(f"{category.name} ({category_counts[cat_id]} samples)")
            print(f"⚠️  Excluding categories with <{min_samples_per_category} samples: {', '.join(excluded_names)}")

        print(f"📊 Training with {len(filtered_transactions)} transactions across {len(valid_categories)} categories")

        # Convert to TransactionInput format
        txn_inputs = []
        categories = []

        for txn in filtered_transactions:
            txn_input = TransactionInput(
                date=cast(date, txn.date),
                value_date=cast(date | None, txn.value_date),
                name=str(txn.name),
                purpose=str(txn.purpose or ""),
                amount=cast(float, txn.amount),
                currency=str(txn.currency),
            )
            txn_inputs.append(txn_input)
            categories.append(txn.category_id)

        # Extract features
        features_list = self.feature_extractor.extract_batch_features(txn_inputs)

        # Convert to DataFrame
        df = pd.DataFrame(features_list)
        y = np.array(categories)
        weights = np.array([weight_by_id[txn.id] for txn in filtered_transactions])

        return df, y, weights

    def train(self, test_size: float = 0.2) -> ModelMetrics:
        """Train the categorization model."""
        print("Preparing training data...")
        X_df, y, weights = self.prepare_training_data()

        print(f"Training on {len(X_df)} transactions...")

        # Encode labels
        y_encoded = self.label_encoder.fit_transform(y)
        self.classes_ = self.label_encoder.classes_

        # Split data or use all data if test_size is 0
        if test_size == 0.0:
            # Use all data for training (no test split)
            X_train, X_test = X_df, X_df
            y_train, y_test = y_encoded, y_encoded
            w_train, w_test = weights, weights
        else:
            X_train, X_test, y_train, y_test, w_train, w_test = train_test_split(
                X_df, y_encoded, weights, test_size=test_size, stratify=y_encoded, random_state=42
            )
        # Metrics count Human Labels only: a Trusted Auto-accept would grade the model on its own Prediction.
        # With no Human Label in the split there is nothing honest to score; fall back to every row.
        human_test = w_test == HUMAN_LABEL_WEIGHT
        if human_test.any():
            X_test, y_test = X_test[human_test], y_test[human_test]

        # Prepare features
        X_train_prepared = self._prepare_features(X_train, fit=True)
        X_test_prepared = self._prepare_features(X_test, fit=False)

        print("Calibrating probabilities on out-of-fold predictions...")
        self.calibrator = self._fit_calibrator(X_train_prepared, y_train)

        print("Training LightGBM classifier...")
        self.classifier.fit(X_train_prepared, y_train, sample_weight=w_train)

        # Calculate metrics
        print("Calculating metrics...")
        metrics = self._calculate_metrics(X_test_prepared, y_test)

        # Update merchant mappings
        print("Updating merchant mappings...")
        self.merchant_mapper.update_from_transactions()

        # Save model metadata
        self._save_model_metadata(metrics)

        self.is_trained = True
        print(f"Training complete! Accuracy: {metrics.accuracy:.3f}")

        return metrics

    def fit(
        self,
        transactions: list[TransactionInput],
        labels: np.ndarray,
        *,
        calibrate: bool = True,
        sample_weight: np.ndarray | None = None,
    ) -> None:
        """Train the model on pre-split data without DB access.

        Args:
            transactions: Training rows.
            labels: Their category ids, in the same order.
            calibrate: Fit a temperature on out-of-fold predictions first. The
                ensemble passes False for its fold models, which are only ever
                read raw, and for its final model, whose temperature it fits
                itself from the same folds.
            sample_weight: Training weight per row; every row weighs 1 when None.
        """
        features_list = self.feature_extractor.extract_batch_features(transactions)
        X_df = pd.DataFrame(features_list)

        y_encoded = self.label_encoder.fit_transform(labels)
        self.classes_ = self.label_encoder.classes_
        if len(self.classes_) == 1:
            self._single_class = True
            self.calibrator = None
            self.is_trained = True
            return
        self._single_class = False

        X_prepared = self._prepare_features(X_df, fit=True)
        self.calibrator = self._fit_calibrator(X_prepared, y_encoded) if calibrate else None
        self.classifier.fit(X_prepared, y_encoded, sample_weight=sample_weight)

        self.is_trained = True

    def _fit_calibrator(self, X_prepared: np.ndarray, y_encoded: np.ndarray) -> TemperatureScaler:
        """Fit a temperature on out-of-fold predictions of fresh LightGBM models.

        A temperature fitted on the final model's own training rows would learn
        that the model is nearly always right, because on those rows it is.
        The text vectorizers and SVD are already fitted on all rows at this
        point; only the classifier is refitted per fold, as in the experiment
        this recipe comes from. The ensemble refits everything per fold.
        """
        with _lgbm_predict():
            oof = oof_probs(lambda: LGBMClassifier(**self.config.lgbm_params), X_prepared, y_encoded)
        return TemperatureScaler().fit(oof, y_encoded)

    def calibrate_probas(self, probas: np.ndarray) -> np.ndarray:
        """Apply the fitted temperature, or return ``probas`` unchanged without one."""
        return self.calibrator.predict_proba(probas) if self.calibrator is not None else probas

    @property
    def _has_combined_vectorizer(self) -> bool:
        """Check if the model uses the combined char+word+SVD pipeline."""
        return self.word_vectorizer is not None and self.svd is not None

    @staticmethod
    def _fit_svd_safe(mat: Any, target_components: int) -> tuple[TruncatedSVD | None, np.ndarray]:
        """Fit TruncatedSVD with safe component clamping for small or empty matrices."""
        n_rows, n_cols = mat.shape
        if n_cols == 0:
            return None, np.zeros((n_rows, 0), dtype=float)
        if n_cols == 1 or n_rows <= 2:
            return None, np.asarray(mat.toarray(), dtype=float)
        n_comp = min(target_components, n_cols - 1, n_rows - 1)
        if n_comp < 1:
            return None, np.asarray(mat.toarray(), dtype=float)
        svd = TruncatedSVD(n_components=n_comp, random_state=42)
        return svd, np.asarray(svd.fit_transform(mat), dtype=float)

    @staticmethod
    def _transform_svd_safe(svd: TruncatedSVD | None, mat: Any) -> np.ndarray:
        """Transform a sparse matrix through an optional TruncatedSVD."""
        if mat.shape[1] == 0:
            return np.zeros((mat.shape[0], 0), dtype=float)
        if svd is None:
            return np.asarray(mat.toarray(), dtype=float)
        return np.asarray(svd.transform(mat), dtype=float)

    def _prepare_features(self, X_df: pd.DataFrame, fit: bool = False) -> np.ndarray:
        """Prepare features for ML model."""
        # Get numerical features (pin exact training schema at transform time)
        if fit or not self.numerical_feature_names_:
            numerical_features = self.feature_extractor.get_numerical_feature_names()
            if fit:
                self.numerical_feature_names_ = list(numerical_features)
        else:
            numerical_features = self.numerical_feature_names_
        X_numerical = X_df[numerical_features].fillna(0).values

        if self._use_separated_text:
            names = X_df["merchant_clean"].fillna("").astype(str).str.lower().tolist()
            purposes = X_df["purpose_clean"].fillna("").astype(str).tolist()
            ttypes = [
                [str(tt), str(cur)]
                for tt, cur in zip(
                    X_df["transaction_type"].fillna(""),
                    X_df["currency"].fillna("EUR"),
                    strict=True,
                )
            ]
            name_dim = min(self.config.name_svd_components, self.config.svd_n_components)
            purp_dim = min(self.config.purpose_svd_components, self.config.svd_n_components)

            if fit:
                self.type_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
                X_type = np.asarray(self.type_encoder.fit_transform(ttypes), dtype=float)

                self.name_char_vectorizer, nc_mat = _fit_tfidf_safe(
                    TfidfVectorizer(**self.config.tfidf_char_params), names
                )
                self.name_word_vectorizer, nw_mat = _fit_tfidf_safe(
                    TfidfVectorizer(**self.config.tfidf_word_params), names
                )
                X_name_sparse = sparse_hstack([nc_mat, nw_mat], format="csr")
                self.name_svd, X_name = self._fit_svd_safe(X_name_sparse, name_dim)

                self.purpose_word_vectorizer, pw_mat = _fit_tfidf_safe(
                    TfidfVectorizer(
                        analyzer="word",
                        ngram_range=(1, 2),
                        min_df=2,
                        max_df=0.95,
                        max_features=1500,
                        sublinear_tf=True,
                        token_pattern=r"(?u)\b\w{2,}\b",
                    ),
                    purposes,
                )
                self.purpose_svd, X_purpose = self._fit_svd_safe(pw_mat, purp_dim)

                type_names = [
                    f"cat_{name}" for name in self.type_encoder.get_feature_names_out(["txn_type", "currency"])
                ]
                self.feature_names = (
                    numerical_features
                    + type_names
                    + [f"name_svd_{i}" for i in range(X_name.shape[1])]
                    + [f"purpose_svd_{i}" for i in range(X_purpose.shape[1])]
                )
            else:
                assert self.type_encoder is not None
                X_type = np.asarray(self.type_encoder.transform(ttypes), dtype=float)
                nc_mat = _transform_tfidf_safe(self.name_char_vectorizer, names)
                nw_mat = _transform_tfidf_safe(self.name_word_vectorizer, names)
                X_name_sparse = sparse_hstack([nc_mat, nw_mat], format="csr")
                X_name = self._transform_svd_safe(self.name_svd, X_name_sparse)
                pw_mat = _transform_tfidf_safe(self.purpose_word_vectorizer, purposes)
                X_purpose = self._transform_svd_safe(self.purpose_svd, pw_mat)

            return np.hstack([X_numerical, X_type, X_name, X_purpose])

        # Legacy text paths (kept for old saved single-model pickles)
        text_features = X_df["text_combined"].fillna("").values

        if self._has_combined_vectorizer:
            assert self.word_vectorizer is not None and self.svd is not None
            if fit:
                X_char = self.char_vectorizer.fit_transform(text_features)
                X_word = self.word_vectorizer.fit_transform(text_features)
                X_text_sparse = sparse_hstack([X_char, X_word])
                X_text = self.svd.fit_transform(X_text_sparse)
                self.feature_names = numerical_features + [f"svd_{i}" for i in range(X_text.shape[1])]
            else:
                X_char = self.char_vectorizer.transform(text_features)
                X_word = self.word_vectorizer.transform(text_features)
                X_text_sparse = sparse_hstack([X_char, X_word])
                X_text = self.svd.transform(X_text_sparse)
        else:
            if fit:
                X_text = self.char_vectorizer.fit_transform(text_features).toarray()
                self.feature_names = numerical_features + [f"text_{i}" for i in range(X_text.shape[1])]
            else:
                X_text = self.char_vectorizer.transform(text_features).toarray()

        return np.hstack([X_numerical, X_text])

    def predict_with_confidence(self, transactions: list[TransactionInput]) -> list[TransactionPrediction]:
        """Predict categories with confidence scores.

        The model scores every transaction in one batch. A Merchant Rule that
        matches at or above ``RULE_OVERRIDE_CONFIDENCE`` decides instead, but
        the model's probabilities are still captured for the Audit Trail.

        This hard override is kept only for the single-model fallback. The
        default ensemble treats a rule as a voter the stack reads instead.
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        if self.classes_ is None:
            raise ValueError("Model has no classes_ — was it trained?")
        if not transactions:
            return []

        # Reviews and propagations write rules between imports; this
        # long-lived singleton would otherwise keep a stale rule cache.
        self.merchant_mapper.reload()

        features_list = self.feature_extractor.extract_batch_features(transactions)
        X_prepared = self._prepare_features(pd.DataFrame(features_list), fit=False)
        with _lgbm_predict():
            probas = self.calibrate_probas(self.classifier.predict_proba(X_prepared))
        class_ids = [int(c) for c in self.classes_]

        predictions: list[TransactionPrediction] = []
        for i, txn in enumerate(transactions):
            proba = probas[i]
            pred_idx = int(np.argmax(proba))
            lgbm_probs = probs_by_category(class_ids, proba)
            rule = self.merchant_mapper.get_category(txn.name)
            detail = PredictionDetail(
                source="lgbm",
                rule_pattern=rule.merchant_pattern if rule else None,
                rule_category_id=rule.category_id if rule else None,
                rule_confidence=rule.confidence if rule else None,
                lgbm_probs=lgbm_probs,
                ensemble_probs=lgbm_probs,
                lgbm_weight=1.0,
            )
            if rule and rule.confidence >= RULE_OVERRIDE_CONFIDENCE:
                detail.source = "merchant_rule"
                category_id, confidence = rule.category_id, rule.confidence
                contributions = {"merchant_rule": 1.0}
            else:
                category_id, confidence = class_ids[pred_idx], float(proba[pred_idx])
                contributions = self._get_feature_contributions(X_prepared[i], pred_idx)

            predictions.append(
                TransactionPrediction(
                    transaction_id=txn.generate_id(),
                    predicted_category_id=category_id,
                    confidence_score=confidence,
                    feature_contributions=contributions,
                    detail=detail,
                )
            )

        return predictions

    def predict_proba(self, transactions: list[TransactionInput]) -> np.ndarray:
        """Get full calibrated probability vectors, bypassing merchant mapper.

        Returns:
            Array of shape (n_transactions, n_classes) with calibrated probabilities.
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        if self._single_class:
            return np.ones((len(transactions), 1), dtype=float)
        features_list = self.feature_extractor.extract_batch_features(transactions)
        X_df = pd.DataFrame(features_list)
        X_prepared = self._prepare_features(X_df, fit=False)
        with _lgbm_predict():
            return self.calibrate_probas(self.classifier.predict_proba(X_prepared))

    def _get_feature_contributions(self, X_instance: np.ndarray, predicted_class: int) -> dict[str, float]:
        """Get feature contributions for explainability."""
        # Get feature importance from the model
        feature_importance = self.classifier.feature_importances_

        # Get top contributing features
        top_indices = np.argsort(feature_importance)[-10:]  # Top 10 features

        contributions = {}
        for idx in top_indices:
            if idx < len(self.feature_names):
                feature_name = self.feature_names[idx]
                # Combine importance with feature value
                contribution = float(feature_importance[idx] * abs(X_instance[idx]))
                contributions[feature_name] = contribution

        # Normalize contributions
        total = sum(contributions.values())
        if total > 0:
            contributions = {k: v / total for k, v in contributions.items()}

        return contributions

    def _calculate_metrics(self, X_test: np.ndarray, y_test: np.ndarray) -> ModelMetrics:
        """Calculate model performance metrics."""
        from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

        # Temperature scaling never re-ranks a row, so the raw argmax is the prediction.
        with _lgbm_predict():
            y_pred = self.classifier.predict(X_test)

        # Overall accuracy
        accuracy = accuracy_score(y_test, y_pred)

        # Per-category metrics
        # Every class gets a column, even one absent from this test split.
        labels = np.arange(len(self.classes_)) if self.classes_ is not None else None
        precision, recall, _, support = precision_recall_fscore_support(
            y_test, y_pred, labels=labels, average=None, zero_division=0
        )

        # Get category names
        category_names = {}
        if self.classes_ is None:
            return ModelMetrics(
                accuracy=accuracy,
                precision_per_category={},
                recall_per_category={},
                confusion_matrix=[],
                feature_importance={},
            )
        for category_id in self.classes_:
            category = self.session.query(CategoryORM).filter(CategoryORM.id == category_id).first()
            if category:
                category_names[str(category_id)] = category.name

        precision_per_category = {
            category_names.get(str(self.classes_[i]), f"category_{self.classes_[i]}"): float(precision[i])
            for i in range(len(precision))
        }

        recall_per_category = {
            category_names.get(str(self.classes_[i]), f"category_{self.classes_[i]}"): float(recall[i])
            for i in range(len(recall))
        }

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred, labels=labels)

        # Feature importance
        feature_importance = dict(
            zip(self.feature_names, [float(x) for x in self.classifier.feature_importances_], strict=False)
        )

        return ModelMetrics(
            accuracy=accuracy,
            precision_per_category=precision_per_category,
            recall_per_category=recall_per_category,
            confusion_matrix=cm.tolist(),
            feature_importance=feature_importance,
        )

    def _save_model_metadata(self, metrics: ModelMetrics) -> None:
        """Save model metadata to database."""
        # Deactivate previous models
        self.session.query(ModelMetadataORM).update({"is_active": False})

        # Create new model metadata
        metadata = ModelMetadataORM(
            model_version=self.model_version,
            accuracy=metrics.accuracy,
            feature_importance=json.dumps(metrics.feature_importance),
            parameters=json.dumps(self.config.lgbm_params),
            is_active=True,
        )

        self.session.add(metadata)
        self.session.commit()

    def save_model(self, model_path: Path) -> None:
        """Save trained model to disk."""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")

        model_path.parent.mkdir(parents=True, exist_ok=True)

        model_data = {
            "classifier": self.classifier,
            "calibrator": self.calibrator,
            "char_vectorizer": self.char_vectorizer,
            "word_vectorizer": self.word_vectorizer,
            "svd": self.svd,
            "name_char_vectorizer": self.name_char_vectorizer,
            "name_word_vectorizer": self.name_word_vectorizer,
            "purpose_word_vectorizer": self.purpose_word_vectorizer,
            "name_svd": self.name_svd,
            "purpose_svd": self.purpose_svd,
            "type_encoder": self.type_encoder,
            "use_separated_text": self._use_separated_text,
            "numerical_feature_names": self.numerical_feature_names_,
            "label_encoder": self.label_encoder,
            "feature_names": self.feature_names,
            "classes_": self.classes_,
            "model_version": self.model_version,
            "config": self.config.model_dump(),
        }

        with open(model_path, "wb") as f:
            pickle.dump(model_data, f)
        self.model_id = model_fingerprint(model_path)

    @staticmethod
    def _read_model_pickle(model_path: Path) -> Any:
        """Read a single-model pickle, mapping legacy module paths when needed."""
        with open(model_path, "rb") as f:
            try:
                return pickle.load(f)
            except ModuleNotFoundError as e:
                if "fafycat" not in str(e):
                    raise
                import pickle as _pickle

                class LegacyUnpickler(_pickle.Unpickler):
                    def find_class(self, module, name):
                        if module.startswith("fafycat."):
                            return super().find_class(module.replace("fafycat.", "src.fafycat."), name)
                        if module == "fafycat":
                            return super().find_class("src.fafycat", name)
                        return super().find_class(module, name)

                f.seek(0)
                return LegacyUnpickler(f).load()

    def _validate_model_data(self, model_data: Any) -> tuple[list[str], list[str]]:
        """Validate a loaded single-model dict and return ``(feature_names, numerical_feature_names)``."""
        retrain = "Retrain the model on the Settings page."
        if not isinstance(model_data, dict):
            raise IncompatibleModelError(f"The saved model has an unrecognized format. {retrain}")

        version = model_data.get("model_version")
        if version != SINGLE_MODEL_VERSION or not model_data.get("use_separated_text"):
            raise IncompatibleModelError(
                f"The saved model has format {version!r}, but this version needs {SINGLE_MODEL_VERSION!r}. {retrain}"
            )

        required_keys = (
            "classifier",
            "label_encoder",
            "feature_names",
            "classes_",
            "type_encoder",
            "numerical_feature_names",
        )
        missing_key = next((key for key in required_keys if key not in model_data), None)
        if missing_key is not None:
            raise IncompatibleModelError(f"The saved model is missing {missing_key!r}. {retrain}")

        saved_num_features = list(model_data["numerical_feature_names"])
        available_num = set(self.feature_extractor.get_numerical_feature_names())
        missing_num = [name for name in saved_num_features if name not in available_num]
        if missing_num:
            raise IncompatibleModelError(
                f"The saved model expects unavailable numerical features ({', '.join(missing_num[:3])}). {retrain}"
            )

        feature_names = list(model_data["feature_names"])
        expected_n = getattr(model_data["classifier"], "n_features_in_", None)
        if expected_n is not None and int(expected_n) != len(feature_names):
            raise IncompatibleModelError(
                f"The saved model feature count ({expected_n}) does not match its schema ({len(feature_names)}). "
                f"{retrain}"
            )
        return feature_names, saved_num_features

    def load_model(self, model_path: Path) -> None:
        """Load trained model from disk.

        Raises:
            IncompatibleModelError: The file was saved in an incompatible format
                or feature schema and must be retrained.
        """
        retrain = "Retrain the model on the Settings page."
        try:
            model_data = self._read_model_pickle(model_path)
        except (pickle.UnpicklingError, ImportError, AttributeError, EOFError) as e:
            raise IncompatibleModelError(f"The saved model cannot be read by this version ({e}). {retrain}") from e

        feature_names, saved_num_features = self._validate_model_data(model_data)

        self.classifier = model_data["classifier"]
        self.calibrator = model_data.get("calibrator")
        self.label_encoder = model_data["label_encoder"]
        self.feature_names = feature_names
        self.numerical_feature_names_ = saved_num_features
        self.classes_ = model_data["classes_"]
        self.model_version = model_data["model_version"]
        self.model_id = model_fingerprint(model_path)

        self.char_vectorizer = model_data.get("char_vectorizer", model_data.get("text_vectorizer"))
        self.word_vectorizer = model_data.get("word_vectorizer", None)
        self.svd = model_data.get("svd", None)
        self._use_separated_text = True
        self.name_char_vectorizer = model_data.get("name_char_vectorizer", None)
        self.name_word_vectorizer = model_data.get("name_word_vectorizer", None)
        self.purpose_word_vectorizer = model_data.get("purpose_word_vectorizer", None)
        self.name_svd = model_data.get("name_svd", None)
        self.purpose_svd = model_data.get("purpose_svd", None)
        self.type_encoder = model_data["type_encoder"]
        self._single_class = False

        self.is_trained = True

    def get_prediction_explanation(self, transaction: TransactionInput) -> dict[str, Any]:
        """Get detailed explanation for a prediction."""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")

        # Get prediction
        predictions = self.predict_with_confidence([transaction])
        prediction = predictions[0]

        # Get category name
        category = self.session.query(CategoryORM).filter(CategoryORM.id == prediction.predicted_category_id).first()

        # Get merchant suggestions
        merchant_suggestions = self.merchant_mapper.get_mapping_suggestions(transaction.name)

        return {
            "prediction": prediction,
            "category_name": category.name if category else "Unknown",
            "feature_contributions": prediction.feature_contributions,
            "merchant_suggestions": merchant_suggestions,
            "confidence_level": self._get_confidence_level(prediction.confidence_score),
        }

    def _get_confidence_level(self, confidence: float) -> str:
        """Convert confidence score to human-readable level."""
        if confidence >= self.config.confidence_thresholds["high"]:
            return "High"
        if confidence >= self.config.confidence_thresholds["medium"]:
            return "Medium"
        return "Low"
