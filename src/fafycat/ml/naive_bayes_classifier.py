"""Naive Bayes text classifier for transaction categorization.

Combines field-separated cleaned merchant name (word + character n-grams) and
cleaned purpose text with structured exact identifiers (cleaned merchant, brand
key, SEPA Creditor-ID, validated IBAN, transaction type, amount-bucket/sign)
and generic personal-finance sector indicators.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse import hstack as sparse_hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

from ..core.models import TransactionInput
from .feature_extractor import SECTOR_FEATURE_NAMES, MerchantCleaner, brand_key, extract_sector_flags
from .linear_classifier import _fit_tfidf_safe, _transform_tfidf_safe
from .sepa_parser import SepaFieldParser


class NaiveBayesTextClassifier:
    """Naive Bayes voter over cleaned field-separated text, SEPA IDs, and sector flags."""

    def __init__(self, alpha: float = 0.25, use_complement: bool = True, max_features: int = 6000) -> None:
        """Initialize the Naive Bayes text classifier.

        Args:
            alpha: Additive smoothing parameter for Naive Bayes.
            use_complement: Use ComplementNB (strong complementary voter) vs MultinomialNB.
            max_features: Maximum features for the purpose word vectorizer.
        """
        self.alpha = alpha
        self.use_complement = use_complement
        self.max_features = max_features
        self.cleaner = MerchantCleaner()
        self.sepa_parser = SepaFieldParser()

        self.name_word: TfidfVectorizer | None = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 3),
            min_df=1,
            max_df=0.95,
            sublinear_tf=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w{2,}\b",
        )
        self.name_char: TfidfVectorizer | None = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
            max_features=max(max_features, 8000),
        )
        self.purp_word: TfidfVectorizer | None = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w{2,}\b",
            max_features=max_features,
        )
        self.id_ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=1)

        if use_complement:
            self.classifier: ComplementNB | MultinomialNB = ComplementNB(alpha=alpha)
        else:
            self.classifier = MultinomialNB(alpha=alpha)

        self.label_encoder = LabelEncoder()
        self.classes_: np.ndarray | None = None
        self.feature_names_: list[str] = []
        self._single_class = False
        self.is_fitted = False

    def _extract_text_features(self, transactions: list[TransactionInput]) -> list[str]:
        """Extract cleaned combined text strings for diagnostics and explanations."""
        out: list[str] = []
        for txn in transactions:
            mc = self.cleaner.clean(txn.name).lower()
            pc = self.sepa_parser.clean_purpose_for_ml(txn.purpose or "")
            out.append(f"{mc} {pc}".strip())
        return out

    def _build_matrix(self, transactions: list[TransactionInput], *, fit: bool) -> csr_matrix:
        names = [self.cleaner.clean(t.name) for t in transactions]
        names_low = [n.lower() for n in names]
        purps = [self.sepa_parser.clean_purpose_for_ml(t.purpose or "") for t in transactions]

        cats: list[list[str]] = []
        secs: list[list[float]] = []
        for t, mc, pc in zip(transactions, names, purps, strict=True):
            bk = brand_key(t.name, self.cleaner)
            combined_raw = f"{t.name} {t.purpose or ''}"
            cred = self.sepa_parser.extract_creditor_id(combined_raw) or ""
            iban = self.sepa_parser.extract_iban(combined_raw) or ""
            ttype = self.sepa_parser.extract_transaction_type(t.purpose or "")
            sign = "pos" if t.amount > 0 else "neg"
            bucket = int(np.floor(np.log1p(abs(t.amount))))
            cats.append([mc, bk, cred, iban, ttype, f"b{bucket}|{sign}", sign])
            secs.append(extract_sector_flags(f"{mc} {pc}"))

        secs_csr = csr_matrix(np.asarray(secs, dtype=float) * 0.8)

        if fit:
            assert self.name_word is not None and self.name_char is not None and self.purp_word is not None
            self.name_word, nw_mat = _fit_tfidf_safe(self.name_word, names_low)
            self.name_char, nc_mat = _fit_tfidf_safe(self.name_char, names_low)
            self.purp_word, pw_mat = _fit_tfidf_safe(self.purp_word, purps)
            id_mat = csr_matrix(self.id_ohe.fit_transform(cats)) * 1.5
            self.feature_names_ = (
                [f"name:{t}" for t in (self.name_word.get_feature_names_out() if self.name_word else [])]
                + [f"name_char:{t}" for t in (self.name_char.get_feature_names_out() if self.name_char else [])]
                + [f"purpose:{t}" for t in (self.purp_word.get_feature_names_out() if self.purp_word else [])]
                + [f"id:{t}" for t in self.id_ohe.get_feature_names_out()]
                + list(SECTOR_FEATURE_NAMES)
            )
        else:
            nw_mat = _transform_tfidf_safe(self.name_word, names_low)
            nc_mat = _transform_tfidf_safe(self.name_char, names_low)
            pw_mat = _transform_tfidf_safe(self.purp_word, purps)
            id_mat = csr_matrix(self.id_ohe.transform(cats)) * 1.5

        return sparse_hstack([nw_mat * 2.0, nc_mat * 1.5, pw_mat, id_mat, secs_csr], format="csr")

    def fit(
        self, transactions: list[TransactionInput], labels: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> NaiveBayesTextClassifier:
        """Train the Naive Bayes classifier on transaction features, optionally weighting rows."""
        if len(transactions) != len(labels):
            raise ValueError("Number of transactions must match number of labels")

        labels_encoded = self.label_encoder.fit_transform(labels)
        self.classes_ = np.asarray(self.label_encoder.classes_)
        if len(self.classes_) == 1:
            self._single_class = True
            self.is_fitted = True
            return self
        self._single_class = False

        X_text = self._build_matrix(transactions, fit=True)
        self.classifier.fit(X_text, labels_encoded, sample_weight=sample_weight)
        self.is_fitted = True
        return self

    def predict_proba(self, transactions: list[TransactionInput]) -> np.ndarray:
        """Get prediction probabilities for transactions."""
        if not self.is_fitted:
            raise ValueError("Classifier must be fitted before prediction")
        if not transactions:
            n_cls = len(self.classes_) if self.classes_ is not None else 0
            return np.zeros((0, n_cls), dtype=float)
        if self._single_class:
            return np.ones((len(transactions), 1), dtype=float)
        X_text = self._build_matrix(transactions, fit=False)
        return self.classifier.predict_proba(X_text)

    def predict(self, transactions: list[TransactionInput]) -> np.ndarray:
        """Get class predictions for transactions."""
        probabilities = self.predict_proba(transactions)
        predictions = np.argmax(probabilities, axis=1)
        return self.label_encoder.inverse_transform(predictions)

    def get_feature_importance(self, top_k: int = 20) -> dict[str, float]:
        """Get feature importance based on feature log probabilities."""
        if not self.is_fitted:
            raise ValueError("Classifier must be fitted before getting feature importance")

        if hasattr(self.classifier, "feature_log_prob_") and self.feature_names_:
            avg_log_probs = np.mean(self.classifier.feature_log_prob_, axis=0)
            top_indices = np.argsort(avg_log_probs)[-top_k:]
            return {
                self.feature_names_[idx]: float(avg_log_probs[idx])
                for idx in top_indices
                if idx < len(self.feature_names_)
            }
        return {}

    def get_prediction_explanation(self, transaction: TransactionInput) -> dict[str, Any]:
        """Get explanation for a single prediction."""
        if not self.is_fitted:
            raise ValueError("Classifier must be fitted before explanation")

        probabilities = self.predict_proba([transaction])[0]
        predicted_class_idx = int(np.argmax(probabilities))
        confidence = float(probabilities[predicted_class_idx])
        predicted_label = self.label_encoder.inverse_transform([predicted_class_idx])[0]

        text_feature = self._extract_text_features([transaction])[0]
        X_row = self._build_matrix([transaction], fit=False)

        active_features: dict[str, float] = {}
        for idx in X_row.nonzero()[1]:
            if idx < len(self.feature_names_):
                active_features[self.feature_names_[idx]] = float(X_row[0, idx])

        top_features = dict(sorted(active_features.items(), key=lambda x: x[1], reverse=True)[:10])

        return {
            "predicted_label": predicted_label,
            "confidence": confidence,
            "text_input": text_feature,
            "top_text_features": top_features,
            "class_probabilities": {
                self.label_encoder.inverse_transform([i])[0]: float(prob) for i, prob in enumerate(probabilities)
            },
        }

    def get_model_info(self) -> dict[str, Any]:
        """Get information about the trained model."""
        if not self.is_fitted:
            return {"status": "not_fitted"}

        return {
            "status": "fitted",
            "model_type": "ComplementNB" if self.use_complement else "MultinomialNB",
            "alpha": self.alpha,
            "n_features": len(self.feature_names_),
            "n_classes": len(self.classes_) if self.classes_ is not None else 0,
            "classes": self.classes_.tolist() if self.classes_ is not None else [],
        }
