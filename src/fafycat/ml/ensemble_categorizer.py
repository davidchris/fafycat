"""Ensemble categorizer stacking four diverse ML voters and multi-tier Merchant Rules.

Level-0 voters (each producing calibrated probabilities over all categories):
1. LightGBM over numerical/temporal/SEPA/sector features + separate merchant/purpose SVD
2. Sparse Linear (multinomial logistic regression) over char+word TF-IDF + structured IDs + sectors
3. Complement Naive Bayes over cleaned field-separated text + structured IDs + sectors
4. Similarity-kNN over merchant/purpose/sector embeddings + amount proximity + sign agreement
5. Multi-Tier Merchant Rules (exact/sign-split, brand key, validated IBAN, SEPA Creditor-ID, partial)

A class-symmetric level-1 stack (:class:`~fafycat.ml.stack.SymmetricStack`)
combines all votes using ~56 shared parameters with context gating, nearest-
merchant similarity gating, historical merchant purity, and targeted agreement
boosts. Everything the stack learns from is strictly out-of-fold, with rare-
aware cross-validation so low-count categories (<5 samples) are preserved.
Between retrains, live reviews immediately refresh the Multi-Tier Rules,
seen counts, merchant purity, and Similarity-kNN index.
"""

from __future__ import annotations

import json
import pickle
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any, cast

import numpy as np
from sqlalchemy import func
from sqlalchemy.orm import Session

from ..core.config import MLConfig
from ..core.database import ModelMetadataORM, ReviewEventORM, TransactionORM
from ..core.models import MerchantMapping, PredictionDetail, TransactionInput, TransactionPrediction
from .calibration import TemperatureScaler, make_rare_aware_folds
from .categorizer import TransactionCategorizer
from .human_labels import HUMAN_LABEL_WEIGHT, training_labels
from .linear_classifier import SparseLinearClassifier
from .merchant_mapper import (
    MerchantRuleSet,
    MultiTierRuleSet,
    lookup_purity,
    merchant_purity_map,
)
from .model_identity import IncompatibleModelError, model_fingerprint, probs_by_category
from .naive_bayes_classifier import NaiveBayesTextClassifier
from .similarity_voter import SimilarityKNNVoter
from .stack import META_NAMES, SymmetricStack, Voters, lookup_seen, meta_features, seen_counts

OOF_SEED = 0
"""Shuffle seed of the out-of-fold split; fixed so retrains are comparable."""

MODEL_VERSION = "3.0-stack"
"""Format of the saved ensemble; a file with any other version must be retrained.

3.0: four orthogonal Level-0 voters (LightGBM, Sparse Linear, cleaned Complement
Naive Bayes, Similarity-kNN), Multi-Tier Merchant Rules (exact/sign, brand,
mod-97 IBAN, Creditor-ID, partial), class-symmetric conditional logit stack with
OOF calibration, rare-category support, and live incremental KNN/rule refresh.
"""


def rule_probability_vector(rule: MerchantMapping | None, class_ids: list[int]) -> np.ndarray | None:
    """Turn a Merchant Rule match into a vote over the ensemble's categories.

    The rule's confidence goes to its own category; the rest is spread evenly
    over the others, so the vote is a probability vector like the models'.

    Args:
        rule: The matched rule, exact or partial, or None.
        class_ids: The ensemble's category ids, in column order.

    Returns:
        The vote, or None when no rule matched or the rule points at a category
        the ensemble was never trained on.
    """
    if rule is None or rule.category_id not in class_ids:
        return None
    others = len(class_ids) - 1
    if others == 0:
        return np.ones(1)
    vote = np.full(len(class_ids), (1.0 - rule.confidence) / others)
    vote[class_ids.index(rule.category_id)] = rule.confidence
    return vote


def rule_votes(
    rule_set: MerchantRuleSet, transactions: list[TransactionInput], class_ids: list[int]
) -> tuple[list[MerchantMapping | None], np.ndarray, np.ndarray]:
    """Score every transaction against a plain :class:`MerchantRuleSet`.

    Args:
        rule_set: The rules to match against.
        transactions: Transactions to score, in order.
        class_ids: The ensemble's category ids, in column order.

    Returns:
        The matched rule per transaction (None where none matched), the vote
        matrix (all-zero rows where none matched), and a mask of the rows a
        rule voted on.
    """
    matches = [rule_set.get_category(txn.name) for txn in transactions]
    votes = np.zeros((len(transactions), len(class_ids)))
    voted = np.zeros(len(transactions), dtype=bool)
    for i, rule in enumerate(matches):
        vector = rule_probability_vector(rule, class_ids)
        if vector is not None:
            votes[i] = vector
            voted[i] = True
    return matches, votes, voted


def multi_tier_rule_votes(
    rule_set: MultiTierRuleSet | MerchantRuleSet,
    transactions: list[TransactionInput],
    class_ids: list[int],
) -> tuple[list[MerchantMapping | None], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Score every transaction against a :class:`MultiTierRuleSet` (or legacy :class:`MerchantRuleSet`).

    Returns:
        ``(matches, votes, voted, tiers, supports)`` aligned with ``transactions``.
    """
    multi = rule_set if isinstance(rule_set, MultiTierRuleSet) else MultiTierRuleSet.from_rule_set(rule_set)
    n = len(transactions)
    matches: list[MerchantMapping | None] = []
    votes = np.zeros((n, len(class_ids)), dtype=float)
    voted = np.zeros(n, dtype=bool)
    tiers = np.zeros(n, dtype=int)
    supports = np.zeros(n, dtype=float)
    for i, txn in enumerate(transactions):
        rule, tier, support = multi.match_transaction(txn)
        matches.append(rule)
        vector = rule_probability_vector(rule, class_ids)
        if vector is not None and rule is not None:
            votes[i] = vector
            voted[i] = True
            tiers[i] = tier
            supports[i] = float(support)
    return matches, votes, voted, tiers, supports


def _rule_confidences(matches: list[MerchantMapping | None], voted: np.ndarray) -> np.ndarray:
    """Confidence of the rule that voted on each row, 0 where none did."""
    return np.array(
        [m.confidence if (m is not None and hit) else 0.0 for m, hit in zip(matches, voted, strict=True)],
        dtype=float,
    )


def _orm_to_inputs(
    weighted: list[tuple[TransactionORM, float]],
) -> tuple[list[TransactionInput], np.ndarray, np.ndarray]:
    txns: list[TransactionInput] = []
    labels: list[int] = []
    weights: list[float] = []
    for txn, weight in weighted:
        txns.append(
            TransactionInput(
                date=cast(date, txn.date),
                value_date=cast(date | None, txn.value_date),
                name=str(txn.name),
                purpose=str(txn.purpose or ""),
                amount=cast(float, txn.amount),
                currency=str(txn.currency),
            )
        )
        labels.append(int(cast(int, txn.category_id)))
        weights.append(float(weight))
    return txns, np.array(labels), np.array(weights, dtype=float)


class EnsembleCategorizer:
    """Ensemble categorizer stacking LightGBM, Linear, Naive Bayes, kNN, and Multi-Tier Rules."""

    def __init__(self, session: Session, config: MLConfig) -> None:
        self.session = session
        self.config = config

        # Level 0: the four ML voters + per-voter OOF temperatures
        self.lgbm_component = TransactionCategorizer(session, config)
        self.linear_component: SparseLinearClassifier | None = self._new_linear()
        self.linear_temperature: TemperatureScaler | None = None
        self.nb_component = self._new_nb()
        self.nb_temperature: TemperatureScaler | None = None
        self.knn_component: SimilarityKNNVoter | None = self._new_knn()
        self.knn_temperature: TemperatureScaler | None = None

        # Merchant context and multi-tier rules captured at training time
        self.seen_counts: dict[str, int] = {}
        self.purity_map: dict[str, tuple[float, float]] = {}
        self.multi_tier_rules: MultiTierRuleSet | None = None

        # Live incremental cache (not pickled; refreshed from DB when new reviews arrive)
        self._live_signature: tuple[int, int, int] | None = None
        self._live_rules: MultiTierRuleSet | None = None
        self._live_knn: SimilarityKNNVoter | None = None
        self._live_seen: dict[str, int] | None = None
        self._live_purity: dict[str, tuple[float, float]] | None = None

        # Level 1
        self.stack: Any = None
        self.n_folds = config.ensemble_cv_folds

        self.is_trained = False
        self.classes_: np.ndarray | None = None
        self.training_summary: dict[str, Any] | None = None
        self.model_version = MODEL_VERSION
        self.model_id = "untrained"

    def _new_nb(self) -> NaiveBayesTextClassifier:
        return NaiveBayesTextClassifier(
            alpha=self.config.nb_alpha,
            use_complement=self.config.nb_use_complement,
            max_features=self.config.nb_max_features,
        )

    def _new_linear(self) -> SparseLinearClassifier:
        return SparseLinearClassifier(c=self.config.linear_c)

    def _new_knn(self) -> SimilarityKNNVoter:
        return SimilarityKNNVoter(k=self.config.knn_k, tau=self.config.knn_tau)

    def prepare_training_data(self) -> tuple[list[TransactionInput], np.ndarray, np.ndarray]:
        """Prepare training data from the Human Labels and Trusted Auto-accepts.

        Rare categories with 1-4 samples are preserved via rare-aware folds so
        newly created or infrequent categories can be predicted immediately.

        Returns:
            The transactions, their category ids, and their training weights
            (1.0 for a Human Label, 0.5 for a Trusted Auto-accept).
        """
        weighted = training_labels(self.session)

        if len(weighted) < self.config.min_training_samples:
            raise ValueError(
                f"Not enough training data. Need at least {self.config.min_training_samples} transactions."
            )

        category_counts: dict[int, int] = {}
        for txn, _ in weighted:
            cat_id = cast(int, txn.category_id)
            category_counts[cat_id] = category_counts.get(cat_id, 0) + 1

        if len(category_counts) < 2:
            raise ValueError("Need at least 2 categories for training.")

        print(f"📊 Training ensemble with {len(weighted)} transactions across {len(category_counts)} categories")
        return _orm_to_inputs(weighted)

    @staticmethod
    def _training_split_rules(
        transactions: list[TransactionInput],
        labels: np.ndarray,
        weights: np.ndarray | None = None,
    ) -> MultiTierRuleSet:
        """Derive leakage-free Multi-Tier Merchant Rules from a training split alone.

        Args:
            transactions: The training split.
            labels: Their category ids, in the same order.
            weights: Optional per-row weights.

        Returns:
            A :class:`MultiTierRuleSet` derived purely from the provided split.
        """
        return MultiTierRuleSet.fit(transactions, labels, weights)

    def train(self, progress_callback: Callable[[str], None] | None = None) -> dict[str, Any]:
        """Train all four voters, their calibrators, and the class-symmetric stack.

        Five rare-aware folds produce strictly out-of-fold outputs of every
        voter and multi-tier rule set. Every fit (Level-0 voters, per-voter
        temperatures, and the class-symmetric stack) weights a Trusted
        Auto-accept below a Human Label per ADR-0001, masking fold-unseen
        singleton rows out of Level-1 calibration so ``log(EPS)`` never
        distorts temperatures or stack weights. Reported OOF metrics count
        Human Labels only.

        Args:
            progress_callback: Called with ``training_folds``, ``fitting_stack``
                and ``training_final`` as each phase starts.

        Returns:
            The training summary: out-of-fold accuracy and log-loss of the
            stack, its auto-approve rate and error at the configured threshold
            (all on Human Labels), per-voter temperatures, and sample counts.
        """

        def progress(phase: str) -> None:
            if progress_callback:
                progress_callback(phase)

        print("🔍 Preparing training data for ensemble...")
        transactions, labels, weights = self.prepare_training_data()
        classes = np.unique(labels)
        class_ids = [int(c) for c in classes]
        y = np.searchsorted(classes, labels)
        print(f"📝 Training stacked ensemble on {len(transactions)} transactions, {len(classes)} categories...")

        progress("training_folds")
        oof, cal_mask = self._out_of_fold_voters(transactions, labels, y, class_ids, weights)

        progress("fitting_stack")
        print("🎚️ Fitting temperatures on out-of-fold predictions...")
        oof_cal = oof.subset(cal_mask)
        y_cal = y[cal_mask]
        cal_weights = weights[cal_mask]

        lgbm_temperature = TemperatureScaler().fit(oof_cal.lgbm, y_cal, cal_weights)
        assert oof_cal.linear is not None and oof_cal.knn is not None
        self.linear_temperature = TemperatureScaler().fit(oof_cal.linear, y_cal, cal_weights)
        self.nb_temperature = TemperatureScaler().fit(oof_cal.nb, y_cal, cal_weights)
        self.knn_temperature = TemperatureScaler().fit(oof_cal.knn, y_cal, cal_weights)

        oof_scaled = self._scale(oof, lgbm_temperature)
        oof_cal_scaled = oof_scaled.subset(cal_mask)
        print(
            f"  Temperatures: LightGBM T={lgbm_temperature.temperature_:.2f}, "
            f"Linear T={self.linear_temperature.temperature_:.2f}, "
            f"NB T={self.nb_temperature.temperature_:.2f}, "
            f"kNN T={self.knn_temperature.temperature_:.2f}"
        )

        print("🧠 Fitting the class-symmetric stack...")
        self.stack = SymmetricStack(l2=self.config.stack_l2, calibrate_oof=True).fit(
            oof_cal_scaled,
            y_cal,
            len(classes),
            sample_weight=cal_weights,
            mask_unseen_classes=False,
        )
        self.training_summary = self._summarise(oof_scaled, y, len(classes), weights, cal_mask)
        n_folds = len(make_rare_aware_folds(y, n_splits=self.n_folds, seed=OOF_SEED))
        self.training_summary.update(
            {
                "temperature_lgbm": lgbm_temperature.temperature_,
                "temperature_linear": self.linear_temperature.temperature_,
                "temperature_nb": self.nb_temperature.temperature_,
                "temperature_knn": self.knn_temperature.temperature_,
                "stack_temperature": self.stack.temp_,
                "n_training_samples": len(transactions),
                "n_classes": len(classes),
                "n_folds": n_folds,
                "stack_importance": self.stack.block_importance(),
            }
        )
        summary = self.training_summary
        print(
            f"  Out-of-fold accuracy {summary['oof_accuracy']:.3f}, log-loss {summary['oof_logloss']:.3f}; "
            f"at {summary['auto_threshold']:.2f}: {summary['auto_rate']:.1%} auto-approved, "
            f"{summary['auto_error_rate']:.2%} of those wrong"
        )

        progress("training_final")
        print("🚀 Training final voters on all rows...")
        self.lgbm_component.fit(transactions, labels, calibrate=False, sample_weight=weights)
        self.lgbm_component.calibrator = lgbm_temperature
        self.linear_component = self._new_linear().fit(transactions, labels, weights)
        self.nb_component = self._new_nb()
        self.nb_component.fit(transactions, labels, weights)
        self.knn_component = self._new_knn().fit(transactions, labels, weights)
        self.seen_counts = seen_counts(transactions)
        self.purity_map = merchant_purity_map(transactions, labels, weights)
        self.multi_tier_rules = MultiTierRuleSet.fit(transactions, labels, weights)

        print("🏪 Updating merchant mappings...")
        self.lgbm_component.merchant_mapper.update_from_transactions()

        # Prime the live incremental cache so immediate predictions avoid redundant work.
        self._live_signature = self._db_label_signature()
        self._live_rules = self.multi_tier_rules
        self._live_knn = self.knn_component
        self._live_seen = self.seen_counts
        self._live_purity = self.purity_map

        self._save_ensemble_metadata()
        self.is_trained = True
        self.classes_ = classes
        print(f"✅ Ensemble training complete! Out-of-fold accuracy: {summary['oof_accuracy']:.3f}")
        return summary

    def _out_of_fold_voters(
        self,
        transactions: list[TransactionInput],
        labels: np.ndarray,
        y: np.ndarray,
        class_ids: list[int],
        weights: np.ndarray,
    ) -> tuple[Voters, np.ndarray]:
        """Score every training row with voters and rules that never saw it.

        Returns:
            ``(oof_voters, cal_mask)`` where ``cal_mask[i]`` is True iff row ``i``'s
            true category was present in its fold's training split.
        """
        n, k = len(y), len(class_ids)
        oof = Voters(
            lgbm=np.zeros((n, k)),
            linear=np.zeros((n, k)),
            nb=np.zeros((n, k)),
            knn=np.zeros((n, k)),
            rule_vote=np.zeros((n, k)),
            rule_hit=np.zeros(n, dtype=bool),
            rule_conf=np.zeros(n),
            rule_tier=np.zeros(n, dtype=int),
            rule_support=np.zeros(n),
            seen=np.zeros(n),
            purity=np.zeros(n),
            max_sim=np.zeros(n),
            amount=np.array([t.amount for t in transactions], dtype=float),
        )
        cal_mask = np.zeros(n, dtype=bool)
        folds = make_rare_aware_folds(y, n_splits=self.n_folds, seed=OOF_SEED)
        n_folds = len(folds)
        for fold, (train_idx, test_idx) in enumerate(folds, start=1):
            print(f"  Fold {fold}/{n_folds}: fitting voters on {len(train_idx)} rows...")
            fold_txns = [transactions[i] for i in train_idx]
            fold_labels = labels[train_idx]
            fold_weights = weights[train_idx]
            held_out = [transactions[i] for i in test_idx]

            present = {int(c) for c in fold_labels}
            for idx in test_idx:
                cal_mask[idx] = int(labels[idx]) in present

            lgbm = TransactionCategorizer(self.session, self.config)
            lgbm.fit(fold_txns, fold_labels, calibrate=False, sample_weight=fold_weights)
            oof.lgbm[test_idx] = self._align_probas(lgbm.predict_proba(held_out), lgbm.classes_, class_ids)

            linear = self._new_linear().fit(fold_txns, fold_labels, fold_weights)
            assert oof.linear is not None
            oof.linear[test_idx] = self._align_probas(linear.predict_proba(held_out), linear.classes_, class_ids)

            nb = self._new_nb()
            nb.fit(fold_txns, fold_labels, fold_weights)
            oof.nb[test_idx] = self._align_probas(nb.predict_proba(held_out), nb.classes_, class_ids)

            knn = self._new_knn().fit(fold_txns, fold_labels, fold_weights)
            knn_probs, knn_sim = knn.predict_proba_and_sim(held_out)
            assert oof.knn is not None and oof.max_sim is not None
            oof.knn[test_idx] = self._align_probas(knn_probs, knn.classes_, class_ids)
            oof.max_sim[test_idx] = knn_sim

            rules = self._training_split_rules(fold_txns, fold_labels, fold_weights)
            matches, votes, voted, tiers, supports = multi_tier_rule_votes(rules, held_out, class_ids)
            assert oof.rule_tier is not None and oof.rule_support is not None and oof.purity is not None
            oof.rule_vote[test_idx], oof.rule_hit[test_idx] = votes, voted
            oof.rule_conf[test_idx] = _rule_confidences(matches, voted)
            oof.rule_tier[test_idx] = tiers
            oof.rule_support[test_idx] = supports
            oof.seen[test_idx] = lookup_seen(seen_counts(fold_txns), held_out)
            oof.purity[test_idx] = lookup_purity(merchant_purity_map(fold_txns, fold_labels, fold_weights), held_out)

        if not cal_mask.any():
            cal_mask[:] = True
        return oof, cal_mask

    def _scale(self, v: Voters, lgbm_temperature: TemperatureScaler) -> Voters:
        """Apply the fitted temperatures to every active ML voter."""
        assert self.nb_temperature is not None
        return Voters(
            lgbm=lgbm_temperature.predict_proba(v.lgbm),
            linear=(
                self.linear_temperature.predict_proba(v.linear)
                if (v.linear is not None and self.linear_temperature is not None)
                else v.linear
            ),
            nb=self.nb_temperature.predict_proba(v.nb),
            knn=(
                self.knn_temperature.predict_proba(v.knn)
                if (v.knn is not None and self.knn_temperature is not None)
                else v.knn
            ),
            rule_vote=v.rule_vote,
            rule_hit=v.rule_hit,
            rule_conf=v.rule_conf,
            rule_tier=v.rule_tier,
            rule_support=v.rule_support,
            seen=v.seen,
            purity=v.purity,
            max_sim=v.max_sim,
            amount=v.amount,
        )

    def _summarise(
        self,
        oof: Voters,
        y: np.ndarray,
        n_classes: int,
        weights: np.ndarray,
        cal_mask: np.ndarray,
    ) -> dict[str, Any]:
        """Judge the stack on its own out-of-fold predictions over the out-of-fold voters.

        Only Human Labels are scored so the model is never graded on its own
        auto-accepted Predictions.
        """
        eval_idx = np.where(cal_mask)[0]
        y_eval = y[eval_idx]
        w_eval = weights[eval_idx]
        oof_eval = oof.subset(eval_idx)

        folds = make_rare_aware_folds(y_eval, n_splits=self.n_folds, seed=OOF_SEED + 1)
        probs = np.zeros((len(y_eval), n_classes), dtype=float)
        for train_idx, test_idx in folds:
            model = SymmetricStack(l2=self.config.stack_l2, calibrate_oof=True).fit(
                oof_eval.subset(train_idx),
                y_eval[train_idx],
                n_classes,
                sample_weight=w_eval[train_idx],
                mask_unseen_classes=False,
            )
            probs[test_idx] = model.predict_proba(oof_eval.subset(test_idx))

        human = w_eval == HUMAN_LABEL_WEIGHT
        if human.any():
            probs, y_eval = probs[human], y_eval[human]
        rows = np.arange(len(y_eval))
        correct = probs.argmax(axis=1) == y_eval
        confidence = probs.max(axis=1)
        threshold = self.config.auto_approve_threshold
        auto = confidence >= threshold
        logloss = float(-np.log(np.clip(probs[rows, y_eval], 1e-12, 1.0)).mean())
        return {
            "oof_accuracy": float(correct.mean()),
            "oof_logloss": max(0.0, logloss),
            "auto_threshold": threshold,
            "auto_rate": float(auto.mean()),
            "auto_error_rate": float((auto & ~correct).sum() / auto.sum()) if auto.any() else 0.0,
            "n_evaluation_samples": len(y_eval),
        }

    @staticmethod
    def _align_probas(probas: np.ndarray, source_classes: np.ndarray | None, class_ids: list[int]) -> np.ndarray:
        """Move probability columns from a voter's class order to the ensemble's."""
        if source_classes is None:
            return np.full((probas.shape[0], len(class_ids)), 1.0 / len(class_ids))
        aligned = np.zeros((probas.shape[0], len(class_ids)))
        position = {cls: i for i, cls in enumerate(class_ids)}
        for j, cls in enumerate(source_classes):
            if int(cls) in position:
                aligned[:, position[int(cls)]] = probas[:, j]
        row_sums = aligned.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        return aligned / row_sums

    def _db_label_signature(self) -> tuple[int, int, int]:
        """Cheap aggregate signature of reviewed transactions to detect new reviews."""
        try:
            count_and_sum = (
                self.session.query(
                    func.count(TransactionORM.id),
                    func.coalesce(func.sum(TransactionORM.category_id), 0),
                )
                .filter(TransactionORM.is_reviewed.is_(True), TransactionORM.category_id.is_not(None))
                .one()
            )
            max_rev = self.session.query(func.coalesce(func.max(ReviewEventORM.id), 0)).scalar() or 0
            return (int(count_and_sum[0]), int(count_and_sum[1]), int(max_rev))
        except Exception:
            return (0, 0, 0)

    def _resolve_live_state(
        self,
    ) -> tuple[MultiTierRuleSet, dict[str, int], dict[str, tuple[float, float]], SimilarityKNNVoter | None]:
        """Return up-to-date multi-tier rules, seen counts, merchant purity, and KNN index.

        When the database has reviewed training labels and they have changed
        since the last prediction (or since training), refreshes the rules,
        seen counts, merchant purity, and Similarity-kNN index in memory so
        newly reviewed merchants take effect immediately without a full retrain.
        Falls back cleanly to stored state / ``merchant_mapper.rule_set`` when
        no training labels exist in the session (e.g. unit-test doubles).
        """
        self.lgbm_component.merchant_mapper.reload()

        sig = self._db_label_signature()
        if sig[0] == 0:
            fallback_rules = (
                self.multi_tier_rules
                if self.multi_tier_rules is not None and not self.lgbm_component.merchant_mapper.rule_set.rules
                else MultiTierRuleSet.from_rule_set(self.lgbm_component.merchant_mapper.rule_set)
            )
            return fallback_rules, self.seen_counts, self.purity_map, self.knn_component

        if sig != self._live_signature or self._live_rules is None:
            weighted = training_labels(self.session)
            if not weighted:
                fallback_rules = MultiTierRuleSet.from_rule_set(self.lgbm_component.merchant_mapper.rule_set)
                return fallback_rules, self.seen_counts, self.purity_map, self.knn_component

            live_txns, live_y, live_w = _orm_to_inputs(weighted)
            self._live_rules = MultiTierRuleSet.fit(live_txns, live_y, live_w)
            self._live_seen = seen_counts(live_txns)
            self._live_purity = merchant_purity_map(live_txns, live_y, live_w)
            if self.knn_component is not None and self.knn_component.is_fitted:
                self._live_knn = self._new_knn().fit(live_txns, live_y, live_w)
            else:
                self._live_knn = self.knn_component
            self._live_signature = sig

        assert self._live_rules is not None and self._live_seen is not None and self._live_purity is not None
        return self._live_rules, self._live_seen, self._live_purity, self._live_knn

    def predict_with_confidence(self, transactions: list[TransactionInput]) -> list[TransactionPrediction]:
        """Predict categories by stacking all voters and Multi-Tier Merchant Rules.

        Every active voter scores the batch; the class-symmetric stack turns
        their votes and context signals into calibrated final probabilities.
        A rule never decides on its own. Every voter's probabilities and the
        meta features are recorded for the Audit Trail.
        """
        if not self.is_trained:
            raise ValueError("Ensemble must be trained before prediction")
        if self.stack is None or self.nb_temperature is None or self.classes_ is None:
            raise ValueError("Ensemble has no stack; retrain the model")
        if not transactions:
            return []

        active_rules, active_seen, active_purity, active_knn = self._resolve_live_state()

        class_ids = [int(c) for c in self.classes_]
        lgbm_probas = self._align_probas(
            self.lgbm_component.predict_proba(transactions), self.lgbm_component.classes_, class_ids
        )
        nb_probas = self.nb_temperature.predict_proba(
            self._align_probas(self.nb_component.predict_proba(transactions), self.nb_component.classes_, class_ids)
        )

        linear_probas: np.ndarray | None = None
        if (
            self.linear_component is not None
            and self.linear_component.is_fitted
            and self.linear_temperature is not None
        ):
            linear_probas = self.linear_temperature.predict_proba(
                self._align_probas(
                    self.linear_component.predict_proba(transactions),
                    self.linear_component.classes_,
                    class_ids,
                )
            )

        knn_probas: np.ndarray | None = None
        max_sim: np.ndarray | None = None
        if active_knn is not None and active_knn.is_fitted and self.knn_temperature is not None:
            raw_knn, max_sim = active_knn.predict_proba_and_sim(transactions)
            knn_probas = self.knn_temperature.predict_proba(self._align_probas(raw_knn, active_knn.classes_, class_ids))

        rules, rule_probas, has_rule, rule_tiers, rule_supports = multi_tier_rule_votes(
            active_rules, transactions, class_ids
        )
        voters = Voters(
            lgbm=lgbm_probas,
            linear=linear_probas,
            nb=nb_probas,
            knn=knn_probas,
            rule_vote=rule_probas,
            rule_hit=has_rule,
            rule_conf=_rule_confidences(rules, has_rule),
            rule_tier=rule_tiers,
            rule_support=rule_supports,
            seen=lookup_seen(active_seen, transactions),
            purity=lookup_purity(active_purity, transactions),
            max_sim=max_sim,
            amount=np.array([t.amount for t in transactions], dtype=float),
        )
        combined = self.stack.predict_proba(voters)
        meta = meta_features(voters)

        predictions: list[TransactionPrediction] = []
        for i, txn in enumerate(transactions):
            rule = rules[i]
            detail = PredictionDetail(
                source="ensemble",
                rule_pattern=rule.merchant_pattern if rule else None,
                rule_category_id=rule.category_id if rule else None,
                rule_confidence=rule.confidence if rule else None,
                lgbm_probs=probs_by_category(class_ids, lgbm_probas[i]),
                linear_probs=probs_by_category(class_ids, linear_probas[i]) if linear_probas is not None else {},
                nb_probs=probs_by_category(class_ids, nb_probas[i]),
                knn_probs=probs_by_category(class_ids, knn_probas[i]) if knn_probas is not None else {},
                rule_probs=probs_by_category(class_ids, rule_probas[i]) if has_rule[i] else {},
                ensemble_probs=probs_by_category(class_ids, combined[i]),
                meta_features={name: float(value) for name, value in zip(META_NAMES, meta[i], strict=True)},
            )
            pred_idx = int(np.argmax(combined[i]))
            predictions.append(
                TransactionPrediction(
                    transaction_id=txn.generate_id(),
                    predicted_category_id=class_ids[pred_idx],
                    confidence_score=float(combined[i][pred_idx]),
                    feature_contributions=self._feature_contributions(nb_probas[i]),
                    detail=detail,
                )
            )

        return predictions

    def _feature_contributions(self, nb_probas: np.ndarray) -> dict[str, float]:
        """LightGBM's top global importances plus Naive Bayes' confidence, for the explanation view."""
        contributions: dict[str, float] = {}
        classifier = self.lgbm_component.classifier
        if hasattr(classifier, "feature_importances_"):
            importances = classifier.feature_importances_
            top_indices = np.argsort(importances)[-5:]
            total = float(importances[top_indices].sum()) or 1.0
            for idx in top_indices:
                if idx < len(self.lgbm_component.feature_names):
                    contributions[f"lgbm_{self.lgbm_component.feature_names[idx]}"] = float(importances[idx]) / total
        contributions["nb_text_features"] = float(np.max(nb_probas))
        return contributions

    def _save_ensemble_metadata(self) -> None:
        """Save ensemble model metadata to database."""
        self.session.query(ModelMetadataORM).update({"is_active": False})

        summary = self.training_summary or {}
        metadata = ModelMetadataORM(
            model_version=self.model_version,
            accuracy=summary.get("oof_accuracy", 0.0),
            feature_importance=json.dumps({"training_summary": summary}),
            parameters=json.dumps(
                {
                    "lgbm_params": self.config.lgbm_params,
                    "nb_alpha": self.config.nb_alpha,
                    "nb_use_complement": self.config.nb_use_complement,
                    "nb_max_features": self.config.nb_max_features,
                    "linear_c": self.config.linear_c,
                    "knn_k": self.config.knn_k,
                    "knn_tau": self.config.knn_tau,
                    "cv_folds": self.config.ensemble_cv_folds,
                    "stack_l2": self.config.stack_l2,
                }
            ),
            is_active=True,
        )

        self.session.add(metadata)
        self.session.commit()

    def save_model(self, model_path: Path) -> None:
        """Save trained ensemble model to disk."""
        if not self.is_trained:
            raise ValueError("Ensemble must be trained before saving")

        model_path.parent.mkdir(parents=True, exist_ok=True)

        lgbm_model_data = {
            "classifier": self.lgbm_component.classifier,
            "calibrator": self.lgbm_component.calibrator,
            "char_vectorizer": self.lgbm_component.char_vectorizer,
            "word_vectorizer": self.lgbm_component.word_vectorizer,
            "svd": self.lgbm_component.svd,
            "name_char_vectorizer": self.lgbm_component.name_char_vectorizer,
            "name_word_vectorizer": self.lgbm_component.name_word_vectorizer,
            "purpose_word_vectorizer": self.lgbm_component.purpose_word_vectorizer,
            "name_svd": self.lgbm_component.name_svd,
            "purpose_svd": self.lgbm_component.purpose_svd,
            "type_encoder": self.lgbm_component.type_encoder,
            "use_separated_text": self.lgbm_component._use_separated_text,
            "numerical_feature_names": self.lgbm_component.numerical_feature_names_,
            "label_encoder": self.lgbm_component.label_encoder,
            "feature_names": self.lgbm_component.feature_names,
            "classes_": self.lgbm_component.classes_,
            "model_version": self.lgbm_component.model_version,
            "config": self.lgbm_component.config.model_dump(),
        }

        ensemble_data = {
            "lgbm_model_data": lgbm_model_data,
            "linear_component": self.linear_component,
            "linear_temperature": self.linear_temperature,
            "nb_component": self.nb_component,
            "nb_temperature": self.nb_temperature,
            "knn_component": self.knn_component,
            "knn_temperature": self.knn_temperature,
            "stack": self.stack,
            "seen_counts": self.seen_counts,
            "purity_map": self.purity_map,
            "multi_tier_rules": self.multi_tier_rules,
            "classes_": self.classes_,
            "training_summary": self.training_summary,
            "model_version": self.model_version,
            "config": self.config.model_dump(),
        }

        with open(model_path, "wb") as f:
            pickle.dump(ensemble_data, f)
        self.model_id = model_fingerprint(model_path)

    def load_model(self, model_path: Path) -> None:
        """Load trained ensemble model from disk.

        Raises:
            IncompatibleModelError: The file was saved in another model format,
                by a FafyCat version this one cannot read.
        """
        retrain = "Retrain the model on the Settings page."
        try:
            with open(model_path, "rb") as f:
                ensemble_data = pickle.load(f)
        except (pickle.UnpicklingError, ImportError, AttributeError, EOFError) as e:
            raise IncompatibleModelError(f"The saved model cannot be read by this version ({e}). {retrain}") from e

        version = ensemble_data.get("model_version") if isinstance(ensemble_data, dict) else None
        if version != MODEL_VERSION:
            raise IncompatibleModelError(
                f"The saved model has format {version!r}, but this version needs {MODEL_VERSION!r}. {retrain}"
            )
        try:
            self._restore(ensemble_data)
        except KeyError as e:
            raise IncompatibleModelError(f"The saved model is missing {e}. {retrain}") from e
        self.model_id = model_fingerprint(model_path)
        self.is_trained = True

    def _restore(self, ensemble_data: dict[str, Any]) -> None:
        """Copy the saved components onto this ensemble."""
        lgbm_data = ensemble_data["lgbm_model_data"]
        self.lgbm_component = TransactionCategorizer(self.session, self.config)
        self.lgbm_component.classifier = lgbm_data["classifier"]
        self.lgbm_component.calibrator = lgbm_data["calibrator"]
        self.lgbm_component.label_encoder = lgbm_data["label_encoder"]
        self.lgbm_component.feature_names = lgbm_data["feature_names"]
        self.lgbm_component.classes_ = lgbm_data["classes_"]
        self.lgbm_component.model_version = lgbm_data["model_version"]
        self.lgbm_component.char_vectorizer = lgbm_data["char_vectorizer"]
        self.lgbm_component.word_vectorizer = lgbm_data["word_vectorizer"]
        self.lgbm_component.svd = lgbm_data["svd"]
        self.lgbm_component.name_char_vectorizer = lgbm_data["name_char_vectorizer"]
        self.lgbm_component.name_word_vectorizer = lgbm_data["name_word_vectorizer"]
        self.lgbm_component.purpose_word_vectorizer = lgbm_data["purpose_word_vectorizer"]
        self.lgbm_component.name_svd = lgbm_data["name_svd"]
        self.lgbm_component.purpose_svd = lgbm_data["purpose_svd"]
        self.lgbm_component.type_encoder = lgbm_data["type_encoder"]
        self.lgbm_component._use_separated_text = bool(lgbm_data["use_separated_text"])
        self.lgbm_component.numerical_feature_names_ = list(
            lgbm_data.get(
                "numerical_feature_names",
                self.lgbm_component.feature_extractor.get_numerical_feature_names(),
            )
        )
        self.lgbm_component.is_trained = True

        self.linear_component = ensemble_data["linear_component"]
        self.linear_temperature = ensemble_data["linear_temperature"]
        self.nb_component = ensemble_data["nb_component"]
        self.nb_temperature = ensemble_data["nb_temperature"]
        self.knn_component = ensemble_data["knn_component"]
        self.knn_temperature = ensemble_data["knn_temperature"]
        self.stack = ensemble_data["stack"]
        self.seen_counts = ensemble_data["seen_counts"]
        self.purity_map = ensemble_data["purity_map"]
        self.multi_tier_rules = ensemble_data["multi_tier_rules"]
        self.classes_ = ensemble_data["classes_"]
        self.training_summary = ensemble_data["training_summary"]
        self.model_version = ensemble_data["model_version"]

        # Reset live incremental cache so the first prediction checks the DB.
        self._live_signature = None
        self._live_rules = None
        self._live_knn = None
        self._live_seen = None
        self._live_purity = None

    def get_ensemble_explanation(self, transaction: TransactionInput) -> dict[str, Any]:
        """Get detailed explanation for ensemble prediction."""
        if not self.is_trained:
            raise ValueError("Ensemble must be trained before explanation")

        lgbm_explanation = self.lgbm_component.get_prediction_explanation(transaction)
        nb_explanation = self.nb_component.get_prediction_explanation(transaction)
        ensemble_pred = self.predict_with_confidence([transaction])[0]

        return {
            "ensemble_prediction": ensemble_pred,
            "lgbm_explanation": lgbm_explanation,
            "nb_explanation": nb_explanation,
            "training_summary": self.training_summary or {},
        }
