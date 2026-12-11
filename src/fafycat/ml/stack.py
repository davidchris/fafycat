"""The stacked ensemble: a class-symmetric conditional logit model over the voters.

LightGBM, Sparse Linear, Naive Bayes, Similarity-kNN, and the Multi-Tier
Merchant Rules each turn a transaction into a probability vector over the
categories. Rather than fitting an unconstrained per-class multinomial model
over all ``K`` classes (which requires ``O(K^2)`` parameters, shrinks rare-class
voter weights, and can only add per-class intercepts from scalar meta features),
:class:`SymmetricStack` shares a compact parameter vector (~56 parameters) across
every class:

    logit(i, c) = w . phi(i, c)

where ``phi(i, c)`` contains each voter's calibrated log-probability, probability,
margin, context-gated log-probabilities (entropy, seen-count, unseen indicator,
historical merchant purity, rule match), tier-specific rule evidence, nearest-
merchant similarity gating, and targeted agreement boosts applied exclusively to
the agreed-upon class ``c``. Out-of-fold inner temperature scaling ensures final
probabilities are well-calibrated at the auto-approve threshold.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from ..core.models import TransactionInput
from .calibration import EPS, TemperatureScaler, make_rare_aware_folds
from .feature_extractor import MerchantCleaner

META_NAMES: tuple[str, ...] = (
    "lgbm_top",
    "lgbm_entropy",
    "nb_top",
    "nb_entropy",
    "rule_top",
    "rule_entropy",
    "rule_hit",
    "rule_conf",
    "agree_lgbm_nb",
    "agree_lgbm_rule",
    "agree_nb_rule",
    "seen_log",
    "log_amount",
    "amount_sign",
    "linear_top",
    "knn_top",
    "max_sim",
    "merchant_purity",
    "rule_tier",
)
"""The Audit Trail meta features, in the column order :func:`meta_features` produces them."""


@dataclass
class Voters:
    """Level-0 outputs for a block of rows, all aligned to the same category columns.

    Attributes:
        lgbm: LightGBM probabilities, shape ``(n, K)``.
        nb: Naive Bayes probabilities, shape ``(n, K)``.
        rule_vote: Merchant Rule votes, shape ``(n, K)``; all-zero rows where no rule matched.
        rule_hit: Which rows a rule voted on, shape ``(n,)``.
        rule_conf: Confidence of the matched rule, 0 where none matched.
        seen: Training rows sharing the row's cleaned merchant pattern.
        amount: Signed transaction amount.
        linear: Optional Sparse Linear probabilities, shape ``(n, K)``.
        knn: Optional Similarity-kNN probabilities, shape ``(n, K)``.
        rule_tier: Optional integer rule tier per row (0=none, 1=exact/sign, 2=brand/IBAN/creditor, 3=partial).
        rule_support: Optional integer/float rule occurrence support count per row.
        purity: Optional historical category purity for the row's cleaned merchant in ``[0, 1]``.
        max_sim: Optional maximum merchant cosine similarity from Similarity-kNN in ``[0, 1]``.
    """

    lgbm: np.ndarray
    nb: np.ndarray
    rule_vote: np.ndarray
    rule_hit: np.ndarray
    rule_conf: np.ndarray
    seen: np.ndarray
    amount: np.ndarray
    linear: np.ndarray | None = None
    knn: np.ndarray | None = None
    rule_tier: np.ndarray | None = None
    rule_support: np.ndarray | None = None
    purity: np.ndarray | None = None
    max_sim: np.ndarray | None = None

    def rule_probs(self) -> np.ndarray:
        """The rule vote as a distribution: uniform on the rows no rule voted on."""
        out = self.rule_vote.copy()
        out[~self.rule_hit] = 1.0 / out.shape[1]
        return out

    def model_voters(self) -> list[tuple[str, np.ndarray]]:
        """Ordered list of ``(name, probabilities)`` for every active ML voter."""
        out: list[tuple[str, np.ndarray]] = [("lgbm", self.lgbm)]
        if self.linear is not None:
            out.append(("linear", self.linear))
        out.append(("nb", self.nb))
        if self.knn is not None:
            out.append(("knn", self.knn))
        return out

    def resolved_rule_tier(self) -> np.ndarray:
        """Rule tier per row, defaulting to 1 where a rule hit and 0 otherwise."""
        if self.rule_tier is not None:
            return np.asarray(self.rule_tier, dtype=int)
        return self.rule_hit.astype(int)

    def resolved_rule_support(self) -> np.ndarray:
        """Rule support count per row, defaulting to max(seen, 1) where a rule hit."""
        if self.rule_support is not None:
            return np.asarray(self.rule_support, dtype=float)
        return np.where(self.rule_hit, np.maximum(self.seen, 1.0), 0.0)

    def resolved_purity(self) -> np.ndarray:
        """Historical merchant purity per row, defaulting to rule_conf where a rule hit."""
        if self.purity is not None:
            return np.asarray(self.purity, dtype=float)
        return np.where(self.rule_hit, self.rule_conf, 0.0)

    def subset(self, idx: np.ndarray) -> Voters:
        """The same voters restricted to the rows in ``idx``."""
        return Voters(
            lgbm=self.lgbm[idx],
            nb=self.nb[idx],
            rule_vote=self.rule_vote[idx],
            rule_hit=self.rule_hit[idx],
            rule_conf=self.rule_conf[idx],
            seen=self.seen[idx],
            amount=self.amount[idx],
            linear=self.linear[idx] if self.linear is not None else None,
            knn=self.knn[idx] if self.knn is not None else None,
            rule_tier=self.rule_tier[idx] if self.rule_tier is not None else None,
            rule_support=self.rule_support[idx] if self.rule_support is not None else None,
            purity=self.purity[idx] if self.purity is not None else None,
            max_sim=self.max_sim[idx] if self.max_sim is not None else None,
        )


def seen_counts(visible: list[TransactionInput]) -> dict[str, int]:
    """How many of ``visible`` share each cleaned merchant pattern.

    Args:
        visible: The rows a model was trained on.

    Returns:
        Cleaned merchant pattern mapped to its row count. Empty patterns are skipped.
    """
    cleaner = MerchantCleaner()
    counts: dict[str, int] = {}
    for txn in visible:
        pattern = cleaner.clean(txn.name)
        if pattern:
            counts[pattern] = counts.get(pattern, 0) + 1
    return counts


def lookup_seen(counts: dict[str, int], transactions: list[TransactionInput]) -> np.ndarray:
    """The ``seen`` column for ``transactions``, read from :func:`seen_counts` output."""
    cleaner = MerchantCleaner()
    return np.array([counts.get(cleaner.clean(txn.name), 0) for txn in transactions], dtype=float)


def _entropy(p: np.ndarray) -> np.ndarray:
    """Shannon entropy per row, divided by ``log K`` so it lands in ``[0, 1]``."""
    if p.shape[1] < 2:
        return np.zeros(len(p))
    q = np.clip(p, EPS, 1.0)
    return -(q * np.log(q)).sum(axis=1) / np.log(p.shape[1])


def _margin(logp: np.ndarray) -> np.ndarray:
    """Per-class margin against the strongest rival class in log-probability space."""
    n, k = logp.shape
    if k < 2:
        return np.zeros_like(logp)
    top2_idx = np.argpartition(-logp, 1, axis=1)[:, :2]
    v0 = logp[np.arange(n), top2_idx[:, 0]]
    v1 = logp[np.arange(n), top2_idx[:, 1]]
    hi, lo = np.maximum(v0, v1), np.minimum(v0, v1)
    return logp - np.where(logp == hi[:, None], lo[:, None], hi[:, None])


def meta_features(v: Voters) -> np.ndarray:
    """The Audit Trail meta features of :data:`META_NAMES`, one row per transaction."""
    n = len(v.lgbm)
    rule = v.rule_probs()
    top_lgbm, top_nb, top_rule = v.lgbm.argmax(axis=1), v.nb.argmax(axis=1), rule.argmax(axis=1)
    hit = v.rule_hit.astype(float)
    linear_top = v.linear.max(axis=1) if v.linear is not None else np.zeros(n, dtype=float)
    knn_top = v.knn.max(axis=1) if v.knn is not None else np.zeros(n, dtype=float)
    max_sim = np.asarray(v.max_sim, dtype=float) if v.max_sim is not None else np.zeros(n, dtype=float)
    purity = v.resolved_purity()
    tier = v.resolved_rule_tier().astype(float)
    return np.column_stack(
        [
            v.lgbm.max(axis=1),
            _entropy(v.lgbm),
            v.nb.max(axis=1),
            _entropy(v.nb),
            rule.max(axis=1),
            _entropy(rule),
            hit,
            v.rule_conf,
            (top_lgbm == top_nb).astype(float),
            (top_lgbm == top_rule).astype(float) * hit,
            (top_nb == top_rule).astype(float) * hit,
            np.log1p(v.seen),
            np.log1p(np.abs(v.amount)),
            np.sign(v.amount),
            linear_top,
            knn_top,
            max_sim,
            purity,
            tier,
        ]
    )


def _logp(p: np.ndarray) -> np.ndarray:
    return np.log(np.clip(p, EPS, 1.0))


class SymmetricStack:
    """Class-symmetric conditional logit stack with context gating and OOF temperature calibration.

    Plain attributes only, so a fitted stack pickles cleanly with the ensemble.
    """

    def __init__(self, l2: float = 1.0, max_iter: int = 500, calibrate_oof: bool = True) -> None:
        self.l2 = l2
        self.max_iter = max_iter
        self.calibrate_oof = calibrate_oof
        self.w_: np.ndarray | None = None
        self.temp_: float = 1.0
        self.n_classes_: int = 0
        self.feature_names_: list[str] = []
        self.voter_names_: list[str] = []
        self.active_classes_: np.ndarray | None = None

    def build_tensor(self, v: Voters) -> tuple[np.ndarray, list[str]]:
        """Build the class-symmetric feature tensor of shape ``(n, K, D)`` and channel names."""
        rule_probs = v.rule_probs()
        n, k = rule_probs.shape
        col_ids = np.arange(k)[None, :]

        rule_tier = v.resolved_rule_tier()
        rule_supp = v.resolved_rule_support()
        purity = v.resolved_purity()

        seen_eff = np.maximum(v.seen, rule_supp)
        seen_log = np.log1p(seen_eff)[:, None]
        seen_zero = (seen_eff == 0).astype(float)[:, None]
        pur = purity[:, None]
        hit = v.rule_hit.astype(float)[:, None]
        is_exact = (rule_tier == 1).astype(float)[:, None]
        is_tier2 = (rule_tier == 2).astype(float)[:, None]
        is_partial = (rule_tier == 3).astype(float)[:, None]
        rconf = v.rule_conf[:, None]
        rsupp_log = np.log1p(rule_supp)[:, None]

        feats: list[np.ndarray] = []
        names: list[str] = []
        voters = v.model_voters()
        tops: list[np.ndarray] = []

        for vname, p in voters:
            lp = _logp(p)
            ent = _entropy(p)[:, None]
            top_idx = p.argmax(axis=1)
            is_top = (col_ids == top_idx[:, None]).astype(float)
            tops.append(top_idx)
            feats.extend(
                [
                    lp,
                    p,
                    lp * ent,
                    lp * seen_log,
                    lp * seen_zero,
                    lp * pur,
                    lp * hit,
                    is_top,
                    np.clip(_margin(lp), -5.0, 5.0),
                ]
            )
            names.extend(
                [
                    f"{vname}_logp",
                    f"{vname}_prob",
                    f"{vname}_logp_x_ent",
                    f"{vname}_logp_x_seen",
                    f"{vname}_logp_x_unseen",
                    f"{vname}_logp_x_purity",
                    f"{vname}_logp_x_rule_hit",
                    f"{vname}_is_top",
                    f"{vname}_margin",
                ]
            )

        rlp = _logp(rule_probs)
        r_top = rule_probs.argmax(axis=1)
        is_rtop = (col_ids == r_top[:, None]).astype(float) * hit
        feats.extend(
            [
                rlp * is_exact,
                rlp * is_tier2,
                rlp * is_partial,
                rlp * rconf,
                is_rtop * rconf,
                is_rtop * rsupp_log,
                is_rtop * pur,
            ]
        )
        names.extend(
            [
                "rule_logp_exact",
                "rule_logp_tier2",
                "rule_logp_partial",
                "rule_logp_conf",
                "rule_top_conf",
                "rule_top_support",
                "rule_top_purity",
            ]
        )

        n_v = len(voters)
        for a in range(n_v):
            for b in range(a + 1, n_v):
                feats.append(((tops[a] == tops[b])[:, None] & (col_ids == tops[a][:, None])).astype(float))
                names.append(f"agree_{voters[a][0]}_{voters[b][0]}")
        for a in range(n_v):
            feats.append(((tops[a] == r_top)[:, None] & (col_ids == r_top[:, None])).astype(float) * hit)
            names.append(f"agree_{voters[a][0]}_rule")
        if n_v >= 2:
            all_eq = np.ones(n, dtype=bool)
            for a in range(1, n_v):
                all_eq &= tops[a] == tops[0]
            feats.append((all_eq[:, None] & (col_ids == tops[0][:, None])).astype(float))
            names.append("agree_all_voters")

        if v.knn is not None and v.max_sim is not None:
            ms = np.asarray(v.max_sim, dtype=float)[:, None]
            knn_top = v.knn.argmax(axis=1)
            feats.append(_logp(v.knn) * ms)
            feats.append((col_ids == knn_top[:, None]).astype(float) * ms)
            names.extend(["knn_logp_x_sim", "knn_top_x_sim"])

        return np.stack(feats, axis=-1), names

    def _fit_weights(self, x_tensor: np.ndarray, y: np.ndarray, sw: np.ndarray) -> np.ndarray:
        n, _, d = x_tensor.shape
        sw_norm = sw / np.clip(sw.sum(), EPS, None)
        rows = np.arange(n)

        def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            logits = np.tensordot(x_tensor, w, axes=([-1], [0]))
            lse = logsumexp(logits, axis=1, keepdims=True)
            log_probs = logits - lse
            probs = np.exp(log_probs)
            nll = -float(np.sum(sw_norm * log_probs[rows, y])) + 0.5 * self.l2 * float(np.dot(w, w)) / max(1, n)
            diff = probs
            diff[rows, y] -= 1.0
            diff *= sw_norm[:, None]
            grad = np.tensordot(diff, x_tensor, axes=([0, 1], [0, 1])) + (self.l2 / max(1, n)) * w
            return nll, grad

        res = minimize(
            loss_and_grad, np.zeros(d, dtype=float), jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter}
        )
        return np.asarray(res.x, dtype=float)

    def fit(
        self,
        v: Voters,
        y: np.ndarray,
        n_classes: int,
        sample_weight: np.ndarray | None = None,
        *,
        mask_unseen_classes: bool = True,
    ) -> SymmetricStack:
        """Fit the class-symmetric stack on out-of-fold voter outputs.

        Args:
            v: Voters for the training rows, produced out-of-fold.
            y: Integer labels encoded ``0..n_classes-1``.
            n_classes: Total category columns.
            sample_weight: Optional weight per row; equal weights when None.
            mask_unseen_classes: If True, classes absent from ``y`` predict 0.0.
                Set False when rare classes exist in Level-0 voters but were
                masked out of OOF calibration because they had only 1 sample.

        Returns:
            Self, fitted.
        """
        self.n_classes_ = n_classes
        self.voter_names_ = [name for name, _ in v.model_voters()]
        present = np.unique(y)
        self.active_classes_ = present if (mask_unseen_classes and len(present) < n_classes) else None

        x_tensor, names = self.build_tensor(v)
        self.feature_names_ = names
        n = len(y)
        sw = np.ones(n, dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)

        if n_classes < 2 or len(present) < 2:
            w = np.zeros(x_tensor.shape[-1], dtype=float)
            if n_classes >= 2 and self.voter_names_:
                voter_weight = 1.0 / len(self.voter_names_)
                for j, fname in enumerate(names):
                    if fname.endswith("_logp"):
                        w[j] = voter_weight
                    elif fname == "rule_logp_exact":
                        w[j] = 0.5
            self.w_ = w
            self.temp_ = 1.0
            return self

        self.w_ = self._fit_weights(x_tensor, y, sw)

        if self.calibrate_oof and n >= 10:
            folds = make_rare_aware_folds(y, n_splits=5, seed=1)
            oof_p = np.zeros((n, n_classes), dtype=float)
            for ti, vi in folds:
                wi = self._fit_weights(x_tensor[ti], y[ti], sw[ti])
                oof_p[vi] = softmax(np.tensordot(x_tensor[vi], wi, axes=([-1], [0])), axis=1)
            self.temp_ = TemperatureScaler(bounds=(0.5, 5.0)).fit(oof_p, y, sw).temperature_
        else:
            self.temp_ = 1.0

        return self

    def predict_proba(self, v: Voters) -> np.ndarray:
        """Probabilities of shape ``(n, n_classes)``, rows summing to 1."""
        if self.w_ is None:
            raise ValueError("Stack must be fitted before prediction")
        n = len(v.lgbm)
        if self.n_classes_ == 1:
            return np.ones((n, 1), dtype=float)
        x_tensor, _ = self.build_tensor(v)
        logits = np.tensordot(x_tensor, self.w_, axes=([-1], [0])) / self.temp_
        if self.active_classes_ is not None:
            masked = np.full_like(logits, -np.inf)
            masked[:, self.active_classes_] = logits[:, self.active_classes_]
            probs = softmax(masked, axis=1)
            probs = np.where(np.isfinite(probs), probs, 0.0)
            row_sums = probs.sum(axis=1, keepdims=True)
            probs = probs / np.clip(row_sums, EPS, None)
            return probs
        return softmax(logits, axis=1)

    def block_importance(self) -> dict[str, float]:
        """Absolute shared weights grouped by voter, rule, and key meta channels."""
        if self.w_ is None:
            raise ValueError("Stack must be fitted before reading its coefficients")
        by_name = {name: abs(float(val)) for name, val in zip(self.feature_names_, self.w_, strict=True)}
        rule_logp_vals = [
            by_name[k]
            for k in ("rule_logp_exact", "rule_logp_tier2", "rule_logp_partial", "rule_logp_conf")
            if k in by_name
        ]
        rule_hit_vals = [by_name[k] for k in ("rule_top_conf", "rule_top_support", "rule_top_purity") if k in by_name]
        out: dict[str, float] = {
            "lgbm_logp": by_name.get("lgbm_logp", 0.0),
            "nb_logp": by_name.get("nb_logp", 0.0),
            "rule_logp": float(np.mean(rule_logp_vals)) if rule_logp_vals else 0.0,
            "rule_hit": float(np.mean(rule_hit_vals)) if rule_hit_vals else 0.0,
        }
        if "linear_logp" in by_name:
            out["linear_logp"] = by_name["linear_logp"]
        if "knn_logp" in by_name:
            out["knn_logp"] = by_name["knn_logp"]
        out.update(by_name)
        return out


class StackLR(SymmetricStack):
    """Backward-compatible alias for :class:`SymmetricStack`.

    Accepts the legacy ``c`` inverse-regularization parameter alongside ``l2``.
    """

    def __init__(
        self,
        c: float | None = None,
        max_iter: int = 500,
        l2: float = 1.0,
        calibrate_oof: bool = True,
    ) -> None:
        effective_l2 = l2 if c is None else max(0.1, min(10.0, 1.0 / max(c, 1e-3) * 0.03))
        super().__init__(l2=effective_l2, max_iter=max_iter, calibrate_oof=calibrate_oof)
        self.c = c
