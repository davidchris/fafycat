"""Similarity-weighted soft-kNN voter for transaction categorization.

Computes cosine similarity over L2-normalized merchant + cleaned-purpose
character/word TF-IDF embeddings plus generic sector flags, combined with
amount proximity and sign agreement. Unlike parametric voters, it adapts
instantaneously to newly reviewed transactions between model retrains and
produces a ``max_sim`` nearest-merchant similarity signal for the stack.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse import hstack as sparse_hstack
from sklearn.feature_extraction.text import TfidfVectorizer

from ..core.models import TransactionInput
from .feature_extractor import MerchantCleaner, brand_key, extract_sector_flags
from .linear_classifier import _fit_tfidf_safe, _transform_tfidf_safe
from .sepa_parser import SepaFieldParser

_QUERY_CHUNK_SIZE = 512


class SimilarityKNNVoter:
    """Soft-kNN voter with merchant-similarity signal and fast live refresh."""

    def __init__(self, k: int = 15, tau: float = 0.07) -> None:
        """Initialize the soft-kNN voter.

        Args:
            k: Number of nearest training neighbors to aggregate.
            tau: Softmax kernel temperature over neighbor similarities.
        """
        self.k = k
        self.tau = tau
        self.cleaner = MerchantCleaner()
        self.sepa_parser = SepaFieldParser()

        self.name_char: TfidfVectorizer | None = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True
        )
        self.name_word: TfidfVectorizer | None = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w{2,}\b",
        )
        self.purp_char: TfidfVectorizer | None = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=10000
        )

        self.X_tr: csr_matrix | None = None
        self.Xm_tr: csr_matrix | None = None
        self.y_tr: np.ndarray | None = None
        self.w_tr: np.ndarray | None = None
        self.amt_tr: np.ndarray | None = None
        self.sign_tr: np.ndarray | None = None
        self.classes_: np.ndarray | None = None
        self.prior_: np.ndarray | None = None
        self.is_fitted = False

    @staticmethod
    def _l2_normalize(mat: csr_matrix) -> csr_matrix:
        if mat.shape[1] == 0:
            return mat
        norms = np.sqrt(np.asarray(mat.multiply(mat).sum(axis=1)).ravel())
        norms[norms == 0] = 1.0
        return mat.multiply(1.0 / norms[:, None]).tocsr()

    def _embed(
        self, transactions: list[TransactionInput], *, fit: bool
    ) -> tuple[csr_matrix, csr_matrix, np.ndarray, np.ndarray]:
        names = [
            f"{self.cleaner.clean(t.name).lower()} {brand_key(t.name, self.cleaner).lower()}".strip()
            for t in transactions
        ]
        purps = [self.sepa_parser.clean_purpose_for_ml(t.purpose) for t in transactions]
        secs = csr_matrix(
            np.asarray([extract_sector_flags(f"{n} {p}") for n, p in zip(names, purps, strict=True)], dtype=float)
        )

        if fit:
            assert self.name_char is not None and self.name_word is not None and self.purp_char is not None
            self.name_char, nc_mat = _fit_tfidf_safe(self.name_char, names)
            self.name_word, nw_mat = _fit_tfidf_safe(self.name_word, names)
            self.purp_char, pc_mat = _fit_tfidf_safe(self.purp_char, purps)
        else:
            nc_mat = _transform_tfidf_safe(self.name_char, names)
            nw_mat = _transform_tfidf_safe(self.name_word, names)
            pc_mat = _transform_tfidf_safe(self.purp_char, purps)

        Xm = self._l2_normalize(sparse_hstack([nc_mat * 1.6, nw_mat * 1.4], format="csr"))
        Xp = self._l2_normalize(pc_mat)
        X = self._l2_normalize(sparse_hstack([Xm * 1.8, Xp * 0.85, secs * 0.45], format="csr"))
        log_amt = np.log1p(np.abs([t.amount for t in transactions]))
        sign = np.array([1.0 if t.amount > 0 else -1.0 for t in transactions], dtype=float)
        return X, Xm, log_amt, sign

    def fit(
        self,
        transactions: list[TransactionInput],
        labels: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> SimilarityKNNVoter:
        """Index labeled transactions for similarity lookup."""
        if len(transactions) != len(labels):
            raise ValueError("Number of transactions must match number of labels")
        if not transactions:
            raise ValueError("Cannot fit SimilarityKNNVoter on empty transactions")

        # Reset vectorizers cleanly in case fit() is called more than once.
        self.name_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True)
        self.name_word = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w{2,}\b",
        )
        self.purp_char = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=10000
        )

        self.X_tr, self.Xm_tr, self.amt_tr, self.sign_tr = self._embed(transactions, fit=True)
        self.classes_ = np.unique(labels)
        self.y_tr = np.searchsorted(self.classes_, labels)
        self.w_tr = (
            np.ones(len(labels), dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        )
        counts = np.bincount(self.y_tr, weights=self.w_tr, minlength=len(self.classes_))
        self.prior_ = (counts + 1.0) / (counts.sum() + len(self.classes_))
        self.is_fitted = True
        return self

    def predict_proba_and_sim(self, transactions: list[TransactionInput]) -> tuple[np.ndarray, np.ndarray]:
        """Score transactions and return ``(probabilities, max_merchant_similarity)``."""
        if (
            not self.is_fitted
            or self.X_tr is None
            or self.Xm_tr is None
            or self.y_tr is None
            or self.w_tr is None
            or self.amt_tr is None
            or self.sign_tr is None
            or self.classes_ is None
            or self.prior_ is None
        ):
            raise ValueError("Voter must be fitted before prediction")

        n_q = len(transactions)
        n_cls = len(self.classes_)
        if n_q == 0:
            return np.zeros((0, n_cls), dtype=float), np.zeros(0, dtype=float)

        X_q, Xm_q, amt_q, sign_q = self._embed(transactions, fit=False)
        probs = np.zeros((n_q, n_cls), dtype=float)
        max_sim = np.zeros(n_q, dtype=float)
        k_eff = min(self.k, self.X_tr.shape[0])

        for start in range(0, n_q, _QUERY_CHUNK_SIZE):
            end = min(start + _QUERY_CHUNK_SIZE, n_q)
            sim_text = (X_q[start:end] @ self.X_tr.T).toarray()
            sim_m = (Xm_q[start:end] @ self.Xm_tr.T).toarray() if self.Xm_tr.shape[1] > 0 else np.zeros_like(sim_text)
            amt_diff = np.abs(amt_q[start:end, None] - self.amt_tr[None, :])
            sim_amt = np.exp(-amt_diff / 1.5)
            sign_match = (sign_q[start:end, None] == self.sign_tr[None, :]).astype(float)
            sim = 0.82 * sim_text + 0.12 * sim_amt + 0.06 * sign_match

            if k_eff < sim.shape[1]:
                top_idx = np.argpartition(-sim, k_eff - 1, axis=1)[:, :k_eff]
            else:
                top_idx = np.broadcast_to(np.arange(sim.shape[1]), (end - start, sim.shape[1]))

            for local_i in range(end - start):
                idx = top_idx[local_i]
                s = sim[local_i, idx]
                m_sim = float(sim_m[local_i, idx].max()) if len(idx) else 0.0
                max_sim[start + local_i] = m_sim
                w = np.exp((s - s.max()) / self.tau) * self.w_tr[idx] * np.clip(s, 0.0, 1.0)
                scores = np.bincount(self.y_tr[idx], weights=w, minlength=n_cls)
                smooth = 0.04 * max(0.05, 1.0 - m_sim)
                p = scores + smooth * self.prior_
                probs[start + local_i] = p / p.sum()

        return probs, max_sim

    def predict_proba(self, transactions: list[TransactionInput]) -> np.ndarray:
        """Predict class probabilities for transactions."""
        probs, _ = self.predict_proba_and_sim(transactions)
        return probs
