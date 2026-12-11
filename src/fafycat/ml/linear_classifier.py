"""Sparse linear (multinomial logistic regression) voter for transaction categorization.

Combines field-separated character and word TF-IDF representations of merchant
name and cleaned purpose text with structured exact/interaction identifiers
(cleaned merchant, brand key, sign- and amount-bucket interactions, SEPA
Creditor-ID, validated IBAN, banking transaction type), generic personal-finance
sector indicators, and scaled numerical/calendar cues.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse import hstack as sparse_hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..core.models import TransactionInput
from .feature_extractor import MerchantCleaner, brand_key, extract_sector_flags
from .sepa_parser import SepaFieldParser


def _fit_tfidf_safe(vectorizer: TfidfVectorizer, texts: list[str]) -> tuple[TfidfVectorizer | None, csr_matrix]:
    """Fit a TF-IDF vectorizer, relaxing min_df or returning a 0-column matrix on empty text."""
    try:
        mat = vectorizer.fit_transform(texts)
        return vectorizer, csr_matrix(mat)
    except ValueError:
        if vectorizer.min_df != 1:
            relaxed = TfidfVectorizer(**{**vectorizer.get_params(), "min_df": 1})
            try:
                mat = relaxed.fit_transform(texts)
                return relaxed, csr_matrix(mat)
            except ValueError:
                pass
        return None, csr_matrix((len(texts), 0), dtype=float)


def _transform_tfidf_safe(vectorizer: TfidfVectorizer | None, texts: list[str]) -> csr_matrix:
    """Transform texts using a possibly-disabled TF-IDF vectorizer."""
    if vectorizer is None:
        return csr_matrix((len(texts), 0), dtype=float)
    return csr_matrix(vectorizer.transform(texts))


class SparseLinearClassifier:
    """High-dimensional L2-regularized multinomial logistic regression voter."""

    def __init__(self, c: float = 3.0, max_iter: int = 600) -> None:
        """Initialize the sparse linear voter.

        Args:
            c: Inverse L2 regularization strength for LogisticRegression.
            max_iter: Maximum L-BFGS iterations.
        """
        self.c = c
        self.max_iter = max_iter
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
            max_features=15000,
        )
        self.purp_word: TfidfVectorizer | None = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b\w{2,}\b",
            max_features=10000,
        )
        self.purp_char: TfidfVectorizer | None = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=3,
            max_df=0.95,
            sublinear_tf=True,
            max_features=15000,
        )
        self.id_ohe = OneHotEncoder(handle_unknown="ignore", min_frequency=1)
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=c, max_iter=max_iter, solver="lbfgs")
        self.classes_: np.ndarray | None = None
        self._single_class = False
        self.is_fitted = False

    def _build_matrix(self, transactions: list[TransactionInput], *, fit: bool) -> csr_matrix:
        names = [self.cleaner.clean(t.name) for t in transactions]
        names_low = [n.lower() for n in names]
        purps = [self.sepa_parser.clean_purpose_for_ml(t.purpose) for t in transactions]

        cats: list[list[str]] = []
        nums: list[list[float]] = []
        secs: list[list[float]] = []
        for t, mc, pc in zip(transactions, names, purps, strict=True):
            bk = brand_key(t.name, self.cleaner)
            combined_raw = f"{t.name} {t.purpose}"
            cred = self.sepa_parser.extract_creditor_id(combined_raw) or ""
            iban = self.sepa_parser.extract_iban(combined_raw) or ""
            ttype = self.sepa_parser.extract_transaction_type(t.purpose)
            sign = "pos" if t.amount > 0 else "neg"
            amt = abs(t.amount)
            b_coarse = int(np.floor(np.log10(amt + 1.0) * 2))
            b_fine = int(np.floor(np.log1p(amt) * 2))
            cats.append(
                [
                    mc,
                    f"{mc}|{sign}",
                    f"{mc}|b{b_coarse}|{sign}",
                    bk,
                    cred,
                    iban,
                    iban[:8] if iban else "",
                    ttype,
                    f"c{b_coarse}|{sign}",
                    f"f{b_fine}|{sign}",
                    f"{sign}:{t.amount:.2f}",
                    t.currency,
                ]
            )
            nums.append(
                [
                    float(np.log1p(amt)),
                    1.0 if t.amount > 0 else -1.0,
                    float(amt % 10 == 0),
                    float(amt % 1 == 0),
                    float(abs((amt % 1) - 0.99) < 0.015),
                    float(np.sin(2 * np.pi * t.date.day / 31.0)),
                    float(np.cos(2 * np.pi * t.date.day / 31.0)),
                    float(t.date.day <= 5),
                    float(t.date.day >= 25),
                    float(t.date.weekday() >= 5),
                    float(bool(cred)),
                    float(bool(iban)),
                    float("visa" in t.name.lower()),
                    float("paypal" in t.name.lower() or "paypal" in t.purpose.lower()),
                ]
            )
            secs.append(extract_sector_flags(f"{mc} {pc}"))

        nums_arr = np.asarray(nums, dtype=float)
        secs_csr = csr_matrix(np.asarray(secs, dtype=float) * 0.8)

        if fit:
            assert self.name_word is not None and self.name_char is not None
            assert self.purp_word is not None and self.purp_char is not None
            self.name_word, nw_mat = _fit_tfidf_safe(self.name_word, names_low)
            self.name_char, nc_mat = _fit_tfidf_safe(self.name_char, names_low)
            self.purp_word, pw_mat = _fit_tfidf_safe(self.purp_word, purps)
            self.purp_char, pc_mat = _fit_tfidf_safe(self.purp_char, purps)
            id_mat = csr_matrix(self.id_ohe.fit_transform(cats)) * 2.0
            num_mat = csr_matrix(self.scaler.fit_transform(nums_arr) * 0.5)
        else:
            nw_mat = _transform_tfidf_safe(self.name_word, names_low)
            nc_mat = _transform_tfidf_safe(self.name_char, names_low)
            pw_mat = _transform_tfidf_safe(self.purp_word, purps)
            pc_mat = _transform_tfidf_safe(self.purp_char, purps)
            id_mat = csr_matrix(self.id_ohe.transform(cats)) * 2.0
            num_mat = csr_matrix(self.scaler.transform(nums_arr) * 0.5)

        return sparse_hstack(
            [nw_mat * 2.0, nc_mat * 2.0, pw_mat, pc_mat, id_mat, secs_csr, num_mat],
            format="csr",
        )

    def fit(
        self,
        transactions: list[TransactionInput],
        labels: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> SparseLinearClassifier:
        """Train the sparse linear voter on labeled transactions."""
        if len(transactions) != len(labels):
            raise ValueError("Number of transactions must match number of labels")
        unique_classes = np.unique(labels)
        if len(unique_classes) == 1:
            self.classes_ = unique_classes
            self._single_class = True
            self.is_fitted = True
            return self
        self._single_class = False
        X = self._build_matrix(transactions, fit=True)
        self.clf = LogisticRegression(C=self.c, max_iter=self.max_iter, solver="lbfgs")
        self.clf.fit(X, labels, sample_weight=sample_weight)
        self.classes_ = np.asarray(self.clf.classes_)
        self.is_fitted = True
        return self

    def predict_proba(self, transactions: list[TransactionInput]) -> np.ndarray:
        """Predict class probabilities for transactions."""
        if not self.is_fitted:
            raise ValueError("Classifier must be fitted before prediction")
        if not transactions:
            n_cls = len(self.classes_) if self.classes_ is not None else 0
            return np.zeros((0, n_cls), dtype=float)
        if self._single_class:
            return np.ones((len(transactions), 1), dtype=float)
        return self.clf.predict_proba(self._build_matrix(transactions, fit=False))
