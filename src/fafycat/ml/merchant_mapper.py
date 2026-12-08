"""Rule-based merchant mapping system.

A Merchant Rule maps a cleaned merchant name to a category. Rules are derived
data: rebuilt from the training labels (Human Labels and Trusted Auto-accepts, see
:mod:`fafycat.ml.human_labels`) on every training run, never edited by hand.
In the ensemble a rule is a third voter beside LightGBM and Naive Bayes; the
stack reads its vote as meta features. The single-model Categorizer, the
non-default fallback, still lets a rule decide on its own at
``RULE_OVERRIDE_CONFIDENCE``.
"""

import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from datetime import date, datetime
from typing import Any, NamedTuple, cast

import numpy as np
from sqlalchemy import func
from sqlalchemy.orm import Session

from ..core.database import CategoryORM, MerchantMappingORM, TransactionORM
from ..core.models import MerchantMapping, TransactionInput
from .feature_extractor import MerchantCleaner, brand_key
from .human_labels import training_label_criterion
from .sepa_parser import SepaFieldParser

RULE_OVERRIDE_CONFIDENCE = 0.98
"""Confidence at which a rule decides alone in the single-model Categorizer.

Only a rule backed by three or more agreeing reviews reaches this bar (see
:data:`RULE_CONFIDENCE_CAPS`). The ensemble ignores it: there a rule is a
voter the stack reads, never a decision.
"""

RULE_MIN_SHARE = 0.8
"""Minimum share of one category among a merchant's reviews to form a rule."""

RULE_CONFIDENCE_CAPS = (0.90, 0.95, 0.98)
"""Confidence cap for a rule backed by one, two, and three or more reviews.

A rule forms after the first review so the label propagates to the next
import at once, but it speaks quietly until more reviews agree. Rules never
claim certainty; the last cap leaves room for the reviewer to disagree.
Measured in experiments/03-rule-after-one-review: a flat 0.98 after one
review breaks the auto-approve error budget, this schedule does not.
"""

RULE_MAX_CONFIDENCE = RULE_CONFIDENCE_CAPS[-1]
"""The most a rule may ever claim."""

RULE_MIN_REVIEWS = 1
"""Reviews a merchant pattern needs before it can form a rule."""


def rule_confidence(share: float, review_count: int) -> float:
    """Confidence of a rule from its majority share and how many reviews back it.

    Args:
        share: Share of the majority category among the reviews, in (0, 1].
        review_count: Number of reviews the rule is derived from.

    Returns:
        ``share`` capped by the :data:`RULE_CONFIDENCE_CAPS` entry for ``review_count``.
    """
    cap = RULE_CONFIDENCE_CAPS[min(review_count, len(RULE_CONFIDENCE_CAPS)) - 1]
    return min(cap, share)


def refresh_rule_for_pattern(session: Session, pattern: str, min_occurrences: int = RULE_MIN_REVIEWS) -> bool:
    """Recompute the Merchant Rule for a single merchant pattern and commit.

    Applies the same bar as a full rebuild (``min_occurrences`` reviews and a
    ``RULE_MIN_SHARE`` majority category), so a rule appears as soon as the
    reviews support it and disappears again once they diverge. Reads the
    stored ``merchant_pattern`` column rather than re-cleaning names, which
    keeps the work to one indexed lookup.

    Args:
        session: Open database session. Committed by this function.
        pattern: Cleaned merchant name to recompute. Empty patterns are ignored.
        min_occurrences: Minimum number of reviews required to form a rule.

    Returns:
        True if a rule exists for the pattern afterwards, False otherwise.
    """
    if not pattern:
        return False

    rows = (
        session.query(TransactionORM.category_id, func.count(TransactionORM.id), func.max(TransactionORM.date))
        .filter(
            TransactionORM.merchant_pattern == pattern,
            training_label_criterion(),
        )
        .group_by(TransactionORM.category_id)
        .all()
    )

    counts: Counter[int] = Counter()
    last_seen: date | None = None
    for category_id, count, seen in rows:
        counts[int(category_id)] += int(count)
        seen_date = seen if isinstance(seen, date) else date.fromisoformat(str(seen)[:10])
        last_seen = seen_date if last_seen is None else max(last_seen, seen_date)

    existing = session.query(MerchantMappingORM).filter(MerchantMappingORM.merchant_pattern == pattern).first()

    total = sum(counts.values())
    category_id, top = counts.most_common(1)[0] if counts else (None, 0)
    qualifies = bool(counts) and total >= min_occurrences and top >= total * RULE_MIN_SHARE

    if not qualifies:
        if existing is not None:
            session.delete(existing)
            session.commit()
        return False

    mapping = existing or MerchantMappingORM(merchant_pattern=pattern)
    if existing is None:
        session.add(mapping)
    mapping.category_id = category_id
    mapping.confidence = rule_confidence(top / total, total)
    mapping.occurrence_count = total
    mapping.last_seen = last_seen
    session.commit()
    return True


PARTIAL_MATCH_PENALTY = 0.9
"""A rule matched on shared words, not exactly, speaks with less confidence."""

PARTIAL_MATCH_MIN_LENGTH = 5
"""Shorter patterns ("DM", "BVG") match exactly only; as words they occur in too many names."""


def _words(name: str) -> set[str]:
    """Words of a cleaned merchant name; spaces and punctuation both separate them."""
    return set(re.findall(r"\w+", name))


class DerivedRule(NamedTuple):
    """One Merchant Rule as computed from reviewed transactions."""

    category_id: int
    confidence: float
    review_count: int
    last_seen: date


def derive_rules(
    reviews: Iterable[tuple[str, int, date]], min_occurrences: int = RULE_MIN_REVIEWS
) -> dict[str, DerivedRule]:
    """Compute Merchant Rules from reviewed transactions.

    Pure, so the same logic serves the rebuild from the database and the
    leakage-free rule set the ensemble derives from a training split while it
    optimises weights.

    Args:
        reviews: One ``(merchant_name, category_id, date)`` per reviewed transaction.
        min_occurrences: Reviews a merchant needs before it can form a rule.

    Returns:
        Cleaned merchant pattern mapped to its rule. A pattern forms a rule only
        when it has enough reviews and one category holds at least
        ``RULE_MIN_SHARE`` of them.
    """
    cleaner = MerchantCleaner()
    per_pattern: dict[str, Counter[int]] = defaultdict(Counter)
    last_seen: dict[str, date] = {}
    for raw_name, category_id, seen in reviews:
        pattern = cleaner.clean(str(raw_name))
        if not pattern:
            continue
        per_pattern[pattern][int(category_id)] += 1
        seen_date = seen if isinstance(seen, date) else date.fromisoformat(str(seen)[:10])
        last_seen[pattern] = max(seen_date, last_seen.get(pattern, seen_date))

    rules: dict[str, DerivedRule] = {}
    for pattern, counts in per_pattern.items():
        total = sum(counts.values())
        category_id, top = counts.most_common(1)[0]
        share = top / total
        if total >= min_occurrences and share >= RULE_MIN_SHARE:
            rules[pattern] = DerivedRule(category_id, rule_confidence(share, total), total, last_seen[pattern])
    return rules


class MerchantRuleSet:
    """Merchant Rules held in memory, matched against raw merchant names.

    Kept apart from the database so a rule set derived from a training split
    matches merchants exactly like the stored one does.
    """

    def __init__(self, rules: dict[str, tuple[int, float]]) -> None:
        self.rules = rules
        self._cleaner = MerchantCleaner()
        self._by_word: dict[str, set[str]] = defaultdict(set)
        """Partial-match candidates: each word of a long enough pattern mapped to its patterns."""
        for pattern in rules:
            if len(pattern) >= PARTIAL_MATCH_MIN_LENGTH:
                for word in _words(pattern):
                    self._by_word[word].add(pattern)

    @classmethod
    def from_derived(cls, derived: dict[str, DerivedRule]) -> "MerchantRuleSet":
        """Build a rule set from the output of :func:`derive_rules`."""
        return cls({pattern: (rule.category_id, rule.confidence) for pattern, rule in derived.items()})

    def get_category(self, merchant_name: str) -> MerchantMapping | None:
        """Find the rule for a merchant: exact match first, then partial.

        A partial match needs every word of the rule's pattern to appear as a
        whole word in the merchant name ("AMAZON" matches "AMAZON MARKETPLACE"
        and "AMAZON.COM", never "AMAZING THAI"; spaces and punctuation
        separate words), and the pattern must be at least
        ``PARTIAL_MATCH_MIN_LENGTH`` characters long. When several rules
        match, the most specific wins: most words, then longest, then
        alphabetical, so the result never depends on rule order.

        Args:
            merchant_name: Raw merchant name as imported.

        Returns:
            The matching rule, or None. A partial match reports its confidence
            reduced by ``PARTIAL_MATCH_PENALTY``.
        """
        clean_merchant = self._cleaner.clean(merchant_name)
        if not clean_merchant:
            return None

        exact = self.rules.get(clean_merchant)
        if exact is not None:
            return MerchantMapping(merchant_pattern=clean_merchant, category_id=exact[0], confidence=exact[1])

        merchant_words = _words(clean_merchant)
        candidates = set().union(*(self._by_word.get(word, set()) for word in merchant_words))
        matches = [p for p in candidates if p in self.rules and _words(p) <= merchant_words]
        if not matches:
            return None

        pattern = min(matches, key=lambda p: (-len(_words(p)), -len(p), p))
        category_id, confidence = self.rules[pattern]
        return MerchantMapping(
            merchant_pattern=pattern,
            category_id=category_id,
            confidence=confidence * PARTIAL_MATCH_PENALTY,
        )


BRAND_MATCH_PENALTY = 0.96
"""Confidence discount when a rule matches via rail-/branch-normalized brand key."""

IBAN_MATCH_PENALTY = 0.96
"""Confidence discount when a rule matches via validated counterparty IBAN."""

CREDITOR_MATCH_PENALTY = 0.94
"""Confidence discount when a rule matches via SEPA Creditor-ID."""

BRAND_MATCH_MIN_LENGTH = 4
"""Minimum character length for a brand-key rule match."""


def merchant_purity_map(
    transactions: list[TransactionInput],
    labels: np.ndarray,
    weights: np.ndarray | None = None,
) -> dict[str, tuple[float, float]]:
    """Compute historical category purity and weighted count per cleaned merchant.

    Args:
        transactions: Training transactions.
        labels: Category ids aligned with ``transactions``.
        weights: Optional per-row weights; uniform 1.0 when None.

    Returns:
        Mapping from cleaned merchant pattern to ``(majority_share, total_weight)``.
    """
    cleaner = MerchantCleaner()
    row_weights = np.ones(len(transactions), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    agg: dict[str, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    for txn, label, w in zip(transactions, labels, row_weights, strict=True):
        mc = cleaner.clean(txn.name)
        if mc:
            agg[mc][int(label)] += float(w)
    out: dict[str, tuple[float, float]] = {}
    for mc, cat_weights in agg.items():
        total = sum(cat_weights.values())
        if total > 0:
            out[mc] = (max(cat_weights.values()) / total, total)
    return out


def lookup_purity(purity_map: dict[str, tuple[float, float]], transactions: list[TransactionInput]) -> np.ndarray:
    """Look up historical category purity (0.0 for unseen merchants) per transaction."""
    cleaner = MerchantCleaner()
    return np.array([purity_map.get(cleaner.clean(txn.name), (0.0, 0.0))[0] for txn in transactions], dtype=float)


class MultiTierRuleSet:
    """Three-tier rule voter matching exact/sign-split, brand/IBAN/Creditor-ID, and partial words.

    Tiers:
        1. Exact cleaned merchant (with sign-split override when credits and
           debits for the same merchant consistently belong to different categories).
        2. Rail-/branch-invariant ``brand_key``, validated ISO 13616 IBAN, or SEPA Creditor-ID.
        3. Whole-word partial match against exact cleaned merchant patterns.
    """

    def __init__(
        self,
        exact: dict[str, tuple[int, float, int]],
        exact_sign: dict[tuple[str, int], tuple[int, float, int]] | None = None,
        brand: dict[str, tuple[int, float, int]] | None = None,
        creditor: dict[str, tuple[int, float, int]] | None = None,
        iban: dict[str, tuple[int, float, int]] | None = None,
    ) -> None:
        self.exact = exact
        self.exact_sign = exact_sign or {}
        self.brand = brand or {}
        self.creditor = creditor or {}
        self.iban = iban or {}
        self._cleaner = MerchantCleaner()
        self._sepa_parser = SepaFieldParser()
        self._by_word: dict[str, set[str]] = defaultdict(set)
        for pat in exact:
            if len(pat) >= PARTIAL_MATCH_MIN_LENGTH:
                for word in _words(pat):
                    self._by_word[word].add(pat)

    @classmethod
    def from_rule_set(cls, rule_set: MerchantRuleSet) -> "MultiTierRuleSet":
        """Wrap a plain :class:`MerchantRuleSet` (e.g. from stored mappings or tests)."""
        exact = {pat: (cid, conf, 1) for pat, (cid, conf) in rule_set.rules.items()}
        return cls(exact=exact)

    @classmethod
    def fit(
        cls,
        transactions: list[TransactionInput],
        labels: np.ndarray,
        weights: np.ndarray | None = None,
        min_occurrences: int = RULE_MIN_REVIEWS,
    ) -> "MultiTierRuleSet":
        """Derive multi-tier rules from labeled transactions without touching the database."""
        cleaner = MerchantCleaner()
        sepa = SepaFieldParser()
        row_weights = np.ones(len(transactions), dtype=float) if weights is None else np.asarray(weights, dtype=float)

        def _build(keys: list[object]) -> dict[Any, tuple[int, float, int]]:
            agg: dict[Any, dict[int, float]] = defaultdict(lambda: defaultdict(float))
            counts: Counter[Any] = Counter()
            for key, label, wi in zip(keys, labels, row_weights, strict=True):
                if not key:
                    continue
                agg[key][int(label)] += float(wi)
                counts[key] += 1
            out: dict[Any, tuple[int, float, int]] = {}
            for key, cat_w in agg.items():
                total_w = sum(cat_w.values())
                cnt = counts[key]
                if cnt < min_occurrences or total_w <= 0:
                    continue
                top_cat, top_w = max(cat_w.items(), key=lambda kv: kv[1])
                share = top_w / total_w
                if share >= RULE_MIN_SHARE:
                    out[key] = (top_cat, rule_confidence(share, cnt), cnt)
            return out

        m_exact = [cleaner.clean(t.name) for t in transactions]
        m_sign: list[object] = [
            (mc, 1 if t.amount > 0 else -1) if mc else None for mc, t in zip(m_exact, transactions, strict=True)
        ]
        m_brand = [brand_key(t.name, cleaner) for t in transactions]
        m_cred = [sepa.extract_creditor_id(f"{t.name} {t.purpose}") or "" for t in transactions]
        m_iban = [sepa.extract_iban(f"{t.name} {t.purpose}") or "" for t in transactions]
        return cls(
            exact=_build(list(m_exact)),
            exact_sign=_build(m_sign),
            brand=_build(list(m_brand)),
            creditor=_build(list(m_cred)),
            iban=_build(list(m_iban)),
        )

    def get_category(self, merchant_name: str) -> MerchantMapping | None:
        """Match by merchant name alone (exact -> brand -> partial), compatible with MerchantRuleSet."""
        mc = self._cleaner.clean(merchant_name)
        if mc and mc in self.exact:
            cid, conf, cnt = self.exact[mc]
            return MerchantMapping(merchant_pattern=mc, category_id=cid, confidence=conf, occurrence_count=cnt)
        bk = brand_key(merchant_name, self._cleaner)
        if bk and len(bk) >= BRAND_MATCH_MIN_LENGTH and bk in self.brand:
            cid, conf, cnt = self.brand[bk]
            return MerchantMapping(
                merchant_pattern=bk,
                category_id=cid,
                confidence=conf * BRAND_MATCH_PENALTY,
                occurrence_count=cnt,
            )
        return self._partial_match(mc)

    def _partial_match(self, clean_merchant: str) -> MerchantMapping | None:
        if not clean_merchant:
            return None
        merchant_words = _words(clean_merchant)
        candidates = set().union(*(self._by_word.get(word, set()) for word in merchant_words))
        matches = [p for p in candidates if p in self.exact and _words(p) <= merchant_words]
        if not matches:
            return None
        pattern = min(matches, key=lambda p: (-len(_words(p)), -len(p), p))
        cid, conf, cnt = self.exact[pattern]
        return MerchantMapping(
            merchant_pattern=pattern,
            category_id=cid,
            confidence=conf * PARTIAL_MATCH_PENALTY,
            occurrence_count=cnt,
        )

    def match_transaction(self, txn: TransactionInput) -> tuple[MerchantMapping | None, int, int]:
        """Match a full transaction across all three rule tiers.

        Returns:
            ``(mapping, tier, support_count)`` where ``tier`` is 1 (exact/sign),
            2 (brand/IBAN/Creditor-ID), 3 (whole-word partial), or 0 (no match).
        """
        mc = self._cleaner.clean(txn.name)
        sign = 1 if txn.amount > 0 else -1

        if mc and (mc, sign) in self.exact_sign:
            cid, conf, cnt = self.exact_sign[(mc, sign)]
            if mc not in self.exact or self.exact[mc][0] != cid:
                return (
                    MerchantMapping(merchant_pattern=mc, category_id=cid, confidence=conf, occurrence_count=cnt),
                    1,
                    cnt,
                )

        if mc and mc in self.exact:
            cid, conf, cnt = self.exact[mc]
            return (
                MerchantMapping(merchant_pattern=mc, category_id=cid, confidence=conf, occurrence_count=cnt),
                1,
                cnt,
            )

        bk = brand_key(txn.name, self._cleaner)
        if bk and len(bk) >= BRAND_MATCH_MIN_LENGTH and bk in self.brand:
            cid, conf, cnt = self.brand[bk]
            return (
                MerchantMapping(
                    merchant_pattern=bk,
                    category_id=cid,
                    confidence=conf * BRAND_MATCH_PENALTY,
                    occurrence_count=cnt,
                ),
                2,
                cnt,
            )

        combined_raw = f"{txn.name} {txn.purpose}"
        iban = self._sepa_parser.extract_iban(combined_raw)
        if iban and iban in self.iban:
            cid, conf, cnt = self.iban[iban]
            return (
                MerchantMapping(
                    merchant_pattern=iban,
                    category_id=cid,
                    confidence=conf * IBAN_MATCH_PENALTY,
                    occurrence_count=cnt,
                ),
                2,
                cnt,
            )

        cred = self._sepa_parser.extract_creditor_id(combined_raw)
        if cred and cred in self.creditor:
            cid, conf, cnt = self.creditor[cred]
            return (
                MerchantMapping(
                    merchant_pattern=cred,
                    category_id=cid,
                    confidence=conf * CREDITOR_MATCH_PENALTY,
                    occurrence_count=cnt,
                ),
                2,
                cnt,
            )

        partial = self._partial_match(mc)
        if partial is not None:
            return partial, 3, partial.occurrence_count

        return None, 0, 0


class MerchantMapper:
    """The Merchant Rules stored in the database, rebuilt from reviews."""

    def __init__(self, session: Session):
        self.session = session
        self.merchant_cleaner = MerchantCleaner()
        self.rule_set = MerchantRuleSet({})
        self._load_mappings()

    def _load_mappings(self) -> None:
        """Load the stored Merchant Rules into memory."""
        self.rule_set = MerchantRuleSet(
            {
                str(mapping.merchant_pattern): (cast(int, mapping.category_id), cast(float, mapping.confidence))
                for mapping in self.session.query(MerchantMappingORM).all()
            }
        )

    def get_category(self, merchant_name: str) -> MerchantMapping | None:
        """Get the Merchant Rule matching this merchant, if any."""
        return self.rule_set.get_category(merchant_name)

    def reload(self) -> None:
        """Re-read the rule cache from the database.

        The categorizer is a long-lived singleton, so rules written by a
        review or a propagation are invisible to it until it reloads.
        """
        self._load_mappings()

    def refresh_pattern(self, pattern: str, min_occurrences: int = RULE_MIN_REVIEWS) -> bool:
        """Recompute the Merchant Rule for one pattern and refresh the cache.

        Args:
            pattern: Cleaned merchant name to recompute.
            min_occurrences: Minimum number of reviews required to form a rule.

        Returns:
            True if a rule exists for the pattern afterwards, False otherwise.
        """
        exists = refresh_rule_for_pattern(self.session, pattern, min_occurrences)
        self._load_mappings()
        return exists

    def update_from_transactions(self, min_occurrences: int = RULE_MIN_REVIEWS) -> None:
        """Rebuild all Merchant Rules from reviewed transactions.

        Groups reviews by cleaned merchant pattern. A pattern becomes a rule
        when it has at least ``min_occurrences`` reviews and one category
        holds at least ``RULE_MIN_SHARE`` of them. Rules that no longer meet
        the bar are deleted, so a fixed cleaner or changed reviews never
        leave stale rules behind.
        """
        desired = derive_rules(self.reviewed_transactions(), min_occurrences)

        existing = {str(m.merchant_pattern): m for m in self.session.query(MerchantMappingORM).all()}
        for pattern, mapping in existing.items():
            if pattern not in desired:
                self.session.delete(mapping)
        for pattern, rule in desired.items():
            mapping = existing.get(pattern)
            if mapping is None:
                mapping = MerchantMappingORM(merchant_pattern=pattern)
                self.session.add(mapping)
            mapping.category_id = rule.category_id
            mapping.confidence = rule.confidence
            mapping.occurrence_count = rule.review_count
            mapping.last_seen = rule.last_seen

        self.session.commit()
        self._load_mappings()

    def reviewed_transactions(self) -> list[tuple[str, int, date]]:
        """Every training-label transaction as ``(merchant_name, category_id, date)``.

        Ready for :func:`derive_rules`.
        """
        rows = (
            self.session.query(TransactionORM.name, TransactionORM.category_id, TransactionORM.date)
            .filter(training_label_criterion())
            .all()
        )
        return [(str(name), int(cast(int, category_id)), cast(date, seen)) for name, category_id, seen in rows]

    def get_mapping_suggestions(self, merchant_name: str) -> list[dict]:
        """Get category suggestions for a merchant based on similar merchants."""
        clean_merchant = self.merchant_cleaner.clean(merchant_name)
        suggestions = []

        # Find similar merchants in existing mappings
        for pattern, (category_id, confidence) in self.rule_set.rules.items():
            similarity = self._calculate_similarity(clean_merchant, pattern)
            if similarity > 0.7:
                # Get category name
                category = self.session.query(CategoryORM).filter(CategoryORM.id == category_id).first()

                if category:
                    suggestions.append(
                        {
                            "category_id": category_id,
                            "category_name": category.name,
                            "similarity": similarity,
                            "confidence": confidence * similarity,
                        }
                    )

        # Sort by confidence
        suggestions.sort(key=lambda x: x["confidence"], reverse=True)
        return suggestions[:3]  # Return top 3 suggestions

    def _calculate_similarity(self, merchant1: str, merchant2: str) -> float:
        """Calculate similarity between two merchant names."""
        if not merchant1 or not merchant2:
            return 0.0

        words1 = set(merchant1.split())
        words2 = set(merchant2.split())

        if not words1 or not words2:
            return 0.0

        # Jaccard similarity
        intersection = len(words1 & words2)
        union = len(words1 | words2)

        return intersection / union if union > 0 else 0.0

    def get_all_mappings(self) -> list[MerchantMapping]:
        """Get all merchant mappings."""
        mappings = self.session.query(MerchantMappingORM).all()
        return [
            MerchantMapping(
                id=cast(int | None, mapping.id),
                merchant_pattern=cast(str, mapping.merchant_pattern),
                category_id=cast(int, mapping.category_id),
                confidence=cast(float, mapping.confidence),
                occurrence_count=cast(int, mapping.occurrence_count),
                last_seen=cast(date | None, mapping.last_seen),
                created_at=cast(datetime | None, mapping.created_at),
            )
            for mapping in mappings
        ]

    def delete_mapping(self, mapping_id: int) -> bool:
        """Delete a merchant mapping."""
        mapping = self.session.query(MerchantMappingORM).filter(MerchantMappingORM.id == mapping_id).first()

        if mapping:
            self.rule_set.rules.pop(str(mapping.merchant_pattern), None)

            # Delete from database
            self.session.delete(mapping)
            self.session.commit()
            return True

        return False
