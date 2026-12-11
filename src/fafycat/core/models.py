"""Core data models for FafyCat."""

import hashlib
from datetime import date, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class CategoryType(StrEnum):
    """Category types for transactions."""

    SPENDING = "spending"
    INCOME = "income"
    SAVING = "saving"


class ReviewPriority(StrEnum):
    """Review Priority a transaction gets after prediction.

    The Prediction Pipeline writes ``STANDARD`` (needs review),
    ``AUTO_ACCEPTED``, and ``SPOT_CHECK`` (would have auto-accepted, held back
    at random so a human checks it). ``HIGH`` and ``QUALITY_CHECK`` are legacy
    values from the retired Strategic Selection step; older rows may still
    carry them.
    """

    STANDARD = "standard"
    SPOT_CHECK = "spot_check"
    HIGH = "high"
    QUALITY_CHECK = "quality_check"
    AUTO_ACCEPTED = "auto_accepted"


class Category(BaseModel):
    """Category model with budget tracking."""

    id: int | None = None
    type: CategoryType
    name: str = Field(..., min_length=1, max_length=50)
    budget: float = Field(ge=0.0)  # Default budget, fallback for years without specific budget
    is_active: bool = True
    created_at: datetime | None = None
    updated_at: datetime | None = None

    @field_validator("name")
    @classmethod
    def validate_name(cls, v: str) -> str:
        """Normalize category name."""
        return v.strip().lower()


class BudgetPlan(BaseModel):
    """Year-specific budget plan for a category."""

    id: int | None = None
    category_id: int
    year: int = Field(ge=2020, le=2030)  # Reasonable year range
    monthly_budget: float = Field(ge=0.0)
    created_at: datetime | None = None
    updated_at: datetime | None = None


class TransactionInput(BaseModel):
    """Raw transaction from CSV import."""

    date: date
    value_date: date | None = None
    category: str | None = None
    name: str
    purpose: str
    account: str | None = None
    bank: str | None = None
    amount: float
    currency: str = "EUR"
    occurrence: int = Field(0, ge=0)
    """How many rows with the same content came before this one in the same file."""

    def content_key(self) -> str:
        """The fields that make two rows the same transaction: date, amount, name, purpose."""
        return f"{self.date}|{self.amount}|{self.name}|{self.purpose}"

    def generate_id(self) -> str:
        """Generate a deterministic ID for deduplication.

        The first row with given content (``occurrence`` 0) hashes the content
        alone, as ids always have. The n-th identical row in the same file hashes
        the content with an ``occurrence:n`` prefix, so identical same-day
        purchases each get a row and a re-import of the file still matches them.
        The prefix cannot collide with a plain key, which starts with the date.
        """
        key = self.content_key()
        if self.occurrence:
            key = f"occurrence:{self.occurrence}|{key}"
        return hashlib.sha256(key.encode()).hexdigest()[:16]


class Transaction(BaseModel):
    """Database transaction model."""

    id: str
    date: date
    value_date: date | None = None
    name: str
    purpose: str
    amount: float
    currency: str = "EUR"
    category_id: int | None = None
    predicted_category_id: int | None = None
    confidence_score: float | None = Field(None, ge=0.0, le=1.0)
    is_reviewed: bool = False
    imported_at: datetime
    import_batch: str


class PredictionDetail(BaseModel):
    """Everything each component of the Categorizer said about one transaction.

    Captured so the Audit Trail can show what the Merchant Rule, LightGBM, and
    Naive Bayes each proposed and how their votes were weighted into the
    outcome. Probability maps are keyed by category id.
    """

    source: str
    """Which component decided: ``merchant_rule``, ``ensemble``, or ``lgbm``."""
    rule_pattern: str | None = None
    rule_category_id: int | None = None
    rule_confidence: float | None = None
    lgbm_probs: dict[int, float] = Field(default_factory=dict)
    linear_probs: dict[int, float] = Field(default_factory=dict)
    nb_probs: dict[int, float] = Field(default_factory=dict)
    knn_probs: dict[int, float] = Field(default_factory=dict)
    rule_probs: dict[int, float] = Field(default_factory=dict)
    """What the Merchant Rule voted, empty when no rule matched."""
    ensemble_probs: dict[int, float] = Field(default_factory=dict)
    meta_features: dict[str, float] = Field(default_factory=dict)
    """What the stacked ensemble read beside the votes; empty for older models."""
    lgbm_weight: float | None = None
    nb_weight: float | None = None
    rule_weight: float | None = None
    """Voter weights of the weighted blend that preceded the stack; None since."""


class TransactionPrediction(BaseModel):
    """ML prediction result for a transaction."""

    transaction_id: str
    predicted_category_id: int
    confidence_score: float = Field(ge=0.0, le=1.0)
    feature_contributions: dict[str, float]
    detail: PredictionDetail | None = None


class MerchantMapping(BaseModel):
    """High-confidence merchant to category mapping."""

    id: int | None = None
    merchant_pattern: str
    category_id: int
    confidence: float = Field(1.0, ge=0.0, le=1.0)
    occurrence_count: int = 1
    last_seen: date | None = None
    created_at: datetime | None = None


class ModelMetadata(BaseModel):
    """ML model metadata and performance metrics."""

    id: int | None = None
    model_version: str
    training_date: datetime
    accuracy: float | None = None
    feature_importance: dict[str, float] | None = None
    parameters: dict[str, Any] | None = None
    is_active: bool = False


class ModelMetrics(BaseModel):
    """Model performance metrics."""

    accuracy: float
    precision_per_category: dict[str, float]
    recall_per_category: dict[str, float]
    confusion_matrix: list[list[int]]
    feature_importance: dict[str, float]
