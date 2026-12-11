# FafyCat

Personal finance categorization: bank transactions are imported from CSV, categorized by an ML model, and confirmed by a human reviewer. The model learns from confirmed reviews.

## Language

**Transaction**:
A single bank transaction imported from a CSV export.
_Avoid_: entry, record, row

**Category**:
A user-defined label a transaction belongs to, optionally carrying a budget.
_Avoid_: class, label, tag

**Prediction**:
A category suggested for a transaction by the Categorizer, with a confidence score.
_Avoid_: guess, classification

**Categorizer**:
The trained model that produces Predictions.
_Avoid_: classifier, model (alone)

**Prediction Pipeline**:
The process that takes transactions through prediction and review-priority assignment, and persists the outcome.
_Avoid_: categorization strategy, hybrid categorization

**Review**:
A human confirming or correcting a transaction's predicted category. A review produces a Human Label.
_Avoid_: approval, validation

**Human Label**:
A transaction category a human decided: a review, a propagation of a review, or a labelled import. The latest Review Event's actor tells; a transaction from before the Audit Trail counts unless it is an auto-accept the reviewer never changed. Only Human Labels grade the model: the training metrics and the calibration table. Auto-accepts and bulk approves copy the model's own Prediction and are not Human Labels.
_Avoid_: reviewed transaction (it includes auto-accepts), ground truth

**Trusted Auto-accept**:
An auto-accept that nobody corrected for two weeks, or a legacy auto-accept from before the Audit Trail. Trusted Auto-accepts train the Categorizer and form Merchant Rules beside the Human Labels, at a lower weight, but never grade the model.
_Avoid_: pseudo-label, silver label

**Spot Check**:
A would-be auto-accept that is held back at random on import and waits for a review. It measures how often auto-accepts are wrong.
_Avoid_: audit sample, quality check

**Review Priority**:
The bucket the Prediction Pipeline assigns a transaction: `auto_accepted` (at or above the Auto-approve Threshold), `standard` (needs review), or `spot_check` (a Spot Check). `high` and `quality_check` are legacy values from the retired Strategic Selection step and may still appear on older rows.
_Avoid_: review status, priority level

**Auto-accept**:
Applying a high-confidence Prediction as the transaction's category without human review.
_Avoid_: auto-approve (as a verb; the threshold keeps its historical name)

**Auto-approve Threshold**:
The confidence score at or above which a Prediction is eligible for auto-accept.
_Avoid_: confidence threshold

**Merchant Rule**:
A mapping from a Merchant Pattern to a category, derived from Human Labels and Trusted Auto-accepts on every training run and refreshed for one pattern after each review. A rule matches a merchant exactly, or partially when every word of its pattern appears as a whole word in the merchant's pattern; a partial match speaks with less confidence, and the most specific matching rule wins. In the ensemble, multi-tier rules (exact/sign-split, brand key, validated IBAN, SEPA Creditor-ID, and whole-word partial matching) vote beside LightGBM, Sparse Linear, Naive Bayes, and Similarity kNN; the class-symmetric stack reads their votes and context features, and every Prediction Event records the vote.
_Avoid_: merchant mapping (the table name), pattern

**Audit Trail**:
The append-only record of how a transaction got its category: its Prediction Events and Review Events, viewable per transaction.
_Avoid_: history, log

**Prediction Event**:
One Prediction Pipeline run's full output for one transaction: what the Merchant Rule, LightGBM, Sparse Linear, Naive Bayes, and Similarity kNN each proposed, the meta features the stack read, the model identity, and the decision against the Auto-approve Threshold.
_Avoid_: prediction record, explanation

**Review Event**:
One category assignment on a transaction, with its actor: the reviewer, an auto-accept, a bulk approve, a labelled import, or a propagation from a sibling transaction.
_Avoid_: correction, change log

**Merchant Pattern**:
The cleaned merchant name stored on a transaction. It groups the sibling transactions a correction propagates to and keys the transaction's Merchant Rule.
_Avoid_: merchant, cleaned name

**Propagation**:
Applying a category the reviewer just saved to the unreviewed transactions sharing its Merchant Pattern that the model predicted the same way (like the source, or as the saved category, or not at all). Siblings the model predicted differently stay in the queue. Each affected transaction gets its own Review Event.
_Avoid_: bulk apply, mass update

**Categorization Summary**:
The auto-accepted and needs-review counts reported after one Prediction Pipeline run.
_Avoid_: prediction stats, results

**Net Saved**:
Money moved to savings minus money moved back, for saving categories: `-sum(amount)`, because a transfer to savings is an outflow (negative) from the checking account. Positive is saving; negative is de-saving.
_Avoid_: savings (for the signed sum), savings balance
