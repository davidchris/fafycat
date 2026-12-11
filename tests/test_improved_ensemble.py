"""Tests for the v3 stacked ensemble: voters, multi-tier rules, rare-aware CV, symmetric stack, and live refresh."""

from __future__ import annotations

import pickle
from datetime import date, timedelta

import numpy as np
import pytest

from fafycat.core.audit_trail import get_trail
from fafycat.core.config import MLConfig
from fafycat.core.database import CategoryORM, PredictionEventORM, TransactionORM
from fafycat.core.models import TransactionInput
from fafycat.ml.calibration import make_rare_aware_folds
from fafycat.ml.ensemble_categorizer import MODEL_VERSION, EnsembleCategorizer, IncompatibleModelError
from fafycat.ml.linear_classifier import SparseLinearClassifier
from fafycat.ml.merchant_mapper import MultiTierRuleSet, lookup_purity, merchant_purity_map
from fafycat.ml.prediction_pipeline import predict_unpredicted
from fafycat.ml.similarity_voter import SimilarityKNNVoter
from fafycat.ml.stack import SymmetricStack, Voters


def _txn(name: str, purpose: str = "", amount: float = -25.0, day: int = 1) -> TransactionInput:
    d = date(2026, 1, 1) + timedelta(days=day)
    return TransactionInput(date=d, value_date=d, name=name, purpose=purpose, amount=amount, currency="EUR")


class TestSparseLinearClassifier:
    def test_separates_merchants_signs_and_sepa_ids_with_empty_purpose_fallback(self):
        txns = [
            *[_txn(f"REWE Markt {i}", "", -35.0 - i, i) for i in range(10)],
            *[_txn(f"Pizzeria Roma {i}", "", -22.0 - i, i) for i in range(10)],
            *[_txn("ACME Employer", "", 3200.0, i) for i in range(10)],
        ]
        y = np.array([1] * 10 + [2] * 10 + [3] * 10)

        clf = SparseLinearClassifier(c=3.0).fit(txns, y)
        probs = clf.predict_proba(
            [
                _txn("REWE Markt 99", "", -40.0),
                _txn("Pizzeria Roma 5", "", -25.0),
                _txn("ACME Employer", "", 3200.0),
            ]
        )

        assert probs.shape == (3, 3)
        assert [int(clf.classes_[int(p.argmax())]) for p in probs] == [1, 2, 3]
        assert clf.predict_proba([]).shape == (0, 3)


class TestSimilarityKNNVoter:
    def test_returns_high_similarity_for_known_merchants_and_low_for_unseen(self):
        txns = [
            *[_txn("REWE Markt 12", "Einkauf", -42.0, i) for i in range(6)],
            *[_txn("Stadtwerke Energie", "Abschlag Strom", -95.0, i) for i in range(6)],
            *[_txn("ACME GmbH", "Gehalt", 3100.0, i) for i in range(6)],
        ]
        y = np.array([1] * 6 + [2] * 6 + [3] * 6)

        voter = SimilarityKNNVoter(k=5, tau=0.07).fit(txns, y)
        probs, max_sim = voter.predict_proba_and_sim(
            [
                _txn("REWE Markt 88", "Einkauf", -39.0),
                _txn("Completely Unknown Boutique", "Something Else", -15.0),
            ]
        )

        assert probs.shape == (2, 3)
        assert int(voter.classes_[int(probs[0].argmax())]) == 1
        assert max_sim[0] > 0.7
        assert max_sim[1] < max_sim[0]
        assert np.allclose(probs.sum(axis=1), 1.0)


class TestMultiTierRuleSet:
    def test_sign_split_brand_iban_creditor_and_partial_tiers(self):
        iban = "DE89370400440532013000"
        cred = "DE98ZZZ09999999999"
        txns = [
            _txn("Online Mega Store", "Order", -55.0, 1),
            _txn("Online Mega Store", "Order", -60.0, 2),
            _txn("Online Mega Store", "Refund", 55.0, 3),
            _txn("Online Mega Store", "Refund", 60.0, 4),
            _txn("REWE Markt GmbH 12", "Kartenzahlung", -30.0, 5),
            _txn("REWE Markt GmbH 12", "Kartenzahlung", -32.0, 6),
            _txn("Landlord Old Name", f"IBAN: {iban} Miete", -1100.0, 7),
            _txn("Utility Corp A", f"CRED+{cred} Strom", -85.0, 8),
            _txn("Amazon", "Order", -25.0, 9),
        ]
        y = np.array([10, 10, 20, 20, 30, 30, 40, 50, 60])
        rset = MultiTierRuleSet.fit(txns, y)

        # Tier 1: sign-split disambiguates negative spending vs positive refunds for the same merchant.
        m_neg, t_neg, _ = rset.match_transaction(_txn("Online Mega Store", "", -40.0))
        m_pos, t_pos, _ = rset.match_transaction(_txn("Online Mega Store", "", 40.0))
        assert m_neg is not None and (m_neg.category_id, t_neg) == (10, 1)
        assert m_pos is not None and (m_pos.category_id, t_pos) == (20, 1)

        # Tier 2: brand_key, valid IBAN, and Creditor-ID match unseen merchant variants.
        m_brand, t_brand, _ = rset.match_transaction(_txn("VISA REWE Markt 99", "", -28.0))
        assert m_brand is not None and (m_brand.category_id, t_brand) == (30, 2)

        m_iban, t_iban, _ = rset.match_transaction(_txn("Landlord New Name", f"Miete IBAN: {iban}", -1100.0))
        assert m_iban is not None and (m_iban.category_id, t_iban) == (40, 2)

        m_cred, t_cred, _ = rset.match_transaction(_txn("Utility Holding New", f"Creditor ID: {cred}", -90.0))
        assert m_cred is not None and (m_cred.category_id, t_cred) == (50, 2)

        # Tier 3: whole-word partial match (never substring).
        m_part, t_part, _ = rset.match_transaction(_txn("Amazon Marketplace", "", -19.0))
        assert m_part is not None and (m_part.category_id, t_part) == (60, 3)
        assert rset.match_transaction(_txn("Amazing Thai Bistro", "", -19.0))[0] is None

    def test_merchant_purity_map_distinguishes_pure_mixed_and_unseen(self):
        txns = [
            _txn("REWE", "", -20.0),
            _txn("REWE", "", -25.0),
            _txn("Kiosk", "", -5.0),
            _txn("Kiosk", "", -6.0),
            _txn("Kiosk", "", -7.0),
        ]
        y = np.array([1, 1, 1, 1, 2])
        pmap = merchant_purity_map(txns, y)
        purities = lookup_purity(pmap, [_txn("REWE"), _txn("Kiosk"), _txn("Unseen Shop")])
        assert purities == pytest.approx([1.0, 2 / 3, 0.0])


class TestRareAwareFolds:
    def test_keeps_rare_and_singleton_classes_without_failing(self):
        y = np.array([0] * 15 + [1] * 15 + [2] * 3 + [3] * 2 + [4] * 1)
        folds = make_rare_aware_folds(y, n_splits=5, seed=0)

        assert len(folds) == 5
        val_covered = np.concatenate([vi for _, vi in folds])
        assert sorted(val_covered.tolist()) == list(range(len(y)))
        # Every class with >= 2 samples appears in training of every fold.
        for ti, _ in folds:
            train_classes = set(y[ti].tolist())
            assert {0, 1, 2, 3} <= train_classes
        # Singleton class 4 appears in 4 of 5 training folds.
        assert sum(4 in set(y[ti].tolist()) for ti, _ in folds) == 4


class TestSymmetricStack:
    def test_output_is_invariant_to_category_column_permutation(self):
        rng = np.random.default_rng(7)
        n, k = 180, 4
        y = rng.integers(0, k, size=n)

        def _make_voter(strength: float) -> np.ndarray:
            p = rng.dirichlet(np.ones(k) * 0.6, size=n)
            p[np.arange(n), y] += strength
            return p / p.sum(axis=1, keepdims=True)

        v = Voters(
            lgbm=_make_voter(1.4),
            linear=_make_voter(1.8),
            nb=_make_voter(0.9),
            knn=_make_voter(1.1),
            rule_vote=np.zeros((n, k)),
            rule_hit=np.zeros(n, dtype=bool),
            rule_conf=np.zeros(n),
            seen=rng.integers(0, 8, size=n).astype(float),
            purity=rng.uniform(0.5, 1.0, size=n),
            max_sim=rng.uniform(0.2, 0.99, size=n),
            amount=rng.normal(size=n) * 40,
        )

        perm = np.array([2, 0, 3, 1])
        inv_perm = np.argsort(perm)
        v_perm = Voters(
            lgbm=v.lgbm[:, perm],
            linear=v.linear[:, perm],
            nb=v.nb[:, perm],
            knn=v.knn[:, perm],
            rule_vote=v.rule_vote[:, perm],
            rule_hit=v.rule_hit,
            rule_conf=v.rule_conf,
            seen=v.seen,
            purity=v.purity,
            max_sim=v.max_sim,
            amount=v.amount,
        )
        y_perm = inv_perm[y]

        s1 = SymmetricStack(l2=1.0, calibrate_oof=False).fit(v, y, k)
        s2 = SymmetricStack(l2=1.0, calibrate_oof=False).fit(v_perm, y_perm, k)

        p1 = s1.predict_proba(v)
        p2 = s2.predict_proba(v_perm)
        assert np.allclose(p1[:, perm], p2, atol=1e-5)

    def test_zero_shot_rare_class_predicts_when_mask_unseen_is_false(self):
        rng = np.random.default_rng(11)
        n, k = 120, 4
        # Train only on classes 0, 1, 2 (class 3 absent from OOF calibration).
        y = rng.integers(0, 3, size=n)
        lgbm = rng.dirichlet(np.ones(k) * 0.5, size=n)
        lgbm[np.arange(n), y] += 2.0
        lgbm /= lgbm.sum(axis=1, keepdims=True)
        nb = lgbm.copy()
        v = Voters(
            lgbm=lgbm,
            nb=nb,
            rule_vote=np.zeros((n, k)),
            rule_hit=np.zeros(n, dtype=bool),
            rule_conf=np.zeros(n),
            seen=np.ones(n),
            amount=np.full(n, -20.0),
        )
        stack = SymmetricStack(l2=1.0, calibrate_oof=False).fit(v, y, k, mask_unseen_classes=False)

        # At inference time, both voters strongly favor the rare class 3.
        v_test = Voters(
            lgbm=np.array([[0.02, 0.02, 0.02, 0.94]]),
            nb=np.array([[0.05, 0.05, 0.05, 0.85]]),
            rule_vote=np.array([[0.03, 0.03, 0.03, 0.91]]),
            rule_hit=np.array([True]),
            rule_conf=np.array([0.91]),
            seen=np.array([1.0]),
            amount=np.array([-50.0]),
        )
        probs = stack.predict_proba(v_test)
        assert int(probs[0].argmax()) == 3
        assert probs[0, 3] > 0.85


class TestEnsembleV3EndToEnd:
    def _seed_db(self, db_session) -> dict[str, int]:
        cats = {
            name: CategoryORM(name=name, type="income" if name == "salary" else "spending")
            for name in ("groceries", "dining", "salary", "rare_two", "rare_one")
        }
        db_session.add_all(cats.values())
        db_session.flush()
        cat_ids = {name: int(cat.id) for name, cat in cats.items()}

        rows = [
            *[
                (f"g-{i:02d}", f"EDEKA Markt {i % 3}", "Kartenzahlung Einkauf", -42.0 - i, cat_ids["groceries"])
                for i in range(22)
            ],
            *[
                (f"d-{i:02d}", f"Trattoria Roma {i % 3}", "Restaurant Abendessen", -26.0 - i, cat_ids["dining"])
                for i in range(22)
            ],
            *[(f"s-{i:02d}", "ACME Employer GmbH", "Gehalt Lohn", 3200.0 + i, cat_ids["salary"]) for i in range(18)],
            # Rare categories with < 5 samples (previously dropped completely!)
            ("r2-0", "Special Dental Clinic", "Zahnarzt Rechnung", -180.0, cat_ids["rare_two"]),
            ("r2-1", "Special Dental Clinic", "Zahnarzt Kontrolle", -95.0, cat_ids["rare_two"]),
            ("r1-0", "Annual City Museum Pass", "Museum Jahreskarte", -60.0, cat_ids["rare_one"]),
        ]
        for idx, (tid, name, purpose, amount, cid) in enumerate(rows):
            d = date(2025, 1, 1) + timedelta(days=idx * 3)
            db_session.add(
                TransactionORM(
                    id=tid,
                    date=d,
                    value_date=d,
                    name=name,
                    purpose=purpose,
                    amount=amount,
                    currency="EUR",
                    import_batch="seed",
                    category_id=cid,
                    is_reviewed=True,
                )
            )
        db_session.commit()
        return cat_ids

    def test_preserves_rare_categories_live_refreshes_and_roundtrips_audit_trail(
        self, db_session, test_client, tmp_path
    ):
        cat_ids = self._seed_db(db_session)
        ensemble = EnsembleCategorizer(db_session, MLConfig())
        summary = ensemble.train()

        # All 5 categories survive training (including 2-sample and 1-sample categories).
        assert ensemble.classes_ is not None
        assert set(int(c) for c in ensemble.classes_) == set(cat_ids.values())
        assert summary["n_classes"] == 5
        assert summary["temperature_linear"] > 0.0 and summary["temperature_knn"] > 0.0

        # Predict both regular and rare categories accurately.
        preds = ensemble.predict_with_confidence(
            [
                _txn("VISA EDEKA Markt 9", "Kartenzahlung Einkauf", -48.0),
                _txn("Special Dental Clinic", "Zahnarzt", -120.0),
                _txn("Annual City Museum Pass", "Museum", -60.0),
            ]
        )
        assert [p.predicted_category_id for p in preds] == [
            cat_ids["groceries"],
            cat_ids["rare_two"],
            cat_ids["rare_one"],
        ]
        assert preds[0].detail is not None
        assert preds[0].detail.linear_probs and preds[0].detail.knn_probs

        # Live incremental refresh: review a brand-new merchant without retraining.
        for i in range(2):
            db_session.add(
                TransactionORM(
                    id=f"live-{i}",
                    date=date(2026, 2, 1 + i),
                    value_date=date(2026, 2, 1 + i),
                    name="Fresh Ramen Bar",
                    purpose="Abendessen",
                    amount=-18.0,
                    currency="EUR",
                    import_batch="live",
                    category_id=cat_ids["dining"],
                    is_reviewed=True,
                )
            )
        db_session.commit()

        live_pred = ensemble.predict_with_confidence([_txn("VISA Fresh Ramen Bar", "Abendessen", -19.5)])[0]
        assert live_pred.predicted_category_id == cat_ids["dining"]
        assert live_pred.detail is not None and live_pred.detail.rule_category_id == cat_ids["dining"]

        # Save/load round-trip and version incompatibility check.
        model_path = tmp_path / "ensemble_categorizer.pkl"
        ensemble.save_model(model_path)
        reloaded = EnsembleCategorizer(db_session, MLConfig())
        reloaded.load_model(model_path)
        assert reloaded.model_version == MODEL_VERSION
        reloaded_pred = reloaded.predict_with_confidence([_txn("Special Dental Clinic", "Zahnarzt", -120.0)])[0]
        assert reloaded_pred.predicted_category_id == cat_ids["rare_two"]

        old_path = tmp_path / "old_model.pkl"
        old_path.write_bytes(pickle.dumps({"model_version": "2.1-stack"}))
        with pytest.raises(IncompatibleModelError, match="2.1-stack"):
            EnsembleCategorizer(db_session, MLConfig()).load_model(old_path)

        # Audit Trail persists and renders all four model voters + rule + ensemble.
        pending = TransactionORM(
            id="pend000000000001",
            date=date(2026, 3, 5),
            value_date=date(2026, 3, 5),
            name="EDEKA Markt 2",
            purpose="Kartenzahlung Einkauf",
            amount=-39.5,
            currency="EUR",
            import_batch="live",
        )
        db_session.add(pending)
        db_session.commit()

        predict_unpredicted(db_session, reloaded, threshold=0.9)
        event = db_session.query(PredictionEventORM).filter_by(transaction_id="pend000000000001").one()
        assert event.linear_probs and event.knn_probs

        trail = get_trail(db_session, "pend000000000001")
        assert trail is not None
        pred_ev = [ev for ev in trail.events if ev.kind == "prediction"][0]
        assert pred_ev.linear_top and pred_ev.knn_top

        resp = test_client.get("/transactions/pend000000000001/trail")
        assert resp.status_code == 200
        for label in ("LightGBM", "Linear", "Naive Bayes", "Similarity kNN", "Merchant rule", "Ensemble"):
            assert label in resp.text, label

    def test_two_categories_with_singleton_second_category_trains_cleanly(self, db_session):
        """A fold holding out the only sample of a 2nd category contains 1 class and must not crash."""
        cat_a = CategoryORM(name="groceries", type="spending")
        cat_b = CategoryORM(name="rare_singleton", type="spending")
        db_session.add_all([cat_a, cat_b])
        db_session.flush()

        for i in range(52):
            d = date(2025, 1, 1) + timedelta(days=i * 2)
            db_session.add(
                TransactionORM(
                    id=f"maj-{i:03d}",
                    date=d,
                    value_date=d,
                    name=f"EDEKA Markt {i % 3}",
                    purpose="Kartenzahlung Einkauf",
                    amount=-35.0 - (i % 7),
                    currency="EUR",
                    import_batch="seed",
                    category_id=cat_a.id,
                    is_reviewed=True,
                )
            )
        db_session.add(
            TransactionORM(
                id="sing-001",
                date=date(2025, 6, 1),
                value_date=date(2025, 6, 1),
                name="Special Annual Permit",
                purpose="Jahresgebuehr Ausweis",
                amount=-120.0,
                currency="EUR",
                import_batch="seed",
                category_id=cat_b.id,
                is_reviewed=True,
            )
        )
        db_session.commit()

        ensemble = EnsembleCategorizer(db_session, MLConfig())
        summary = ensemble.train()

        assert summary["n_classes"] == 2
        preds = ensemble.predict_with_confidence(
            [
                _txn("EDEKA Markt 1", "Kartenzahlung Einkauf", -40.0),
                _txn("Special Annual Permit", "Jahresgebuehr Ausweis", -120.0),
            ]
        )
        assert [p.predicted_category_id for p in preds] == [int(cat_a.id), int(cat_b.id)]

    def test_oof_rule_builder_applies_training_weights(self):
        """1 human label (w=1.0) vs 4 trusted auto-accepts (w=0.5) gives 2/3 weighted share (< 80%), no rule."""
        txns = [_txn("Corner Shop", "Order", -15.0, day=i) for i in range(5)]
        labels = np.array([1, 2, 2, 2, 2])
        weights = np.array([1.0, 0.5, 0.5, 0.5, 0.5])

        unweighted = EnsembleCategorizer._training_split_rules(txns, labels)
        weighted = EnsembleCategorizer._training_split_rules(txns, labels, weights)

        assert unweighted.match_transaction(_txn("Corner Shop"))[0] is not None
        assert weighted.match_transaction(_txn("Corner Shop"))[0] is None

    def test_single_model_load_rejects_legacy_schema_and_roundtrips_current(self, db_session, tmp_path):
        """Legacy v1 single-model categorizer.pkl raises IncompatibleModelError instead of failing at predict."""
        from fafycat.ml.categorizer import TransactionCategorizer

        legacy_path = tmp_path / "categorizer_v1.pkl"
        legacy_path.write_bytes(
            pickle.dumps(
                {
                    "model_version": "1.0",
                    "classifier": None,
                    "label_encoder": None,
                    "feature_names": ["amount", "svd_0"],
                    "classes_": np.array([1, 2]),
                }
            )
        )
        with pytest.raises(IncompatibleModelError, match="Retrain"):
            TransactionCategorizer(db_session, MLConfig()).load_model(legacy_path)

        # Round-trip a trained v2.0 single-model categorizer cleanly.
        self._seed_db(db_session)
        cat = TransactionCategorizer(db_session, MLConfig())
        cat.train()
        v2_path = tmp_path / "categorizer_v2.pkl"
        cat.save_model(v2_path)

        reloaded = TransactionCategorizer(db_session, MLConfig())
        reloaded.load_model(v2_path)
        preds = reloaded.predict_with_confidence([_txn("EDEKA Markt 1", "Kartenzahlung Einkauf", -42.0)])
        assert len(preds) == 1 and 0.0 <= preds[0].confidence_score <= 1.0
