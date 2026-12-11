"""Tests for feature extraction functionality."""

from datetime import date

import pytest

from fafycat.core.models import TransactionInput
from fafycat.ml.feature_extractor import (
    SECTOR_FEATURE_NAMES,
    FeatureExtractor,
    MerchantCleaner,
    TextPreprocessor,
    brand_key,
    extract_sector_flags,
)


class TestMerchantCleaner:
    """Test merchant name cleaning functionality."""

    def test_basic_cleaning(self):
        """Test basic merchant name cleaning."""
        cleaner = MerchantCleaner()

        test_cases = [
            ("EDEKA Schmitt, Berlin", "EDEKA SCHMITT,"),
            ("REWE//Berlin/DE 2024.01.01", "REWE"),
            ("Amazon *Marketplace", "AMAZON MARKETPLACE"),
            # Aggregators: the part after "*" is the real merchant and must survive.
            ("VISA PayPal *Spotify", "VISA PAYPAL SPOTIFY"),
            ("VISA SumUp *Espresso Perfetto", "VISA SUMUP ESPRESSO PERFETTO"),
            ("McDonald's München", "MCDONALD'S"),
            ("Shell Tankstelle//Hamburg", "SHELL TANKSTELLE"),
        ]

        for input_text, expected in test_cases:
            result = cleaner.clean(input_text)
            assert result == expected, f"Expected '{expected}', got '{result}' for input '{input_text}'"

    def test_date_removal(self):
        """Test removal of dates from merchant names."""
        cleaner = MerchantCleaner()

        assert cleaner.clean("EDEKA 2024.01.15 München") == "EDEKA"
        assert cleaner.clean("REWE Markt 2023.12.31") == "REWE MARKT"

    def test_empty_input(self):
        """Test handling of empty input."""
        cleaner = MerchantCleaner()

        assert cleaner.clean("") == ""
        assert cleaner.clean("   ") == ""
        assert cleaner.clean(None) == ""

    def test_sepa_field_markers_removed(self):
        """Test that SEPA field markers are stripped from merchant names."""
        cleaner = MerchantCleaner()

        result = cleaner.clean("EREF+123456789 KREF+ABC123 CRED+DE98ZZZ09999999999 Netflix GmbH")
        assert "EREF" not in result
        assert "KREF" not in result
        assert "CRED" not in result
        assert result == "NETFLIX GMBH"

    def test_sepa_prefixes_removed(self):
        """Test that SEPA transaction type prefixes are stripped."""
        cleaner = MerchantCleaner()

        assert cleaner.clean("SEPA-LASTSCHRIFT Netflix GmbH") == "NETFLIX GMBH"
        assert cleaner.clean("KARTENZAHLUNG EDEKA Markt") == "EDEKA MARKT"


class TestTextPreprocessor:
    """Test text preprocessing functionality."""

    def test_basic_processing(self):
        """Test basic text processing."""
        processor = TextPreprocessor()

        test_cases = [
            ("Kartenzahlung Online-Kauf", "online kauf"),
            ("Lastschrift mit Referenz", "lastschrift referenz"),
            ("AMAZON MARKETPLACE", "amazon marketplace"),
        ]

        for input_text, expected in test_cases:
            result = processor.process(input_text)
            assert result == expected, f"Expected '{expected}', got '{result}'"

    def test_stopword_removal(self):
        """Test removal of German stopwords."""
        processor = TextPreprocessor()

        result = processor.process("Das ist eine Lastschrift und Kartenzahlung")
        # Note: "ist" has 3 characters so it won't be filtered out by length check
        assert "das" not in result
        assert "eine" not in result
        assert "und" not in result
        assert "lastschrift" in result
        assert "kartenzahlung" not in result  # Stripped as SEPA transaction type prefix

    def test_sepa_noise_stripped(self):
        """Test that SEPA markers are stripped, meaningful words survive."""
        processor = TextPreprocessor()

        result = processor.process("EREF+12345 SVWZ+Spotify Premium Monthly")
        assert "eref" not in result
        assert "spotify" in result
        assert "premium" in result
        assert "monthly" in result


class TestFeatureExtractor:
    """Test feature extraction functionality."""

    def test_numerical_features(self):
        """Test extraction of numerical features."""
        extractor = FeatureExtractor()

        transaction = TransactionInput(
            date=date(2024, 1, 15), name="EDEKA Markt 1234", purpose="Lastschrift", amount=-45.67
        )

        features = extractor.extract_features(transaction)

        # Check numerical features
        assert features["amount"] == -45.67
        assert features["amount_abs"] == 45.67
        assert features["is_income"] == 0
        assert features["day_of_month"] == 15
        assert features["day_of_week"] == 0  # Monday
        assert features["month"] == 1
        assert features["is_weekend"] == 0
        assert features["is_month_start"] == 0
        assert features["is_month_end"] == 0

    def test_temporal_features(self):
        """Test extraction of temporal features."""
        extractor = FeatureExtractor()

        # Weekend transaction
        transaction = TransactionInput(
            date=date(2024, 1, 28),  # Sunday
            name="Restaurant",
            purpose="Kartenzahlung",
            amount=-25.50,
        )

        features = extractor.extract_features(transaction)

        assert features["day_of_week"] == 6  # Sunday
        assert features["is_weekend"] == 1
        assert features["is_month_end"] == 1  # 28th is >= 25

    def test_merchant_features(self):
        """Test merchant-specific features."""
        extractor = FeatureExtractor()

        transaction = TransactionInput(
            date=date(2024, 1, 15), name="EDEKA Markt Berlin 1234", purpose="Lastschrift", amount=-35.90
        )

        features = extractor.extract_features(transaction)

        assert features["is_supermarket"] == 1
        assert features["is_lastschrift"] == 1
        assert features["merchant_clean"] == "EDEKA MARKT"
        assert features["merchant_length"] > 0
        assert features["merchant_word_count"] == 2

    def test_transaction_type_features(self):
        """Test transaction type detection."""
        extractor = FeatureExtractor()

        # Online transaction
        transaction = TransactionInput(
            date=date(2024, 1, 15), name="Amazon Marketplace", purpose="Online-Kauf PayPal", amount=-89.99
        )

        features = extractor.extract_features(transaction)

        assert features["is_online"] == 1
        assert features["is_tech"] == 1

    def test_amount_magnitude(self):
        """Test amount magnitude categorization."""
        extractor = FeatureExtractor()

        test_cases = [
            (5.50, 0),  # small
            (25.00, 1),  # medium
            (150.00, 2),  # large
            (750.00, 3),  # very large
            (1500.00, 4),  # huge
        ]

        for amount, expected_magnitude in test_cases:
            transaction = TransactionInput(date=date(2024, 1, 15), name="Test", purpose="Test", amount=-amount)

            features = extractor.extract_features(transaction)
            assert features["amount_magnitude"] == expected_magnitude

    def test_batch_processing(self):
        """Test batch feature extraction."""
        extractor = FeatureExtractor()

        transactions = [
            TransactionInput(date=date(2024, 1, 15), name="EDEKA", purpose="Lastschrift", amount=-45.67),
            TransactionInput(date=date(2024, 1, 16), name="McDonald's", purpose="Kartenzahlung", amount=-12.50),
        ]

        features_list = extractor.extract_batch_features(transactions)

        assert len(features_list) == 2
        assert features_list[0]["is_supermarket"] == 1
        assert features_list[1]["is_restaurant"] == 1

    def test_sepa_features_present(self):
        """Test SEPA features are populated for SEPA transactions."""
        extractor = FeatureExtractor()

        transaction = TransactionInput(
            date=date(2024, 1, 15),
            name="Netflix GmbH",
            purpose="CRED+DE98ZZZ09999999999 MREF+M-NETFLIX-001 IBAN: DE89 3704 0044 0532 0130 00",
            amount=-12.99,
        )

        features = extractor.extract_features(transaction)

        assert features["has_creditor_id"] == 1
        assert features["creditor_id"] == "DE98ZZZ09999999999"
        assert features["has_iban"] == 1
        assert features["iban_bank_prefix"] == "DE893704"
        assert features["has_mandate_ref"] == 1

    def test_sepa_features_absent(self):
        """Test SEPA features are zero/empty for non-SEPA transactions."""
        extractor = FeatureExtractor()

        transaction = TransactionInput(
            date=date(2024, 1, 15),
            name="EDEKA Markt",
            purpose="Kartenzahlung",
            amount=-45.67,
        )

        features = extractor.extract_features(transaction)

        assert features["has_creditor_id"] == 0
        assert features["creditor_id"] == ""
        assert features["has_iban"] == 0
        assert features["iban_bank_prefix"] == ""
        assert features["has_mandate_ref"] == 0

    def test_feature_names_include_sepa(self):
        """Test that feature name lists include SEPA fields."""
        extractor = FeatureExtractor()

        numerical = extractor.get_numerical_feature_names()
        assert "has_iban" in numerical
        assert "has_mandate_ref" in numerical
        assert "has_creditor_id" in numerical

        categorical = extractor.get_categorical_feature_names()
        assert "creditor_id" in categorical
        assert "iban_bank_prefix" in categorical

    def test_text_combined_clean_of_sepa_noise(self):
        """Test that text_combined is free of SEPA noise."""
        extractor = FeatureExtractor()

        transaction = TransactionInput(
            date=date(2024, 1, 15),
            name="Netflix GmbH",
            purpose="EREF+R2024 SVWZ+Monthly subscription",
            amount=-12.99,
        )

        features = extractor.extract_features(transaction)
        text = features["text_combined"]

        assert "eref" not in text
        assert "svwz" not in text
        assert "r2024" not in text
        assert "netflix" in text
        assert "monthly" in text
        assert "subscription" in text

    def test_brand_key_normalizes_rails_legal_suffixes_and_branch_numbers(self):
        """Payment rail prefixes, legal suffixes, and branch digits collapse to the same brand key."""
        assert brand_key("VISA REWE Markt 42") == "REWE MARKT"
        assert brand_key("REWE Markt GmbH 99") == "REWE MARKT"
        assert brand_key("PayPal *Spotify AB") == "SPOTIFY"
        assert brand_key("") == ""

    def test_sector_flags_match_whole_words_phrases_and_german_compounds(self):
        """Sector indicators fire on whole words, phrases, and compound suffixes without substring noise."""
        idx = {name: i for i, name in enumerate(SECTOR_FEATURE_NAMES)}

        assert extract_sector_flags("DM Drogerie Markt")[idx["sec_drugstore"]] == 1.0
        assert extract_sector_flags("Media Markt Online")[idx["sec_electronics"]] == 1.0
        assert extract_sector_flags("Stadtapotheke am Markt")[idx["sec_pharmacy"]] == 1.0
        assert extract_sector_flags("Hausratversicherung Beitrag")[idx["sec_insurance"]] == 1.0
        assert extract_sector_flags("Subproject Totalcare")[idx["sec_fuel"]] == 0.0

    def test_enriched_features_populated(self):
        """Amount/cents, value-date lag, transaction type, and sector flags are extracted."""
        extractor = FeatureExtractor()
        txn = TransactionInput(
            date=date(2026, 3, 15),
            value_date=date(2026, 3, 17),
            name="VISA DM Drogerie 42",
            purpose="Transaction Type: Purchase Apple Pay",
            amount=-19.99,
        )
        features = extractor.extract_features(txn)
        assert features["is_99_cents"] == 1
        assert features["is_exact_euro"] == 0
        assert features["value_date_lag"] == 2
        assert features["transaction_type"] == "purchase"
        assert features["is_visa"] == 1
        assert features["is_wallet_pay"] == 1
        assert features["sec_drugstore"] == 1
        assert features["brand_key"] == "DM DROGERIE"


if __name__ == "__main__":
    pytest.main([__file__])
