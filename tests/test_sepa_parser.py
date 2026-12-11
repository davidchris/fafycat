"""Tests for SEPA field parsing."""

import pytest

from fafycat.ml.sepa_parser import SepaFieldParser


class TestSepaFieldParser:
    """Test SEPA field extraction and noise stripping."""

    def test_creditor_id_from_cred_prefix(self):
        """Test Creditor-ID extraction from CRED+ marker."""
        parser = SepaFieldParser()
        fields = parser.extract_fields("CRED+DE98ZZZ09999999999 SVWZ+Spotify")
        assert fields["creditor_id"] == "DE98ZZZ09999999999"
        assert fields["has_creditor_id"] == 1

    def test_creditor_id_from_free_text(self):
        """Test Creditor-ID extraction from Glaeubiger-ID label."""
        parser = SepaFieldParser()
        fields = parser.extract_fields("Glaeubiger-ID: DE02SAP00000000001")
        assert fields["creditor_id"] == "DE02SAP00000000001"

    def test_iban_with_spaces(self):
        """Test IBAN extraction with spaces between groups."""
        parser = SepaFieldParser()
        fields = parser.extract_fields("IBAN: DE89 3704 0044 0532 0130 00")
        assert fields["has_iban"] == 1
        assert fields["iban_bank_prefix"] == "DE893704"

    def test_iban_without_spaces(self):
        """Test IBAN extraction without spaces."""
        parser = SepaFieldParser()
        fields = parser.extract_fields("IBAN:DE89370400440532013000")
        assert fields["has_iban"] == 1
        assert fields["iban_bank_prefix"] == "DE893704"

    def test_non_german_iban(self):
        """Test IBAN extraction for non-German (Austrian) IBAN."""
        parser = SepaFieldParser()
        fields = parser.extract_fields("IBAN: AT61 1904 3002 3457 3201")
        assert fields["has_iban"] == 1
        assert fields["iban_bank_prefix"] == "AT611904"

    def test_mandate_ref_long_form(self):
        """Test mandate reference detection via Mandatsreferenz label."""
        parser = SepaFieldParser()
        fields = parser.extract_fields("Mandatsreferenz: ABC-123-DEF")
        assert fields["has_mandate_ref"] == 1

    def test_mandate_ref_short_form(self):
        """Test mandate reference detection via Mandat label."""
        parser = SepaFieldParser()
        fields = parser.extract_fields("Mandat: M2024-001")
        assert fields["has_mandate_ref"] == 1

    def test_mandate_ref_mref_marker(self):
        """Test mandate reference detection via MREF+ marker."""
        parser = SepaFieldParser()
        fields = parser.extract_fields("MREF+M-NETFLIX-001")
        assert fields["has_mandate_ref"] == 1

    def test_no_sepa_fields(self):
        """Test that non-SEPA text returns all zeros/empty."""
        parser = SepaFieldParser()
        fields = parser.extract_fields("Kartenzahlung EDEKA Markt")
        assert fields["has_creditor_id"] == 0
        assert fields["creditor_id"] == ""
        assert fields["has_iban"] == 0
        assert fields["iban_bank_prefix"] == ""
        assert fields["has_mandate_ref"] == 0

    def test_empty_string(self):
        """Test that empty string returns all zeros/empty."""
        parser = SepaFieldParser()
        fields = parser.extract_fields("")
        assert fields["has_creditor_id"] == 0
        assert fields["creditor_id"] == ""
        assert fields["has_iban"] == 0
        assert fields["iban_bank_prefix"] == ""
        assert fields["has_mandate_ref"] == 0

    def test_full_sepa_lastschrift(self):
        """Test extraction from a realistic full SEPA Lastschrift string."""
        parser = SepaFieldParser()
        text = (
            "SEPA-BASISLASTSCHRIFT EREF+R2024123456 MREF+M-NETFLIX-001 "
            "CRED+DE98ZZZ09999999999 SVWZ+Netflix Premium Abo "
            "IBAN: DE89 3704 0044 0532 0130 00 BIC COBADEFFXXX"
        )
        fields = parser.extract_fields(text)
        assert fields["has_creditor_id"] == 1
        assert fields["creditor_id"] == "DE98ZZZ09999999999"
        assert fields["has_iban"] == 1
        assert fields["iban_bank_prefix"] == "DE893704"
        assert fields["has_mandate_ref"] == 1

    def test_strip_sepa_noise(self):
        """Test stripping of all SEPA noise, preserving semantic content."""
        parser = SepaFieldParser()
        text = (
            "EREF+R2024123456 KREF+2024012300001 SVWZ+Spotify Premium Monthly "
            "IBAN: DE89 3704 0044 0532 0130 00 BIC COBADEFFXXX"
        )
        result = parser.strip_noise(text)
        assert "EREF" not in result
        assert "KREF" not in result
        assert "SVWZ" not in result
        assert "DE89" not in result
        assert "COBADEFF" not in result
        assert result == "Spotify Premium Monthly"

    def test_strip_sepa_prefixes(self):
        """Test stripping of SEPA transaction type prefixes."""
        parser = SepaFieldParser()
        assert parser.strip_noise("SEPA-LASTSCHRIFT Netflix GmbH") == "Netflix GmbH"

    def test_strip_preserves_svwz_content(self):
        """Test that SVWZ+ marker is stripped but content is preserved."""
        parser = SepaFieldParser()
        assert parser.strip_noise("SVWZ+Spotify Premium Monthly") == "Spotify Premium Monthly"

    def test_iban_rejects_visa_arn_and_invalid_checksum(self):
        """Mod-97 checksum and word boundaries reject VISA ARN false positives."""
        parser = SepaFieldParser()
        assert parser.extract_iban("VISA ARN7439029384729384729384 KAUFUMSATZ") is None
        assert parser.extract_fields("VISA ARN7439029384729384729384")["has_iban"] == 0
        # Bad check digits (00 instead of 89) must be rejected.
        assert parser.extract_iban("IBAN: DE00 3704 0044 0532 0130 00") is None

    def test_iban_stops_at_account_boundary_before_purpose_words(self):
        """Valid shorter IBANs followed by purpose words are not swallowed into invalid matches."""
        parser = SepaFieldParser()
        assert parser.extract_iban("AT611904300234573201 Rent") == "AT611904300234573201"
        assert parser.extract_iban("IBAN: AT61 1904 3002 3457 3201 Rent") == "AT611904300234573201"
        assert parser.extract_iban("IBAN: DE89 3704 0044 0532 0130 00 BIC COBADEFFXXX") == "DE89370400440532013000"
        # Trailing alphanumeric characters glued to an IBAN violate the token boundary.
        assert parser.extract_iban("DE89370400440532013000EXTRA") is None

    def test_mandate_ref_english_label(self):
        """English Mandate Reference label is recognized."""
        parser = SepaFieldParser()
        assert parser.has_mandate_ref("Mandate Reference: M-2026-001") is True

    def test_extract_transaction_type(self):
        """Structured Transaction Type and German banking keywords are normalized."""
        parser = SepaFieldParser()
        assert parser.extract_transaction_type("Transaction Type: Purchase | Apple Pay") == "purchase"
        assert parser.extract_transaction_type("Dauerauftrag Miete") == "dauerauftrag"
        assert parser.extract_transaction_type("Regular memo") == ""

    def test_clean_purpose_for_ml_strips_random_refs_and_keeps_signal(self):
        """Card masks, dates, times, and random IDs are removed while short semantic tokens survive."""
        parser = SepaFieldParser()
        raw = (
            "2026-03-14 14:32:05 NR. XXXX 1234 ARN7439029384729384729384 "
            "FOLGENR.01 VERFALLD.2027 Creditor ID: DE98ZZZ09999999999 "
            "Mandate Reference: M-999 Apple Pay Kaufumsatz dm db"
        )
        cleaned = parser.clean_purpose_for_ml(raw)
        assert "xxxx" not in cleaned
        assert "arn7439" not in cleaned
        assert "folgenr" not in cleaned
        assert "verfalld" not in cleaned
        assert "de98zzz" not in cleaned
        assert "apple pay" in cleaned
        assert "kaufumsatz" in cleaned
        assert "dm" in cleaned.split()
        assert "db" in cleaned.split()


if __name__ == "__main__":
    pytest.main([__file__])
