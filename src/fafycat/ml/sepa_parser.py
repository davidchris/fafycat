"""SEPA field parsing for German banking transactions."""

import re


class SepaFieldParser:
    """Parse SEPA structured fields from German banking transaction strings.

    Patterns follow:
    - IBAN: ISO 13616
    - Creditor-ID: EU Regulation 260/2012
    - Field markers (EREF+, SVWZ+, etc.): German DK DFÜ-Abkommen
    """

    # --- Extraction patterns ---

    # Creditor-ID via CRED+ marker
    _CREDITOR_ID_CRED = re.compile(r"CRED\+([A-Z]{2}\d{2}[A-Z0-9]{3}[A-Z0-9]+)")
    # Creditor-ID via label (Glaeubiger-ID, Gläubiger-ID, or Creditor ID)
    _CREDITOR_ID_LABEL = re.compile(
        r"(?:Gl(?:ae|ä)ubiger-?ID|Creditor\s*ID):?\s*([A-Z]{2}\d{2}[A-Z0-9]{3}[A-Z0-9]+)", re.IGNORECASE
    )

    # Start anchor for IBAN candidates (ISO 13616: 2-letter country code + 2 check digits).
    # Word boundary prevents matching inside VISA ARN reference numbers (e.g. "ARN74...").
    _IBAN_START = re.compile(r"\b([A-Z]{2}\d{2})")

    # Official ISO 13616 IBAN lengths by country code so extraction stops at the exact
    # account boundary even when followed by space-separated purpose text (e.g. "AT61... Rent").
    _IBAN_COUNTRY_LENGTHS: dict[str, int] = {
        "AD": 24,
        "AE": 23,
        "AL": 28,
        "AT": 20,
        "AZ": 28,
        "BA": 20,
        "BE": 16,
        "BG": 22,
        "BH": 22,
        "BR": 29,
        "BY": 28,
        "CH": 21,
        "CR": 22,
        "CY": 28,
        "CZ": 24,
        "DE": 22,
        "DK": 18,
        "DO": 28,
        "EE": 20,
        "EG": 29,
        "ES": 24,
        "FI": 18,
        "FO": 18,
        "FR": 27,
        "GB": 22,
        "GE": 22,
        "GI": 23,
        "GL": 18,
        "GR": 27,
        "GT": 28,
        "HR": 21,
        "HU": 28,
        "IE": 22,
        "IL": 23,
        "IQ": 23,
        "IS": 26,
        "IT": 27,
        "JO": 30,
        "KW": 30,
        "KZ": 20,
        "LB": 28,
        "LC": 32,
        "LI": 21,
        "LT": 20,
        "LU": 20,
        "LV": 21,
        "LY": 25,
        "MC": 27,
        "MD": 24,
        "ME": 22,
        "MK": 19,
        "MR": 27,
        "MT": 31,
        "MU": 30,
        "NL": 18,
        "NO": 15,
        "PK": 24,
        "PL": 28,
        "PS": 29,
        "PT": 25,
        "QA": 29,
        "RO": 24,
        "RS": 22,
        "SA": 24,
        "SC": 31,
        "SE": 24,
        "SI": 19,
        "SK": 24,
        "SM": 27,
        "ST": 25,
        "SV": 28,
        "TL": 23,
        "TN": 24,
        "TR": 26,
        "UA": 29,
        "VA": 22,
        "VG": 24,
        "XK": 20,
    }

    # Mandate reference via MREF+ marker
    _MANDATE_MREF = re.compile(r"MREF\+\S+")
    # Mandate reference via German or English label
    _MANDATE_LABEL = re.compile(r"Mandat(?:sreferenz|e\s*Reference)?:?\s*\S+", re.IGNORECASE)

    # Structured transaction type field (e.g. DKB/CSV exports)
    _TXN_TYPE_LABEL = re.compile(r"Transaction\s*Type:\s*([^\s|,;]+)", re.IGNORECASE)
    _TXN_TYPE_KEYWORDS: tuple[str, ...] = (
        "dauerauftrag",
        "gutschrift",
        "überweisung",
        "ueberweisung",
        "entgelt",
        "lastschrift",
        "kartenzahlung",
    )

    # --- Noise stripping patterns ---

    # Markers where content is a reference/ID (strip marker + content)
    _NOISE_MARKERS = re.compile(r"(?:EREF|KREF|MREF|CRED|DDAT|ABWA|ABWE)\+\S*")
    # SVWZ+ marker only (content after it is the semantic purpose text)
    _SVWZ_MARKER = re.compile(r"SVWZ\+")
    # SEPA transaction type prefixes (BASISLASTSCHRIFT before LASTSCHRIFT to avoid partial match)
    _SEPA_PREFIXES = re.compile(
        r"\b(?:SEPA[-\s]?BASISLASTSCHRIFT|SEPA[-\s]?LASTSCHRIFT|SEPA[-\s]?GUTSCHRIFT"
        r"|SEPA[-\s]?[ÜUE]BERWEISUNG|KARTENZAHLUNG|FOLGELASTSCHRIFT)\b",
        re.IGNORECASE,
    )
    # IBAN with optional label
    _IBAN_STRIP = re.compile(r"(?:IBAN:?\s*)?\b[A-Z]{2}\d{2}\s?\d{4}\s?\d{4}\s?\d{4}\s?\d{4}\s?\d{0,4}")
    # BIC with label prefix
    _BIC_STRIP = re.compile(r"\bBIC[+:]?\s*[A-Z]{4}[A-Z]{2}[A-Z0-9]{2}(?:[A-Z0-9]{3})?")
    # Long reference numbers (6+ digits standalone)
    _LONG_REF = re.compile(r"\b\d{6,}\b")

    # Per-transaction random noise patterns stripped by clean_purpose_for_ml()
    _ML_CREDITOR_LABEL = re.compile(r"(?:Gl(?:ae|ä)ubiger-?ID|Creditor\s*ID):?\s*[A-Z]{2}\d{2}[A-Z0-9]+", re.IGNORECASE)
    _ML_CARD_MASK_AND_REF = re.compile(
        r"\b(?:NR\.?\s*XXXX\S*|XXXX\d*|ARN\d+|FOLGENR\.?\s*\d+|VERFALLD\.?\s*\d+)\b",
        re.IGNORECASE,
    )
    _ML_DATE = re.compile(r"\b\d{2,4}[./-]\d{2}[./-]\d{2,4}\b")
    _ML_TIME = re.compile(r"\b\d{2}:\d{2}(?::\d{2})?\b")
    _ML_LONG_ALNUM_ID = re.compile(r"\b[A-Z]{0,4}\d{6,}[A-Z0-9]*\b", re.IGNORECASE)
    _ML_DIGITS = re.compile(r"\b\d{3,}\b")

    @classmethod
    def is_valid_iban(cls, iban: str) -> bool:
        """Validate an unspaced uppercase IBAN via ISO 13616 country length and mod-97 checksum."""
        if not (15 <= len(iban) <= 34) or not iban[:2].isalpha() or not iban[2:4].isdigit():
            return False
        expected_len = cls._IBAN_COUNTRY_LENGTHS.get(iban[:2])
        if expected_len is not None and len(iban) != expected_len:
            return False
        rearranged = iban[4:] + iban[:4]
        digits = "".join(str(ord(ch) - 55) if ch.isalpha() else ch for ch in rearranged)
        try:
            return int(digits) % 97 == 1
        except ValueError:
            return False

    def extract_creditor_id(self, text: str) -> str | None:
        """Extract SEPA Creditor-ID (EU Regulation 260/2012).

        Looks for CRED+ marker or Glaeubiger-ID/Gläubiger-ID/Creditor ID label.
        Format: 2-letter country + 2 check digits + 3-char business code + identifier.
        """
        if not text:
            return None
        match = self._CREDITOR_ID_CRED.search(text)
        if match:
            return match.group(1)
        match = self._CREDITOR_ID_LABEL.search(text)
        if match:
            return match.group(1)
        return None

    def extract_iban(self, text: str) -> str | None:
        """Extract the first valid IBAN (ISO 13616, verified via country length & mod-97).

        Handles both spaced (``DE89 3704 0044 ...``) and unspaced formats, stopping
        at the actual account boundary even when followed by purpose words (e.g.
        ``AT611904300234573201 Rent``), while rejecting false positives such as
        VISA Acquirer Reference Numbers (``ARN...``).
        """
        if not text:
            return None
        upper = text.upper()
        n = len(upper)
        for match in self._IBAN_START.finditer(upper):
            country = match.group(1)[:2]
            expected_len = self._IBAN_COUNTRY_LENGTHS.get(country)
            max_len = expected_len if expected_len is not None else 34

            buf: list[str] = list(match.group(1))
            pos = match.end()
            while pos < n and len(buf) < max_len:
                ch = upper[pos]
                if ch.isascii() and ch.isalnum():
                    buf.append(ch)
                    pos += 1
                elif ch == " " and pos + 1 < n and upper[pos + 1].isascii() and upper[pos + 1].isalnum():
                    # Check candidate boundary before consuming the next space-separated group.
                    if expected_len is None and len(buf) >= 15:
                        cand = "".join(buf)
                        if self.is_valid_iban(cand):
                            return cand
                    pos += 1
                else:
                    break

            # Candidate must end on a non-alphanumeric boundary (not inside a longer token).
            if pos < n and upper[pos].isascii() and upper[pos].isalnum():
                continue
            cand = "".join(buf)
            if self.is_valid_iban(cand):
                return cand
        return None

    def extract_iban_bank_prefix(self, text: str) -> str:
        """Extract first 8 characters of IBAN (country + check + bank code).

        Returns empty string if no valid IBAN found.
        """
        iban = self.extract_iban(text)
        if iban:
            return iban[:8]
        return ""

    def has_mandate_ref(self, text: str) -> bool:
        """Check for SEPA mandate reference (Mandatsreferenz / Mandate Reference).

        Looks for MREF+ marker or Mandatsreferenz/Mandat/Mandate Reference label.
        """
        if not text:
            return False
        return bool(self._MANDATE_MREF.search(text) or self._MANDATE_LABEL.search(text))

    def extract_transaction_type(self, text: str) -> str:
        """Extract the normalized banking transaction type, or empty string if unknown."""
        if not text:
            return ""
        match = self._TXN_TYPE_LABEL.search(text)
        if match:
            return match.group(1).lower()
        lower = text.lower()
        for keyword in self._TXN_TYPE_KEYWORDS:
            if keyword in lower:
                return keyword
        return ""

    def extract_fields(self, text: str) -> dict:
        """Extract all SEPA fields from transaction text.

        Returns:
            Dict with keys: has_creditor_id, creditor_id, has_iban, iban,
            iban_bank_prefix, has_mandate_ref.
        """
        creditor_id = self.extract_creditor_id(text)
        iban = self.extract_iban(text)
        mandate = self.has_mandate_ref(text)
        return {
            "has_creditor_id": int(creditor_id is not None),
            "creditor_id": creditor_id or "",
            "has_iban": int(iban is not None),
            "iban": iban or "",
            "iban_bank_prefix": iban[:8] if iban else "",
            "has_mandate_ref": int(mandate),
        }

    def strip_noise(self, text: str) -> str:
        """Remove SEPA markers, identifiers, and banking noise from text.

        Preserves semantic content (merchant names, purpose descriptions).
        SVWZ+ marker is stripped but its content (the purpose text) is preserved.
        """
        if not text:
            return ""
        result = text
        # Order matters: strip markers before their content gets fragmented
        result = self._NOISE_MARKERS.sub("", result)
        result = self._SVWZ_MARKER.sub("", result)
        result = self._SEPA_PREFIXES.sub("", result)
        result = self._IBAN_STRIP.sub("", result)
        result = self._BIC_STRIP.sub("", result)
        result = self._LONG_REF.sub("", result)
        # Normalize whitespace
        result = re.sub(r"\s+", " ", result).strip()
        return result

    def clean_purpose_for_ml(self, text: str) -> str:
        """Strip random per-transaction refs/dates/card masks while preserving semantic tokens.

        Unlike :meth:`strip_noise` followed by heavy stopword/length filtering,
        this removes high-entropy transaction identifiers (dates, timestamps,
        card masks, VISA ARNs, creditor/mandate labels, standalone 3+ digit
        numbers) while keeping informative short tokens (e.g. ``dm``, ``db``,
        ``o2``) and payment-channel cues (e.g. ``apple pay``, ``kaufumsatz``).
        """
        if not text:
            return ""
        result = self.strip_noise(text)
        result = self._ML_CREDITOR_LABEL.sub(" ", result)
        result = self._MANDATE_LABEL.sub(" ", result)
        result = self._ML_CARD_MASK_AND_REF.sub(" ", result)
        result = self._ML_DATE.sub(" ", result)
        result = self._ML_TIME.sub(" ", result)
        result = self._ML_LONG_ALNUM_ID.sub(" ", result)
        result = self._ML_DIGITS.sub(" ", result)
        result = result.lower()
        result = re.sub(r"[^\w\säöüß]", " ", result)
        return re.sub(r"\s+", " ", result).strip()
