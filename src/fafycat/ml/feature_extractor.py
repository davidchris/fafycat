"""Feature extraction for transaction categorization."""

import re
from typing import Any

import numpy as np

from ..core.models import TransactionInput
from .sepa_parser import SepaFieldParser

LOCATION_SUFFIXES: frozenset[str] = frozenset({"berlin", "münchen", "hamburg", "köln", "frankfurt", "stuttgart"})
"""City names a card terminal appends after the merchant name, compared case-insensitively."""

COUNTRY_SUFFIX = "DE"
"""Country code a card terminal appends. Matched in upper case only, so the word "de" in a name survives."""


class MerchantCleaner:
    """Clean and normalize merchant names."""

    VERSION = 2
    """Bumped whenever ``clean`` changes its output, so stored Merchant Patterns get recomputed."""

    def __init__(self):
        self.sepa_parser = SepaFieldParser()
        self.patterns = [
            r"\d{4}\.\d{2}\.\d{2}.*",  # Dates
            r"//.*",  # Location info after //
            r"Folgenr\.\d+.*",  # Transaction numbers
            r"\bNR\.\d+.*",  # Reference numbers
            r"\d{2}:\d{2}:\d{2}.*",  # Times
        ]

    def clean(self, merchant_name: str) -> str:
        """Clean and normalize merchant name."""
        if not merchant_name:
            return ""

        cleaned = merchant_name.strip()
        cleaned = self.sepa_parser.strip_noise(cleaned)
        # Card aggregators write "PayPal *Spotify", "SumUp *Cafe X": the part
        # after the asterisk is the real merchant, so keep it as its own word.
        cleaned = cleaned.replace("*", " ")

        # Remove patterns
        for pattern in self.patterns:
            cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE)

        cleaned = self._strip_location_suffix(cleaned)

        # Normalize whitespace and case
        cleaned = re.sub(r"\s+", " ", cleaned)
        cleaned = cleaned.strip().upper()

        # Remove common prefixes/suffixes
        prefixes_to_remove = ["EC ", "KARTE NR", "FOLGENR"]
        for prefix in prefixes_to_remove:
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix) :].strip()

        return cleaned

    @staticmethod
    def _strip_location_suffix(name: str) -> str:
        """Drop a trailing location suffix, keeping at least one word.

        The suffix is the run of city names, country codes and numbers at the
        end of the name, cut from its first city or country code: "EDEKA Markt
        Berlin 1234" loses "Berlin 1234", "REWE Markt 42" keeps its number.
        Words before that run are never touched, so "Cafe de Paris" and
        "Frankfurt Airport" stay whole.
        """
        words = name.split()

        def is_location(word: str) -> bool:
            return word == COUNTRY_SUFFIX or word.casefold() in LOCATION_SUFFIXES

        cut = len(words)
        for index in range(len(words) - 1, 0, -1):
            word = words[index]
            if is_location(word):
                cut = index
            elif not word.isdigit():
                break
        return " ".join(words[:cut])


class TextPreprocessor:
    """Process text fields for NLP features."""

    def __init__(self):
        self.sepa_parser = SepaFieldParser()
        self.stopwords = {
            "und",
            "oder",
            "der",
            "die",
            "das",
            "ein",
            "eine",
            "einen",
            "vom",
            "zum",
            "zur",
            "am",
            "im",
            "an",
            "auf",
            "bei",
            "mit",
        }

    def process(self, text: str) -> str:
        """Process text for feature extraction."""
        if not text:
            return ""

        # Strip SEPA noise before lowercasing (patterns rely on uppercase markers)
        text = self.sepa_parser.strip_noise(text)

        # Convert to lowercase
        text = text.lower()

        # Remove special characters but keep spaces
        text = re.sub(r"[^\w\s]", " ", text)

        # Remove extra whitespace
        text = re.sub(r"\s+", " ", text)

        # Remove stopwords
        words = text.split()
        words = [word for word in words if word not in self.stopwords and len(word) > 2]

        return " ".join(words)


MERCHANT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "is_supermarket": ("edeka", "rewe", "aldi", "lidl", "kaufland", "netto"),
    "is_gas_station": ("shell", "esso", "aral", "bp", "total", "tankstelle"),
    "is_restaurant": ("mcdonald", "burger", "pizza", "restaurant", "cafe"),
    "is_transport": ("deutsche bahn", "db", "bvg", "uber", "taxi"),
    "is_tech": ("amazon", "apple", "google", "microsoft", "netflix"),
}
"""Merchant category indicator features and the words that set them."""

_MERCHANT_KEYWORD_PATTERNS = {
    feature: re.compile(r"\b(?:" + "|".join(re.escape(word) for word in words) + r")\b", re.IGNORECASE)
    for feature, words in MERCHANT_KEYWORDS.items()
}
"""Keywords match as whole words only: "TOTAL" is a gas station, "Totalcare" is not."""

# Generic German / European personal-finance sector vocabulary.
# Used as coarse domain indicators across all ML voters so unseen merchants can
# still generalize to the user's own categories without hard-coding any user data.
SECTOR_WHOLE_WORDS: dict[str, tuple[str, ...]] = {
    "sec_supermarket": (
        "edeka",
        "rewe",
        "aldi",
        "lidl",
        "kaufland",
        "netto",
        "penny",
        "norma",
        "real",
        "tegut",
        "alnatura",
        "denns",
        "biomarkt",
        "bio",
        "supermarkt",
        "lebensmittel",
        "globus",
        "hit",
        "famila",
        "nahkauf",
        "markt",
        "coop",
        "migros",
        "spar",
        "billa",
        "carrefour",
        "tesco",
    ),
    "sec_drugstore": ("dm", "rossmann", "mueller", "müller", "budni", "drogerie", "douglas", "sephora"),
    "sec_bakery": (
        "bäcker",
        "baecker",
        "bäckerei",
        "baeckerei",
        "backwerk",
        "kamps",
        "backhaus",
        "konditorei",
        "bakery",
        "boulangerie",
    ),
    "sec_cafe_bar": (
        "cafe",
        "café",
        "coffee",
        "kaffee",
        "espresso",
        "roastery",
        "rösterei",
        "starbucks",
        "bar",
        "pub",
        "brauhaus",
        "eis",
        "gelato",
    ),
    "sec_restaurant": (
        "restaurant",
        "bistro",
        "trattoria",
        "osteria",
        "pizzeria",
        "pizza",
        "burger",
        "sushi",
        "ramen",
        "kebap",
        "kebab",
        "döner",
        "doener",
        "imbiss",
        "mcdonald",
        "kfc",
        "subway",
        "vapiano",
        "l'osteria",
        "hans im glück",
        "thai",
        "viet",
        "indian",
        "greek",
        "steak",
        "taverna",
        "gaststätte",
        "wirtshaus",
        "kantine",
        "mensa",
        "kitchen",
        "grill",
        "noodle",
        "taco",
        "tapas",
        "brasserie",
    ),
    "sec_delivery": (
        "lieferando",
        "wolt",
        "uber eats",
        "gorillas",
        "flink",
        "getir",
        "picnic",
        "hellofresh",
        "knuspr",
        "deliveroo",
    ),
    "sec_pharmacy": ("apotheke", "pharmacy", "docmorris", "shop apotheke", "medpex", "sanicare"),
    "sec_medical": (
        "arzt",
        "ärzte",
        "praxis",
        "klinik",
        "krankenhaus",
        "hospital",
        "zahnarzt",
        "tierarzt",
        "optik",
        "fielmann",
        "apollo",
        "physio",
        "therapie",
        "labor",
        "medizin",
        "gesundheit",
        "doctor",
        "dental",
        "clinic",
        "dr med",
        "mvz",
        "hebamme",
    ),
    "sec_fuel": (
        "shell",
        "esso",
        "aral",
        "bp",
        "total",
        "jet",
        "hem",
        "avia",
        "orlen",
        "star",
        "agip",
        "eni",
        "tankstelle",
        "tank",
        "benzin",
        "ionity",
        "enbw mobility",
        "fastned",
    ),
    "sec_transit": (
        "deutsche bahn",
        "db",
        "bahn",
        "bvg",
        "mvg",
        "hvv",
        "kvb",
        "vbb",
        "rmv",
        "vrr",
        "vvs",
        "sbb",
        "oebb",
        "uber",
        "bolt",
        "freenow",
        "taxi",
        "flixbus",
        "flixtrain",
        "tier",
        "lime",
        "voi",
        "nextbike",
        "miles",
        "sixt",
        "share now",
        "cambio",
        "europcar",
        "hertz",
        "avis",
        "blablacar",
    ),
    "sec_parking": (
        "parkhaus",
        "parkplatz",
        "parking",
        "easypark",
        "apcoa",
        "contipark",
        "parkster",
        "tiefgarage",
        "parken",
    ),
    "sec_travel": (
        "hotel",
        "hostel",
        "motel",
        "resort",
        "airbnb",
        "booking",
        "expedia",
        "hrs",
        "trivago",
        "lufthansa",
        "eurowings",
        "ryanair",
        "easyjet",
        "klm",
        "air france",
        "swiss",
        "british airways",
        "condor",
        "tuifly",
        "airline",
        "airport",
        "flughafen",
        "ferien",
        "urlaub",
        "camping",
        "pension",
    ),
    "sec_clothing": (
        "h&m",
        "zara",
        "uniqlo",
        "zalando",
        "about you",
        "asos",
        "c&a",
        "peek",
        "cloppenburg",
        "mango",
        "cos",
        "arket",
        "nike",
        "adidas",
        "decathlon",
        "intersport",
        "globetrotter",
        "deichmann",
        "görtz",
        "snipes",
        "foot locker",
        "esprit",
        "tom tailor",
        "s.oliver",
        "primark",
        "mode",
        "schuh",
        "textil",
        "bekleidung",
        "fashion",
        "tailor",
        "atelier",
    ),
    "sec_home_diy": (
        "ikea",
        "obi",
        "bauhaus",
        "hornbach",
        "toom",
        "hagebau",
        "hellweg",
        "poco",
        "roller",
        "xxxlutz",
        "segmüller",
        "home24",
        "westwing",
        "depot",
        "butlers",
        "nanu nana",
        "action",
        "tedi",
        "woolworth",
        "blumen",
        "garten",
        "pflanzen",
        "dehner",
        "möbel",
        "haushalt",
        "reinigung",
    ),
    "sec_electronics": (
        "mediamarkt",
        "media markt",
        "saturn",
        "cyberport",
        "notebooksbilliger",
        "alternate",
        "conrad",
        "apple",
        "samsung",
        "gravis",
        "expert",
        "euronics",
    ),
    "sec_online_retail": ("amazon", "amzn", "ebay", "etsy", "otto", "kaufland.de", "aliexpress", "temu", "galaxus"),
    "sec_media_sub": (
        "netflix",
        "spotify",
        "disney",
        "prime",
        "audible",
        "kindle",
        "apple.com",
        "google",
        "youtube",
        "microsoft",
        "adobe",
        "dropbox",
        "icloud",
        "openai",
        "anthropic",
        "github",
        "jetbrains",
        "dazn",
        "sky",
        "rtl",
        "zeit",
        "spiegel",
        "faz",
        "sz",
        "nytimes",
        "substack",
        "patreon",
        "rundfunk",
        "ard",
        "zdf",
        "gez",
        "abo",
        "subscription",
    ),
    "sec_books_culture": (
        "thalia",
        "hugendubel",
        "dussmann",
        "osiander",
        "buchhandlung",
        "bücher",
        "buch",
        "book",
        "kino",
        "cinema",
        "cinemaxx",
        "uci",
        "yorck",
        "theater",
        "oper",
        "museum",
        "konzert",
        "eventim",
        "ticketmaster",
        "tickets",
        "zoo",
        "tierpark",
        "schwimmbad",
        "therme",
        "sauna",
    ),
    "sec_fitness": (
        "fitness",
        "mcfit",
        "fitx",
        "john reed",
        "holmes place",
        "urban sports",
        "classpass",
        "yoga",
        "boulder",
        "kletter",
        "sport",
        "verein",
        "gym",
        "pilates",
    ),
    "sec_insurance": (
        "versicherung",
        "allianz",
        "huk",
        "axa",
        "ergo",
        "generali",
        "debeka",
        "r+v",
        "zurich",
        "barmenia",
        "signal iduna",
        "hansemerkur",
        "gothaer",
        "lvm",
        "devk",
        "cosmosdirekt",
        "getsurance",
        "feather",
        "friday",
        "clark",
        "techniker krankenkasse",
        "tk",
        "aok",
        "barmer",
        "dak",
    ),
    "sec_telecom": (
        "telekom",
        "vodafone",
        "o2",
        "telefonica",
        "1&1",
        "congstar",
        "fraenk",
        "freenet",
        "mobilcom",
        "pyur",
        "m-net",
        "netcologne",
        "sim.de",
        "winsim",
        "handy",
        "mobilfunk",
        "internet",
        "dsl",
        "glasfaser",
    ),
    "sec_utilities": (
        "stadtwerke",
        "vattenfall",
        "e.on",
        "eon",
        "enbw",
        "rwe",
        "lichtblick",
        "naturstrom",
        "octopus",
        "tibber",
        "strom",
        "gas",
        "wasser",
        "fernwärme",
        "heizung",
        "energie",
        "abfall",
        "bsr",
    ),
    "sec_housing": (
        "miete",
        "kaltmiete",
        "warmmiete",
        "nebenkosten",
        "hausverwaltung",
        "wohnung",
        "immobilien",
        "vonovia",
        "deutsche wohnen",
        "howoge",
        "gewobag",
        "degewo",
        "gesobau",
        "genossenschaft",
        "hypothek",
        "baufinanzierung",
    ),
    "sec_kids_edu": (
        "kita",
        "kindergarten",
        "kindertagesstätte",
        "schule",
        "förderverein",
        "schulverein",
        "babymarkt",
        "babyone",
        "mytoys",
        "smyths",
        "lego",
        "spielzeug",
        "kinder",
        "eltern",
        "kindergeld",
        "elterngeld",
        "universität",
        "hochschule",
        "vhs",
        "kurs",
    ),
    "sec_finance_save": (
        "sparen",
        "sparplan",
        "tagesgeld",
        "festgeld",
        "depot",
        "etf",
        "aktien",
        "fonds",
        "trade republic",
        "scalable",
        "ing diba",
        "comdirect",
        "consorsbank",
        "flatex",
        "dkb broker",
        "vanguard",
        "ishares",
        "wertpapier",
        "dividende",
        "zinsen",
        "rücklage",
        "bauspar",
        "riester",
        "altersvorsorge",
    ),
    "sec_income_tax": (
        "gehalt",
        "lohn",
        "entgeltabrechnung",
        "salary",
        "payroll",
        "bonus",
        "honorar",
        "vergütung",
        "finanzamt",
        "steuer",
        "erstattung",
        "rückzahlung",
        "cashback",
        "dividende",
    ),
    "sec_cash_fee": (
        "geldautomat",
        "bargeld",
        "atm",
        "auszahlung",
        "kontoführung",
        "entgelt",
        "gebühr",
        "zins",
        "kreditkarte",
        "jahresgebühr",
        "spende",
        "donation",
    ),
}

# German compound suffixes matching at the end of a longer word (e.g. "stadtapotheke", "zahnarztpraxis").
SECTOR_SUFFIXES: dict[str, tuple[str, ...]] = {
    "sec_supermarket": ("markt", "supermarkt", "biomarkt", "lebensmittel"),
    "sec_bakery": ("bäckerei", "baeckerei", "bäcker", "baecker", "backhaus", "konditorei"),
    "sec_pharmacy": ("apotheke",),
    "sec_medical": ("arzt", "praxis", "klinik", "therapie", "optik"),
    "sec_fuel": ("tankstelle", "autohaus", "werkstatt"),
    "sec_parking": ("parkhaus", "parkplatz", "garage"),
    "sec_insurance": ("versicherung", "krankenkasse", "kasse"),
    "sec_utilities": ("stadtwerke", "energie", "strom", "wasser"),
    "sec_housing": ("verwaltung", "wohnung", "miete", "baugenossenschaft"),
    "sec_books_culture": ("buchhandlung", "theater", "museum", "kino"),
    "sec_fitness": ("studio", "verein", "fitness"),
    "sec_restaurant": ("restaurant", "pizzeria", "bistro", "imbiss", "brauhaus", "kantine"),
    "sec_cafe_bar": ("rösterei", "roesterei", "kaffee", "cafe"),
    "sec_home_diy": ("baumarkt", "möbel", "moebel", "garten", "blumen"),
    "sec_kids_edu": ("schule", "kita", "kindergarten", "spielzeug"),
}

SECTOR_FEATURE_NAMES: tuple[str, ...] = tuple(SECTOR_WHOLE_WORDS.keys())
"""Column names for the generic sector indicator vector produced by :func:`extract_sector_flags`."""

_PHRASE_CHARS = (" ", ".", "&", "'", "+", "-")
_SECTOR_SINGLE_WORDS: dict[str, frozenset[str]] = {
    sec: frozenset(w for w in words if not any(ch in w for ch in _PHRASE_CHARS))
    for sec, words in SECTOR_WHOLE_WORDS.items()
}
_SECTOR_PHRASES: dict[str, tuple[re.Pattern[str], ...]] = {
    sec: tuple(
        re.compile(r"(?<!\w)" + re.escape(w) + r"(?!\w)", re.IGNORECASE)
        for w in words
        if any(ch in w for ch in _PHRASE_CHARS)
    )
    for sec, words in SECTOR_WHOLE_WORDS.items()
}
_WORD_SPLIT_RE = re.compile(r"[a-zäöüß0-9]+")

_BRAND_RAIL_PREFIX = re.compile(r"^(?:VISA|MASTERCARD|GIROCARD|DEBITKARTE|LASTSCHRIFT|PAYPAL)\s+")
_BRAND_PUNCT = re.compile(r"[^\w\säöüß]")
_BRAND_LEGAL_SUFFIX = re.compile(r"\b(?:GMBH|CO|KG|AG|UG|OHG|MBH|INC|LTD|SARL|BV|EK|SE|DE|EU|COM|CORP|PLC|NV|AB|SA)\b")
_BRAND_NUMBERS = re.compile(r"\b\d+\b")
_WALLET_PAY_RE = re.compile(r"apple\s+pay|google\s+pay", re.IGNORECASE)
_DEFAULT_CLEANER = MerchantCleaner()


def brand_key(merchant_name: str, cleaner: MerchantCleaner | None = None) -> str:
    """Normalize a merchant name to its rail- and branch-invariant brand key.

    Strips leading payment-rail prefixes (``VISA``, ``PAYPAL``, ...), legal
    entity suffixes (``GMBH``, ``AG``, ``LTD``, ...), punctuation, and
    standalone branch numbers so store/payment variants like
    ``"VISA REWE Markt 42"`` and ``"REWE Markt GmbH 99"`` map to the same key.
    """
    cleaned = (cleaner or _DEFAULT_CLEANER).clean(merchant_name)
    if not cleaned:
        return ""
    key = _BRAND_RAIL_PREFIX.sub("", cleaned)
    key = _BRAND_PUNCT.sub(" ", key)
    key = _BRAND_LEGAL_SUFFIX.sub("", key)
    key = _BRAND_NUMBERS.sub("", key)
    return re.sub(r"\s+", " ", key).strip()


def extract_sector_flags(text: str) -> list[float]:
    """Compute binary generic personal-finance sector indicators for ``text``.

    Matches single keywords as exact tokens, multi-word/punctuated phrases on
    non-word boundaries, and German compound nouns by suffix.
    """
    if not text:
        return [0.0] * len(SECTOR_FEATURE_NAMES)
    low = text.lower()
    tokens = set(_WORD_SPLIT_RE.findall(low))
    flags: list[float] = []
    for sec in SECTOR_FEATURE_NAMES:
        hit = bool(tokens & _SECTOR_SINGLE_WORDS[sec])
        if not hit:
            phrases = _SECTOR_PHRASES[sec]
            if phrases and any(p.search(low) is not None for p in phrases):
                hit = True
        if not hit and sec in SECTOR_SUFFIXES:
            suffixes = SECTOR_SUFFIXES[sec]
            if any(len(tok) > len(suf) and tok.endswith(suf) for tok in tokens for suf in suffixes):
                hit = True
        flags.append(1.0 if hit else 0.0)
    return flags


class FeatureExtractor:
    """Extract features from transactions for ML model."""

    def __init__(self):
        self.merchant_cleaner = MerchantCleaner()
        self.text_preprocessor = TextPreprocessor()
        self.sepa_parser = SepaFieldParser()

    def extract_features(self, transaction: TransactionInput) -> dict[str, Any]:
        """Extract all features for ML model."""
        clean_merchant = self.merchant_cleaner.clean(transaction.name)
        clean_purpose = self.sepa_parser.clean_purpose_for_ml(transaction.purpose)
        b_key = brand_key(transaction.name, self.merchant_cleaner)
        purpose_lower = transaction.purpose.lower()
        name_lower = transaction.name.lower()
        amt_abs = abs(transaction.amount)
        cents_frac = round(amt_abs % 1.0, 2)
        value_date_lag = (transaction.value_date - transaction.date).days if transaction.value_date is not None else 0
        sector_flags = extract_sector_flags(f"{clean_merchant} {clean_purpose}")

        features = {
            # Numerical features
            "amount": transaction.amount,
            "amount_abs": amt_abs,
            "amount_log": np.log1p(amt_abs),
            "is_income": int(transaction.amount > 0),
            "is_round_amount": int(amt_abs % 10 == 0),
            "is_exact_euro": int(amt_abs % 1 == 0),
            "is_99_cents": int(abs((amt_abs % 1) - 0.99) < 0.015),
            "cents_fraction": cents_frac,
            "amount_magnitude": self._get_amount_magnitude(amt_abs),
            # Temporal features
            "day_of_month": transaction.date.day,
            "day_of_week": transaction.date.weekday(),
            "month": transaction.date.month,
            "is_weekend": int(transaction.date.weekday() >= 5),
            "is_month_start": int(transaction.date.day <= 5),
            "is_month_end": int(transaction.date.day >= 25),
            "is_holiday_season": int(transaction.date.month in [11, 12, 1]),
            "value_date_lag": value_date_lag,
            # Merchant features
            "merchant_clean": clean_merchant,
            "brand_key": b_key,
            "merchant_length": len(clean_merchant),
            "merchant_word_count": len(clean_merchant.split()) if clean_merchant else 0,
            "purpose_clean": clean_purpose,
            "purpose_length": len(clean_purpose),
            "purpose_word_count": len(clean_purpose.split()) if clean_purpose else 0,
            # Transaction type indicators (from purpose/name fields)
            "transaction_type": self.sepa_parser.extract_transaction_type(transaction.purpose),
            "is_lastschrift": int("lastschrift" in purpose_lower),
            "is_dauerauftrag": int("dauerauftrag" in purpose_lower),
            "is_kartenzahlung": int("karte" in purpose_lower),
            "is_visa": int("visa" in name_lower),
            "is_paypal": int("paypal" in name_lower or "paypal" in purpose_lower),
            "is_wallet_pay": int(_WALLET_PAY_RE.search(transaction.purpose) is not None),
            "is_online": int(any(x in purpose_lower for x in ["online", "internet", "paypal", "amazon"])),
            "is_recurring": int(any(x in purpose_lower for x in ["dauerauftrag", "standing order", "subscription"])),
            # Merchant category indicators (legacy whole-word flags + generic sector indicators)
            **{
                feature: int(pattern.search(clean_merchant) is not None)
                for feature, pattern in _MERCHANT_KEYWORD_PATTERNS.items()
            },
            **{name: int(val) for name, val in zip(SECTOR_FEATURE_NAMES, sector_flags, strict=True)},
            # Text for TF-IDF
            "text_combined": self.text_preprocessor.process(f"{transaction.name} {transaction.purpose}"),
            # Currency features
            "is_eur": int(transaction.currency == "EUR"),
            "currency": transaction.currency,
        }

        # SEPA field features (scan both name and purpose so IDs in either field are captured)
        sepa_fields = self.sepa_parser.extract_fields(f"{transaction.name} {transaction.purpose}")
        features.update(sepa_fields)

        return features

    def _get_amount_magnitude(self, amount: float) -> int:
        """Categorize amount by magnitude."""
        if amount < 10:
            return 0  # small
        if amount < 50:
            return 1  # medium
        if amount < 200:
            return 2  # large
        if amount < 1000:
            return 3  # very large
        return 4  # huge

    def extract_batch_features(self, transactions: list[TransactionInput]) -> list[dict[str, Any]]:
        """Extract features for a batch of transactions."""
        return [self.extract_features(txn) for txn in transactions]

    def get_numerical_feature_names(self) -> list[str]:
        """Get names of numerical features."""
        return [
            "amount",
            "amount_abs",
            "amount_log",
            "is_income",
            "is_round_amount",
            "is_exact_euro",
            "is_99_cents",
            "cents_fraction",
            "amount_magnitude",
            "day_of_month",
            "day_of_week",
            "month",
            "is_weekend",
            "is_month_start",
            "is_month_end",
            "is_holiday_season",
            "value_date_lag",
            "merchant_length",
            "merchant_word_count",
            "purpose_length",
            "purpose_word_count",
            "is_lastschrift",
            "is_dauerauftrag",
            "is_kartenzahlung",
            "is_visa",
            "is_paypal",
            "is_wallet_pay",
            "is_online",
            "is_recurring",
            *MERCHANT_KEYWORDS,
            *SECTOR_FEATURE_NAMES,
            "is_eur",
            "has_iban",
            "has_mandate_ref",
            "has_creditor_id",
        ]

    def get_categorical_feature_names(self) -> list[str]:
        """Get names of categorical features."""
        return ["merchant_clean", "currency", "creditor_id", "iban_bank_prefix", "transaction_type"]

    def get_text_feature_names(self) -> list[str]:
        """Get names of text features."""
        return ["text_combined", "merchant_clean", "purpose_clean"]
