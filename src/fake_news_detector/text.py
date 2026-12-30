"""Text normalization, tokenization, language detection and style features.

Pure standard library. Handles English and Roman Urdu (Urdu written in
Latin script), which is how most viral WhatsApp forwards in Pakistan read.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

ENGLISH_STOPWORDS = frozenset(
    "a an the and or but if then else of at by for with about into through "
    "after over between out against during without before under around among "
    "is are was were be been being have has had do does did will would shall "
    "should can could may might must i you he she it we they me him her us "
    "them my your his its our their this that these those am as to in on "
    "from not no yes so than too very just".split()
)

ROMAN_URDU_STOPWORDS = frozenset(
    "ka ki ke ko se mein me par aur ya lekin magar hai hain tha thi thay ho "
    "hoga hogi honge gaya gayi gaye kar karke karna karen karein raha rahi "
    "rahe bhi to hi ne is us iss uss yeh ye woh wo aik ek do teen apne apni "
    "apna mera meri mere tera teri hamara hamari tumhara aap hum tum main "
    "mein nahi nahin na mat kab kahan kyun kaise kya kon kaun kis kisne "
    "jab tab ab phir bhi sirf bohat boht zyada kam kuch sab har koi kisi "
    "liye wala wali walay diye diya di gayi liye hue hui hua".split()
)

STOPWORDS = ENGLISH_STOPWORDS | ROMAN_URDU_STOPWORDS

# Words that mark Roman Urdu strongly (not common English words).
ROMAN_URDU_MARKERS = frozenset(
    "hai hain tha thi thay karen karein mein nahi kyun kaise kya aap hum "
    "bohat zyada liye wala wali mutabiq khabar hukumat awam logon shehar "
    "mulk paisa muft inaam jeet gaya gayi hoga hogi raha rahi bhi aur "
    "lekin magar phir sirf sab kuch har koi share forward karen".split()
)

SENSATIONAL_PHRASES = (
    "shocking", "you won't believe", "you wont believe", "mind blowing",
    "mind-blowing", "secret revealed", "hidden truth", "they don't want",
    "they dont want", "wake up", "exposed", "bombshell", "unbelievable",
    "miracle", "100% guaranteed", "guaranteed cure", "instant cure",
    "cures all", "doctors hate", "big pharma", "conspiracy", "cover up",
    "cover-up", "breaking!!!", "must watch", "gone viral", "click here",
    "limited time", "act now", "free money", "get rich", "earn daily",
    "double your money", "risk free", "no investment",
    # Roman Urdu
    "hairan kun", "hairan kar dene wali", "yaqeen nahi aayega",
    "yaqeen nahi ayega", "chhupa hua sach", "asal sach", "raaz khul gaya",
    "pol khul gayi", "dhamaka khabar", "bari khabar", "sensation",
    "muft paisa", "paisa hi paisa", "ghar baithe kamaen",
    "ghar baithe kamayen", "lakho kamaen", "lakhs kamaen",
    "har bemari ka ilaj", "shifa bakhsh", "karishma", "mojza",
    "sazish", "dhoka", "fraud khul gaya",
)

EMOTIONAL_WORDS = frozenset(
    "shocking outrage outrageous disgusting shameful terrible horrible "
    "amazing incredible unbelievable devastating heartbreaking furious "
    "angry fear scared terrified panic danger dangerous deadly warning "
    "alert betrayed traitor corrupt stupid idiot fool fools blind "
    "hairan afsos sharmnak khatarnak dar khauf ghussa naraz dukh "
    "pareshan hairat angez".split()
)

URGENCY_PHRASES = (
    "forward karen", "forward karein", "forward karo", "share karen",
    "share karein", "share karo", "sab ko bhejen", "sab ko bhejein",
    "har group mein", "har group me", "viral karen", "viral karo",
    "forward this", "share this", "share before", "before it is deleted",
    "before it's deleted", "before they delete", "send to everyone",
    "send to all", "spread this", "pass it on", "do not ignore",
    "don't ignore", "dont ignore", "urgent", "immediately share",
    "jaldi share", "foran share", "abhi share", "delete hone se pehle",
    "mita diya jayega", "rok diya jayega",
)

ATTRIBUTION_PHRASES = (
    "according to", "reported by", "said in a statement", "press release",
    "official statement", "spokesperson said", "told reporters",
    "data shows", "survey found", "study published", "researchers at",
    "ke mutabiq", "kay mutabiq", "ke bayan ke mutabiq", "tarjuman ne kaha",
    "tarjuman ka kehna hai", "report ke mutabiq", "data ke mutabiq",
    "official bayan", "press release ke mutabiq", "ne bataya ke",
    "ne kaha ke",
)

KNOWN_INSTITUTIONS = (
    "state bank", "sbp", "ministry of health", "ministry of education",
    "ministry of finance", "election commission", "supreme court",
    "high court", "punjab government", "sindh government",
    "khyber pakhtunkhwa government", "balochistan government",
    "pakistan meteorological department", "pmd", "ndma", "who",
    "world health organization", "unicef", "world bank", "imf",
    "pakistan bureau of statistics", "nadra", "fbr", "hec",
    "higher education commission", "police spokesperson", "district administration",
    "wazarat", "hukumat e punjab", "hukumat e sindh", "adalat",
    "mehkama", "mahkama",
)

UNVERIFIABLE_PHRASES = (
    "sources say", "inside sources", "anonymous source", "someone told me",
    "i heard that", "trust me", "believe me", "everyone knows",
    "it is said that", "rumour has it", "rumor has it",
    "zarae kehte hain", "zarae ka kehna hai", "kisi ne bataya",
    "suna hai ke", "log kehte hain", "khabar hai ke", "andar ki khabar",
)

_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
_URL_RE = re.compile(r"https?://[^\s)>\]]+|www\.[^\s)>\]]+", re.IGNORECASE)
_DOMAIN_RE = re.compile(r"(?:https?://|www\.)([a-z0-9.-]+\.[a-z]{2,})", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z][a-z']*[a-z]|[a-z]")
_NUMBER_RE = re.compile(r"\b\d[\d,]*\.?\d*\s*(%|percent|per cent|crore|lakh|million|billion|rupees|rs\.?|pkr)?\b", re.IGNORECASE)
_DATE_RE = re.compile(
    r"\b(\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{4}|january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec|monday|tuesday|wednesday|thursday|friday|saturday|sunday|peer|mangal|budh|jumerat|jumma|hafta|itwaar)\b",
    re.IGNORECASE,
)


def normalize(text: str) -> str:
    """Lowercase, fold light leetspeak, collapse whitespace/punctuation runs."""
    if not text:
        return ""
    t = text.lower().translate(_LEET)
    t = t.replace("’", "'").replace("“", '"').replace("”", '"')
    t = re.sub(r"[!?]{2,}", "!!", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    tokens = _TOKEN_RE.findall(normalize(text))
    tokens = [tok.strip("'") for tok in tokens if len(tok.strip("'")) > 1]
    if remove_stopwords:
        tokens = [tok for tok in tokens if tok not in STOPWORDS]
    return tokens


def detect_language(text: str) -> str:
    """Return 'english', 'roman_urdu' or 'mixed'."""
    raw = _TOKEN_RE.findall(normalize(text))
    if not raw:
        return "english"
    urdu_hits = sum(1 for tok in raw if tok in ROMAN_URDU_MARKERS or tok in ROMAN_URDU_STOPWORDS)
    english_hits = sum(1 for tok in raw if tok in ENGLISH_STOPWORDS)
    ratio_urdu = urdu_hits / len(raw)
    ratio_eng = english_hits / len(raw)
    if urdu_hits >= 2 and english_hits >= 2 and min(ratio_urdu, ratio_eng) > 0.05:
        return "mixed"
    if urdu_hits >= 2 and ratio_urdu >= ratio_eng:
        return "roman_urdu"
    if urdu_hits == 0:
        return "english"
    if ratio_urdu > 0.12:
        return "roman_urdu"
    return "english"


def extract_urls(text: str) -> list[str]:
    return _URL_RE.findall(text or "")


def extract_domains(text: str) -> list[str]:
    domains = []
    for match in _DOMAIN_RE.findall(text or ""):
        domain = match.lower().removeprefix("www.")
        if domain not in domains:
            domains.append(domain)
    return domains


def _phrase_hits(normalized: str, phrases: tuple[str, ...]) -> list[str]:
    return [p for p in phrases if p in normalized]


@dataclass
class TextFeatures:
    word_count: int = 0
    char_count: int = 0
    caps_ratio: float = 0.0
    exclamation_count: int = 0
    question_count: int = 0
    sensational_hits: list[str] = field(default_factory=list)
    emotional_word_count: int = 0
    urgency_hits: list[str] = field(default_factory=list)
    attribution_hits: list[str] = field(default_factory=list)
    institution_hits: list[str] = field(default_factory=list)
    unverifiable_hits: list[str] = field(default_factory=list)
    urls: list[str] = field(default_factory=list)
    domains: list[str] = field(default_factory=list)
    number_claims: list[str] = field(default_factory=list)
    date_claims: list[str] = field(default_factory=list)
    language: str = "english"
    avg_word_length: float = 0.0

    @property
    def has_attribution(self) -> bool:
        return bool(self.attribution_hits or self.institution_hits)

    @property
    def has_numbers(self) -> bool:
        return bool(self.number_claims)

    @property
    def has_dates(self) -> bool:
        return bool(self.date_claims)


def extract_features(text: str) -> TextFeatures:
    text = text or ""
    normalized = normalize(text)
    words = text.split()
    alpha = [c for c in text if c.isalpha()]
    caps = sum(1 for c in alpha if c.isupper())
    tokens = _TOKEN_RE.findall(normalized)
    return TextFeatures(
        word_count=len(words),
        char_count=len(text),
        caps_ratio=(caps / len(alpha)) if alpha else 0.0,
        exclamation_count=text.count("!"),
        question_count=text.count("?"),
        sensational_hits=_phrase_hits(normalized, SENSATIONAL_PHRASES),
        emotional_word_count=sum(1 for tok in tokens if tok in EMOTIONAL_WORDS),
        urgency_hits=_phrase_hits(normalized, URGENCY_PHRASES),
        attribution_hits=_phrase_hits(normalized, ATTRIBUTION_PHRASES),
        institution_hits=_phrase_hits(normalized, KNOWN_INSTITUTIONS),
        unverifiable_hits=_phrase_hits(normalized, UNVERIFIABLE_PHRASES),
        urls=extract_urls(text),
        domains=extract_domains(text),
        number_claims=[m.group(0).strip() for m in _NUMBER_RE.finditer(text) if m.group(0).strip()],
        date_claims=[m.group(0) for m in _DATE_RE.finditer(text)],
        language=detect_language(text),
        avg_word_length=(sum(len(w) for w in words) / len(words)) if words else 0.0,
    )
