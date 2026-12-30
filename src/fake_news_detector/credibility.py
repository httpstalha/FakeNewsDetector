"""Rule-based credibility signals combined with the ML probability.

This is a risk indicator, NOT a fact-checker. It never verifies whether a
claim is true; it flags style signals that correlate with viral false
forwards and tells the user what to check before sharing.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .model import FakeNewsModel, get_default_model
from .text import TextFeatures, extract_features

DISCLAIMER = (
    "This tool is not a fact-checker. It estimates sharing risk from writing "
    "style and credibility signals only and cannot verify whether a claim is "
    "true. Always confirm with trusted sources before sharing. / Yeh tool "
    "fact-checker nahi hai; share karne se pehle kisi mustanad source se "
    "tasdeeq zaroor karen."
)

# Sample reputation list (generic/institutional examples, clearly sample data).
KNOWN_SOURCES: list[dict] = [
    {"name": "State Bank of Pakistan", "type": "institution", "tier": "high", "domain": "sbp.org.pk"},
    {"name": "Pakistan Meteorological Department", "type": "institution", "tier": "high", "domain": "pmd.gov.pk"},
    {"name": "Election Commission of Pakistan", "type": "institution", "tier": "high", "domain": "ecp.gov.pk"},
    {"name": "Ministry of Health", "type": "government", "tier": "high", "domain": "nhsrc.gov.pk"},
    {"name": "NADRA", "type": "institution", "tier": "high", "domain": "nadra.gov.pk"},
    {"name": "World Health Organization", "type": "international", "tier": "high", "domain": "who.int"},
    {"name": "Established national newspaper (sample)", "type": "news", "tier": "medium", "domain": "example-news.pk"},
    {"name": "Regional news channel (sample)", "type": "news", "tier": "medium", "domain": "example-channel.pk"},
    {"name": "Unknown blog (sample)", "type": "blog", "tier": "low", "domain": "unknown-blog.example"},
    {"name": "Anonymous social page (sample)", "type": "social", "tier": "low", "domain": "anonymous-page.example"},
]

VERIFICATION_CHECKLIST = [
    "Source check karen: khabar kis idaray ya akhbar se aayi hai? Naam likha hai ya sirf 'zarae kehte hain'?",
    "Headline ko Google par search karen — kya koi mustanad akhbar ya idara yehi khabar de raha hai?",
    "Tareekh check karen: kahin purani khabar ya purani tasveer dobara to nahi ghoom rahi?",
    "Numbers aur jagah ki tafseel dekhen: asal khabar mein aam tor par specific number, jagah aur waqt hota hai.",
    "Jazbaat par gaur karen: agar message ghussa, dar ya jaldi forward karne par majboor kare, ruk kar tasdeeq karen.",
    "Link ka domain check karen: asal idaray ki website se milta hai ya milta-julta nakli naam hai?",
]


@dataclass
class Signal:
    name: str
    score: float  # -1 (looks credible) .. +1 (looks fake-style)
    detail: str


@dataclass
class Analysis:
    verdict: str  # likely_real | uncertain | likely_fake
    confidence: float
    fake_probability: float
    model_probability: float
    signal_score: float
    language: str
    reasons: list[str] = field(default_factory=list)
    signals: list[Signal] = field(default_factory=list)
    top_tokens: list[dict] = field(default_factory=list)
    summary_roman_urdu: str = ""
    checklist: list[str] = field(default_factory=lambda: list(VERIFICATION_CHECKLIST))
    share_advice: str = ""
    disclaimer: str = DISCLAIMER


def source_reputation(source: str | None) -> dict | None:
    if not source:
        return None
    needle = source.strip().lower()
    for entry in KNOWN_SOURCES:
        if needle in entry["name"].lower() or needle == entry["domain"]:
            return entry
    return None


def score_signals(features: TextFeatures, source: str | None = None) -> list[Signal]:
    signals: list[Signal] = []

    if features.has_attribution:
        signals.append(Signal("source_attribution", -0.8,
                              f"Named source/attribution found: {', '.join((features.attribution_hits + features.institution_hits)[:3])}"))
    else:
        signals.append(Signal("source_attribution", 0.7,
                              "No named source or attribution ('according to' / 'ke mutabiq' missing)"))

    if features.sensational_hits:
        signals.append(Signal("sensational_language", min(1.0, 0.4 + 0.2 * len(features.sensational_hits)),
                              f"Sensational/clickbait phrases: {', '.join(features.sensational_hits[:3])}"))
    else:
        signals.append(Signal("sensational_language", -0.3, "No sensational or clickbait phrases"))

    if features.urgency_hits:
        signals.append(Signal("urgency_to_forward", 1.0,
                              f"Pressure to forward/share: {', '.join(features.urgency_hits[:3])}"))
    else:
        signals.append(Signal("urgency_to_forward", -0.2, "No pressure to forward or share"))

    punctuation = features.exclamation_count + features.question_count
    if features.caps_ratio > 0.35 or punctuation >= 3:
        signals.append(Signal("caps_punctuation", 0.8,
                              f"Heavy caps/punctuation (caps ratio {features.caps_ratio:.2f}, !/? count {punctuation})"))
    elif features.caps_ratio > 0.15 or punctuation >= 1:
        signals.append(Signal("caps_punctuation", 0.2,
                              f"Some caps/punctuation emphasis (caps ratio {features.caps_ratio:.2f})"))
    else:
        signals.append(Signal("caps_punctuation", -0.3, "Normal capitalization and punctuation"))

    if features.emotional_word_count >= 2:
        signals.append(Signal("emotional_load", 0.7,
                              f"{features.emotional_word_count} emotional/alarm words"))
    elif features.emotional_word_count == 1:
        signals.append(Signal("emotional_load", 0.2, "One emotional/alarm word"))
    else:
        signals.append(Signal("emotional_load", -0.2, "Measured, non-emotional language"))

    if features.unverifiable_hits:
        signals.append(Signal("unverifiable_claims", 0.8,
                              f"Unverifiable sourcing: {', '.join(features.unverifiable_hits[:3])}"))
    elif features.has_numbers or features.has_dates:
        signals.append(Signal("unverifiable_claims", -0.4,
                              "Specific numbers/dates that can be checked"))
    else:
        signals.append(Signal("unverifiable_claims", 0.3,
                              "No specific numbers or dates to verify"))

    reputation = source_reputation(source)
    if reputation:
        tier_score = {"high": -0.9, "medium": -0.3, "low": 0.8}[reputation["tier"]]
        signals.append(Signal("source_reputation", tier_score,
                              f"Source '{reputation['name']}' is in the sample list with {reputation['tier']} reputation"))
    elif source:
        signals.append(Signal("source_reputation", 0.3,
                              f"Source '{source}' is not in the known-source sample list"))
    elif features.domains:
        known = [d for d in features.domains
                 if any(d == e["domain"] or d.endswith("." + e["domain"]) for e in KNOWN_SOURCES)]
        if known:
            signals.append(Signal("source_reputation", -0.7,
                                  f"Link domain matches a known source: {known[0]}"))
        else:
            signals.append(Signal("source_reputation", 0.4,
                                  f"Link domain not in known-source list: {features.domains[0]}"))
    return signals


def _verdict(probability: float) -> str:
    if probability >= 0.65:
        return "likely_fake"
    if probability <= 0.35:
        return "likely_real"
    return "uncertain"


_SUMMARIES = {
    "likely_fake": "Yeh message jhooti/viral forward wali alamat rakhta hai — share karne se pehle ruken aur mustanad source se tasdeeq karen.",
    "uncertain": "Is khabar ki alamat mili-juli hain — yaqeen nahi hai, share karne se pehle source aur tareekh lazmi check karen.",
    "likely_real": "Yeh khabar mustanad andaz mein likhi lagti hai, lekin phir bhi share karne se pehle asal source par ek nazar daal len.",
}
_ADVICE = {
    "likely_fake": "Share na karen jab tak tasdeeq na ho jaye. Ghalat khabar aage bhejna nuqsan deh ho sakta hai.",
    "uncertain": "Abhi share na karen; pehle checklist se tasdeeq karen, phir faisla karen.",
    "likely_real": "Share karna nisbatun mehfooz lagta hai, lekin asal source ka link saath bhejna behtar hai.",
}


def analyze(text: str, source: str | None = None,
            model: FakeNewsModel | None = None) -> Analysis:
    if not text or not text.strip():
        raise ValueError("text must not be empty")
    model = model or get_default_model()
    features = extract_features(text)
    signals = score_signals(features, source=source)
    signal_score = sum(s.score for s in signals) / len(signals) if signals else 0.0
    # Map signal score (-1..1) to a probability-like value.
    signal_probability = (signal_score + 1) / 2
    model_probability = model.predict_proba(text)
    combined = 0.55 * model_probability + 0.45 * signal_probability
    combined = min(0.99, max(0.01, combined))
    verdict = _verdict(combined)
    confidence = combined if verdict == "likely_fake" else (
        1 - combined if verdict == "likely_real" else 1 - abs(combined - 0.5) * 2)
    reasons = [s.detail for s in sorted(signals, key=lambda s: abs(s.score), reverse=True)]
    return Analysis(
        verdict=verdict,
        confidence=round(confidence, 4),
        fake_probability=round(combined, 4),
        model_probability=round(model_probability, 4),
        signal_score=round(signal_score, 4),
        language=features.language,
        reasons=reasons,
        signals=signals,
        top_tokens=model.top_tokens(text),
        summary_roman_urdu=_SUMMARIES[verdict],
        share_advice=_ADVICE[verdict],
    )
