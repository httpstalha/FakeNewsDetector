import pytest

from fake_news_detector.credibility import (
    DISCLAIMER, KNOWN_SOURCES, VERIFICATION_CHECKLIST, analyze,
    score_signals, source_reputation,
)
from fake_news_detector.text import extract_features

REAL_EN = ("According to the State Bank, exports rose by 12 percent in March, "
           "officials said in a statement.")
FAKE_EN = ("SHOCKING!!! Secret miracle cure exposed, forward this before it "
           "is deleted, share to everyone!!!")
REAL_RU = ("Wazarat e Sehat ke mutabiq Lahore mein teeka kari 85 feesad rahi, "
           "tarjuman ne kaha ke report jald aayegi.")
FAKE_RU = ("Hairan kun khabar!!! Muft paisa mil raha hai, ghar baithe kamaen, "
           "jaldi share karen har group mein!!!")


@pytest.mark.parametrize("text", [REAL_EN, REAL_RU])
def test_real_style_verdict(text):
    result = analyze(text)
    assert result.verdict == "likely_real"
    assert result.fake_probability <= 0.35


@pytest.mark.parametrize("text", [FAKE_EN, FAKE_RU])
def test_fake_style_verdict(text):
    result = analyze(text)
    assert result.verdict == "likely_fake"
    assert result.fake_probability >= 0.65


@pytest.mark.parametrize("text", [REAL_EN, FAKE_EN, REAL_RU, FAKE_RU,
                                  "Some news happened in the city today"])
def test_analysis_shape(text):
    result = analyze(text)
    assert result.verdict in ("likely_real", "uncertain", "likely_fake")
    assert 0.0 <= result.confidence <= 1.0
    assert 0.0 <= result.fake_probability <= 1.0
    assert result.reasons
    assert result.signals
    assert result.summary_roman_urdu
    assert result.share_advice
    assert result.checklist == VERIFICATION_CHECKLIST
    assert "not a fact-checker" in result.disclaimer


def test_disclaimer_mentions_not_fact_checker():
    assert "not a fact-checker" in DISCLAIMER
    assert "fact-checker nahi" in DISCLAIMER


def test_roman_urdu_summary_per_verdict():
    assert "tasdeeq" in analyze(FAKE_RU).summary_roman_urdu
    assert "source" in analyze(REAL_EN).summary_roman_urdu


def test_language_detected():
    assert analyze(REAL_RU).language in ("roman_urdu", "mixed")
    assert analyze(REAL_EN).language == "english"


def test_empty_text_raises():
    with pytest.raises(ValueError):
        analyze("   ")


@pytest.mark.parametrize("source,tier", [
    ("State Bank of Pakistan", "high"),
    ("sbp.org.pk", "high"),
    ("who.int", "high"),
    ("Unknown blog (sample)", "low"),
])
def test_source_reputation_lookup(source, tier):
    entry = source_reputation(source)
    assert entry is not None
    assert entry["tier"] == tier


def test_source_reputation_unknown():
    assert source_reputation("some random page") is None
    assert source_reputation(None) is None


def test_known_source_lowers_risk():
    plain = analyze("Prices changed in the city this month according to reports")
    trusted = analyze("Prices changed in the city this month according to reports",
                      source="State Bank of Pakistan")
    assert trusted.fake_probability < plain.fake_probability


def test_known_domain_in_text_signal():
    signals = score_signals(extract_features("Read more at https://sbp.org.pk/news today"))
    rep = [s for s in signals if s.name == "source_reputation"]
    assert rep and rep[0].score < 0


def test_unknown_domain_signal():
    signals = score_signals(extract_features("Read more at https://totally-real-news.example/x"))
    rep = [s for s in signals if s.name == "source_reputation"]
    assert rep and rep[0].score > 0


@pytest.mark.parametrize("text,signal_name,positive", [
    (FAKE_EN, "urgency_to_forward", True),
    (FAKE_EN, "sensational_language", True),
    (REAL_EN, "source_attribution", False),
    (FAKE_RU, "urgency_to_forward", True),
    (REAL_RU, "source_attribution", False),
])
def test_signal_directions(text, signal_name, positive):
    signals = {s.name: s for s in score_signals(extract_features(text))}
    assert (signals[signal_name].score > 0) is positive


def test_signal_scores_bounded():
    for text in (REAL_EN, FAKE_EN, REAL_RU, FAKE_RU):
        for signal in score_signals(extract_features(text), source="NADRA"):
            assert -1.0 <= signal.score <= 1.0


def test_known_sources_well_formed():
    assert len(KNOWN_SOURCES) >= 8
    for entry in KNOWN_SOURCES:
        assert entry["tier"] in ("high", "medium", "low")
        assert entry["name"] and entry["domain"] and entry["type"]


def test_checklist_roman_urdu():
    assert len(VERIFICATION_CHECKLIST) >= 5
    assert any("share" in item.lower() or "tasdeeq" in item.lower()
               for item in VERIFICATION_CHECKLIST)
