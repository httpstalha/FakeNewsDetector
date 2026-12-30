import pytest

from fake_news_detector.text import (
    detect_language, extract_domains, extract_features, extract_urls,
    normalize, tokenize,
)


@pytest.mark.parametrize("raw,expected", [
    ("HELLO World", "hello world"),
    ("  Multiple   spaces  ", "multiple spaces"),
    ("", ""),
    ("SH0CKING N3WS", "shocking news"),
    ("Wow!!!! Really????", "wow!! really!!"),
])
def test_normalize(raw, expected):
    assert normalize(raw) == expected


@pytest.mark.parametrize("text,expected_contains", [
    ("The State Bank raised rates", ["state", "bank", "raised", "rates"]),
    ("Lahore mein barish hui aur log khush hue", ["lahore", "barish", "log", "khush"]),
    ("Share karen sab ko", ["share"]),
])
def test_tokenize_removes_stopwords(text, expected_contains):
    tokens = tokenize(text)
    for word in expected_contains:
        assert word in tokens


def test_tokenize_keep_stopwords():
    assert "the" in tokenize("the bank", remove_stopwords=False)


def test_tokenize_empty():
    assert tokenize("") == []
    assert tokenize("123 !!!") == []


@pytest.mark.parametrize("text,language", [
    ("According to the ministry, prices rose in the city during the month", "english"),
    ("The committee said the report will be published on Tuesday", "english"),
    ("Hukumat ke mutabiq shehar mein mehngai kam hui hai aur log khush hain", "roman_urdu"),
    ("Yeh khabar bohat hairan kun hai, sab ko share karen", "roman_urdu"),
    ("State Bank ke mutabiq exports mein izafa hua hai, officials said in a statement to reporters", "mixed"),
])
def test_detect_language(text, language):
    assert detect_language(text) == language


@pytest.mark.parametrize("text,urls", [
    ("see https://sbp.org.pk/news for details", ["https://sbp.org.pk/news"]),
    ("visit www.example.pk and https://who.int/page", ["www.example.pk", "https://who.int/page"]),
    ("no links here", []),
])
def test_extract_urls(text, urls):
    assert extract_urls(text) == urls


@pytest.mark.parametrize("text,domains", [
    ("https://www.sbp.org.pk/news", ["sbp.org.pk"]),
    ("https://who.int/a and www.who.int/b", ["who.int"]),
    ("plain text", []),
])
def test_extract_domains(text, domains):
    assert extract_domains(text) == domains


@pytest.mark.parametrize("phrase", [
    "SHOCKING secret revealed", "you won't believe this", "miracle cure found",
    "hairan kun khabar", "raaz khul gaya", "muft paisa mil raha hai",
    "ghar baithe kamaen", "har bemari ka ilaj",
])
def test_sensational_hits(phrase):
    assert extract_features(phrase).sensational_hits


@pytest.mark.parametrize("phrase", [
    "forward karen sab ko", "share karen har group mein", "viral karen",
    "forward this before it is deleted", "send to everyone now",
    "delete hone se pehle share karen", "jaldi share karen",
])
def test_urgency_hits(phrase):
    assert extract_features(phrase).urgency_hits


@pytest.mark.parametrize("phrase", [
    "According to the State Bank, rates changed",
    "Ministry of Health said in a statement",
    "Wazarat e Sehat ke mutabiq report aayi",
    "tarjuman ne kaha ke jaiza hoga",
])
def test_attribution(phrase):
    assert extract_features(phrase).has_attribution


@pytest.mark.parametrize("phrase", [
    "sources say something big is coming",
    "zarae kehte hain ke sab badal jayega",
    "suna hai ke school band honge",
    "andar ki khabar hai yeh",
])
def test_unverifiable(phrase):
    assert extract_features(phrase).unverifiable_hits


def test_caps_ratio_and_punctuation():
    f = extract_features("BREAKING NEWS!!! REALLY???")
    assert f.caps_ratio > 0.8
    assert f.exclamation_count == 3
    assert f.question_count == 3


def test_calm_text_features():
    f = extract_features("The committee met on Tuesday to review the annual report.")
    assert f.caps_ratio < 0.1
    assert f.exclamation_count == 0
    assert not f.sensational_hits
    assert not f.urgency_hits
    assert f.word_count == 10


def test_numbers_and_dates():
    f = extract_features("Exports rose 12 percent in March 2025, reaching 4500 units.")
    assert f.has_numbers
    assert f.has_dates


def test_emotional_words_counted():
    f = extract_features("This shocking and dangerous warning caused panic")
    assert f.emotional_word_count >= 3


def test_empty_features():
    f = extract_features("")
    assert f.word_count == 0
    assert f.caps_ratio == 0.0
    assert f.language == "english"
