import pytest

from fake_news_detector.dataset import generate_corpus, train_test_split
from fake_news_detector.model import (
    FakeNewsModel, MultinomialNaiveBayes, TfidfVectorizer, compute_metrics,
    cross_validate, evaluate_held_out, get_default_model,
)


def test_corpus_size_and_balance():
    corpus = generate_corpus()
    assert len(corpus) >= 160
    assert sum(s.label for s in corpus) == len(corpus) // 2


def test_corpus_both_languages_both_classes():
    corpus = generate_corpus()
    for label in (0, 1):
        languages = {s.language for s in corpus if s.label == label}
        assert languages == {"english", "roman_urdu"}


def test_corpus_deterministic():
    a = [s.text for s in generate_corpus(seed=42)]
    b = [s.text for s in generate_corpus(seed=42)]
    assert a == b


def test_corpus_seed_changes_output():
    a = [s.text for s in generate_corpus(seed=1)]
    b = [s.text for s in generate_corpus(seed=2)]
    assert a != b


@pytest.mark.parametrize("n", [20, 50, 100, 101])
def test_corpus_sizes(n):
    corpus = generate_corpus(n_per_class=n)
    assert len(corpus) == 2 * n


def test_split_stratified_and_deterministic():
    corpus = generate_corpus()
    train1, test1 = train_test_split(corpus)
    train2, test2 = train_test_split(corpus)
    assert [s.text for s in test1] == [s.text for s in test2]
    assert len(train1) + len(test1) == len(corpus)
    assert sum(s.label for s in test1) == len(test1) // 2
    assert not {s.text for s in train1} & {s.text for s in test1}


def test_split_bad_ratio():
    with pytest.raises(ValueError):
        train_test_split(generate_corpus(), test_ratio=1.5)


def test_tfidf_vocabulary_and_idf():
    vec = TfidfVectorizer().fit(["bank rates rose", "bank shares fell", "rain in lahore"])
    assert "bank" in vec.vocabulary_
    assert vec.idf_["rain"] > vec.idf_["bank"]  # rarer term, higher idf


def test_tfidf_transform_normalized():
    vec = TfidfVectorizer().fit(["bank rates rose today", "rain fell in lahore"])
    out = vec.transform_one("bank rates")
    assert out
    assert sum(v * v for v in out.values()) == pytest.approx(1.0, abs=1e-6)


def test_tfidf_unknown_text_empty():
    vec = TfidfVectorizer().fit(["bank rates rose"])
    assert vec.transform_one("zzzqqq unknownword") == {}


def test_tfidf_max_features():
    vec = TfidfVectorizer(max_features=3).fit(
        ["alpha beta gamma delta epsilon", "alpha beta gamma"])
    assert len(vec.vocabulary_) == 3


def test_naive_bayes_learns_simple_classes():
    vec = TfidfVectorizer()
    texts = ["official report data statement", "official data report published",
             "shocking secret miracle forward", "secret shocking viral forward"]
    vectors = vec.fit_transform(texts)
    nb = MultinomialNaiveBayes().fit(vectors, [0, 0, 1, 1])
    assert nb.predict_one(vec.transform_one("official report")) == 0
    assert nb.predict_one(vec.transform_one("shocking secret")) == 1
    proba = nb.predict_proba_one(vec.transform_one("official report"))
    assert sum(proba.values()) == pytest.approx(1.0)


def test_naive_bayes_bad_input():
    with pytest.raises(ValueError):
        MultinomialNaiveBayes().fit([], [])


@pytest.fixture(scope="module")
def model():
    corpus = generate_corpus()
    train, _ = train_test_split(corpus)
    return FakeNewsModel().fit(train)


@pytest.mark.parametrize("text", [
    "According to the State Bank, exports rose by 12 percent in March, officials said in a statement.",
    "The Ministry of Health reported 350 cases in Lahore during June, according to data released on Tuesday.",
    "Wazarat e Sehat ke mutabiq Lahore mein teeka kari 85 feesad rahi, tarjuman ne kaha ke report aayegi.",
])
def test_model_real_style_low_probability(model, text):
    assert model.predict_proba(text) < 0.5
    assert model.predict(text) == 0


@pytest.mark.parametrize("text", [
    "SHOCKING!!! Secret miracle cure exposed, forward this before it is deleted, share to everyone!!!",
    "Hairan kun khabar!!! Muft paisa, ghar baithe kamaen, jaldi share karen har group mein!!!",
    "You won't believe this hidden truth, doctors hate this secret, act now!!!",
])
def test_model_fake_style_high_probability(model, text):
    assert model.predict_proba(text) > 0.5
    assert model.predict(text) == 1


def test_model_probability_range(model):
    for text in ["hello world", "", "bank", "share karen"]:
        assert 0.0 <= model.predict_proba(text) <= 1.0


def test_top_tokens(model):
    tokens = model.top_tokens("SHOCKING secret miracle forward share")
    assert tokens
    assert all("token" in t and "contribution" in t for t in tokens)
    assert len(tokens) <= 5


def test_compute_metrics_known_values():
    m = compute_metrics([0, 0, 1, 1], [0, 1, 1, 1])
    assert m["accuracy"] == 0.75
    assert m["confusion_matrix"] == {"tp": 2, "tn": 1, "fp": 1, "fn": 0}
    assert m["recall"] == 1.0
    assert m["precision"] == pytest.approx(2 / 3, abs=1e-3)


def test_compute_metrics_bad_input():
    with pytest.raises(ValueError):
        compute_metrics([], [])


def test_held_out_evaluation_passes_threshold():
    metrics = evaluate_held_out()
    assert metrics["accuracy"] >= 0.80
    assert metrics["train_size"] + metrics["test_size"] >= 160
    assert metrics["vocabulary_size"] > 50


def test_cross_validation():
    result = cross_validate(folds=5)
    assert result["folds"] == 5
    assert len(result["fold_accuracies"]) == 5
    assert result["mean_accuracy"] >= 0.80


def test_default_model_cached():
    assert get_default_model() is get_default_model()
