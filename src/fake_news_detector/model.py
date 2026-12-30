"""TF-IDF vectorizer and Multinomial Naive Bayes, from scratch (stdlib only)."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from .dataset import Sample, generate_corpus, train_test_split
from .text import tokenize


class TfidfVectorizer:
    def __init__(self, max_features: int = 2000, min_df: int = 1):
        self.max_features = max_features
        self.min_df = min_df
        self.vocabulary_: dict[str, int] = {}
        self.idf_: dict[str, float] = {}

    def fit(self, texts: list[str]) -> "TfidfVectorizer":
        df: Counter[str] = Counter()
        for text in texts:
            df.update(set(tokenize(text)))
        terms = [t for t, c in df.items() if c >= self.min_df]
        terms.sort(key=lambda t: (-df[t], t))
        terms = terms[: self.max_features]
        self.vocabulary_ = {t: i for i, t in enumerate(sorted(terms))}
        n = max(len(texts), 1)
        self.idf_ = {t: math.log((1 + n) / (1 + df[t])) + 1.0 for t in self.vocabulary_}
        return self

    def transform_one(self, text: str) -> dict[str, float]:
        counts = Counter(t for t in tokenize(text) if t in self.vocabulary_)
        if not counts:
            return {}
        vec = {t: (1 + math.log(c)) * self.idf_[t] for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def transform(self, texts: list[str]) -> list[dict[str, float]]:
        return [self.transform_one(t) for t in texts]

    def fit_transform(self, texts: list[str]) -> list[dict[str, float]]:
        return self.fit(texts).transform(texts)


class MultinomialNaiveBayes:
    """Labels 0 (real-style) and 1 (fake-style), Laplace smoothing."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.class_log_prior_: dict[int, float] = {}
        self.feature_log_prob_: dict[int, dict[str, float]] = {}
        self.vocabulary_: set[str] = set()
        self.classes_: list[int] = [0, 1]

    def fit(self, vectors: list[dict[str, float]], labels: list[int]) -> "MultinomialNaiveBayes":
        if len(vectors) != len(labels) or not vectors:
            raise ValueError("vectors and labels must be non-empty and equal length")
        self.classes_ = sorted(set(labels))
        self.vocabulary_ = set()
        for vec in vectors:
            self.vocabulary_.update(vec)
        vocab_size = max(len(self.vocabulary_), 1)
        class_counts = Counter(labels)
        total = len(labels)
        self.class_log_prior_ = {c: math.log(class_counts[c] / total) for c in self.classes_}
        sums: dict[int, dict[str, float]] = {c: defaultdict(float) for c in self.classes_}
        totals: dict[int, float] = defaultdict(float)
        for vec, label in zip(vectors, labels):
            for term, value in vec.items():
                sums[label][term] += value
                totals[label] += value
        self.feature_log_prob_ = {}
        for c in self.classes_:
            denom = totals[c] + self.alpha * vocab_size
            self.feature_log_prob_[c] = {
                t: math.log((sums[c].get(t, 0.0) + self.alpha) / denom)
                for t in self.vocabulary_
            }
        return self

    def _log_scores(self, vector: dict[str, float]) -> dict[int, float]:
        scores = {}
        for c in self.classes_:
            score = self.class_log_prior_[c]
            probs = self.feature_log_prob_[c]
            for term, value in vector.items():
                if term in probs:
                    score += value * probs[term]
            scores[c] = score
        return scores

    def predict_proba_one(self, vector: dict[str, float]) -> dict[int, float]:
        scores = self._log_scores(vector)
        peak = max(scores.values())
        exps = {c: math.exp(s - peak) for c, s in scores.items()}
        total = sum(exps.values()) or 1.0
        return {c: v / total for c, v in exps.items()}

    def predict_one(self, vector: dict[str, float]) -> int:
        proba = self.predict_proba_one(vector)
        return max(proba, key=lambda c: proba[c])


class FakeNewsModel:
    """TF-IDF + Naive Bayes pipeline over raw text."""

    def __init__(self, alpha: float = 1.0, max_features: int = 2000):
        self.vectorizer = TfidfVectorizer(max_features=max_features)
        self.classifier = MultinomialNaiveBayes(alpha=alpha)
        self.trained_on = 0

    def fit(self, samples: list[Sample]) -> "FakeNewsModel":
        texts = [s.text for s in samples]
        labels = [s.label for s in samples]
        vectors = self.vectorizer.fit_transform(texts)
        self.classifier.fit(vectors, labels)
        self.trained_on = len(samples)
        return self

    def predict_proba(self, text: str) -> float:
        """Probability that the text is fake-style (label 1)."""
        vector = self.vectorizer.transform_one(text)
        return self.classifier.predict_proba_one(vector).get(1, 0.5)

    def predict(self, text: str) -> int:
        return 1 if self.predict_proba(text) >= 0.5 else 0

    def top_tokens(self, text: str, limit: int = 5) -> list[dict]:
        """Tokens pushing the verdict most toward fake / real."""
        vector = self.vectorizer.transform_one(text)
        fake_lp = self.classifier.feature_log_prob_.get(1, {})
        real_lp = self.classifier.feature_log_prob_.get(0, {})
        contributions = []
        for term, value in vector.items():
            if term in fake_lp and term in real_lp:
                contributions.append({
                    "token": term,
                    "contribution": round(value * (fake_lp[term] - real_lp[term]), 4),
                })
        contributions.sort(key=lambda d: abs(d["contribution"]), reverse=True)
        return contributions[:limit]


def compute_metrics(y_true: list[int], y_pred: list[int]) -> dict:
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty and equal length")
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    accuracy = (tp + tn) / len(y_true)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "accuracy": round(accuracy, 4), "precision": round(precision, 4),
        "recall": round(recall, 4), "f1": round(f1, 4),
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "support": len(y_true),
    }


def evaluate_held_out(seed: int = 42, n_per_class: int = 100) -> dict:
    corpus = generate_corpus(n_per_class=n_per_class, seed=seed)
    train, test = train_test_split(corpus, seed=seed)
    model = FakeNewsModel().fit(train)
    y_true = [s.label for s in test]
    y_pred = [model.predict(s.text) for s in test]
    metrics = compute_metrics(y_true, y_pred)
    metrics.update({"train_size": len(train), "test_size": len(test),
                    "vocabulary_size": len(model.vectorizer.vocabulary_)})
    return metrics


def cross_validate(folds: int = 5, seed: int = 42, n_per_class: int = 100) -> dict:
    if folds < 2:
        raise ValueError("folds must be at least 2")
    corpus = generate_corpus(n_per_class=n_per_class, seed=seed)
    # Deterministic stratified folds.
    import random
    rng = random.Random(seed)
    groups = []
    for label in (0, 1):
        group = [s for s in corpus if s.label == label]
        rng.shuffle(group)
        groups.append(group)
    accuracies = []
    for fold in range(folds):
        test, train = [], []
        for group in groups:
            for i, sample in enumerate(group):
                (test if i % folds == fold else train).append(sample)
        model = FakeNewsModel().fit(train)
        metrics = compute_metrics([s.label for s in test],
                                  [model.predict(s.text) for s in test])
        accuracies.append(metrics["accuracy"])
    return {"folds": folds, "fold_accuracies": accuracies,
            "mean_accuracy": round(sum(accuracies) / len(accuracies), 4)}


_CACHED_MODEL: FakeNewsModel | None = None


def get_default_model() -> FakeNewsModel:
    global _CACHED_MODEL
    if _CACHED_MODEL is None:
        corpus = generate_corpus()
        train, _ = train_test_split(corpus)
        _CACHED_MODEL = FakeNewsModel().fit(train)
    return _CACHED_MODEL
