"""Offline evaluation: train on train split, score held-out test split.

Synthetic corpus only — this measures style-classification on generated
data, not real-world fact-checking accuracy.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from fake_news_detector.credibility import analyze  # noqa: E402
from fake_news_detector.dataset import generate_corpus, train_test_split  # noqa: E402
from fake_news_detector.model import FakeNewsModel, compute_metrics, cross_validate  # noqa: E402

THRESHOLD = 0.80
EXAMPLES = [
    "According to the State Bank, exports rose by 12 percent in March, officials said in a statement.",
    "SHOCKING!!! Secret miracle cure exposed, forward this before it is deleted!!!",
    "Wazarat e Sehat ke mutabiq Lahore mein teeka kari 85 feesad rahi, tarjuman ne kaha ke report aayegi.",
    "Hairan kun khabar!!! Muft paisa, ghar baithe kamaen, jaldi share karen har group mein!!!",
]


def main() -> int:
    corpus = generate_corpus()
    train, test = train_test_split(corpus)
    model = FakeNewsModel().fit(train)
    metrics = compute_metrics([s.label for s in test],
                              [model.predict(s.text) for s in test])
    print(f"Corpus: {len(corpus)} samples (train {len(train)}, test {len(test)})")
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1:        {metrics['f1']:.4f}")
    print(f"Confusion: {metrics['confusion_matrix']}")
    cv = cross_validate()
    print(f"Cross-validation mean accuracy ({cv['folds']} folds): {cv['mean_accuracy']:.4f}")
    print("\nExample verdicts:")
    for text in EXAMPLES:
        result = analyze(text, model=model)
        print(f"  [{result.verdict} p_fake={result.fake_probability:.2f}] {text[:80]}")
        print(f"      {result.summary_roman_urdu}")
    if metrics["accuracy"] < THRESHOLD:
        print(f"\nFAIL: accuracy {metrics['accuracy']:.4f} below threshold {THRESHOLD}")
        return 1
    print("\nPASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
