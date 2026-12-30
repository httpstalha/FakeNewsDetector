# FakeNewsDetector

[![CI](https://github.com/httpstalha/FakeNewsDetector/actions/workflows/ci.yml/badge.svg)](https://github.com/httpstalha/FakeNewsDetector/actions/workflows/ci.yml)

Fake news and viral forward risk checker for English and Roman Urdu headlines, articles and WhatsApp forwards in Pakistan.

> **Disclaimer:** This tool is **not a fact-checker**. It estimates sharing risk from writing style and credibility signals only, and it cannot verify whether a claim is true. Always confirm with trusted sources before sharing. Yeh tool fact-checker nahi hai; share karne se pehle kisi mustanad source se tasdeeq zaroor karen.

## Problem

False forwards spread on WhatsApp and social media long before anyone verifies them. They usually share a recognizable style: sensational claims, emotional language, pressure to forward immediately, and no named source. Genuine reporting looks different: a named institution, measured language, specific numbers and places, and clear attribution such as "according to" or "ke mutabiq".

FakeNewsDetector reads a headline, article or forward in English, Roman Urdu, or a mix of both, and returns a risk verdict (`likely_real`, `uncertain`, or `likely_fake`) with confidence, human-readable reasons, a Roman Urdu summary, share-risk advice, and a "share karne se pehle" verification checklist.

## Features

- **Bilingual text processing** — normalization, tokenization, English and Roman Urdu stopwords, language detection (`english` / `roman_urdu` / `mixed`).
- **Style features** — caps ratio, exclamation/question load, sensational and clickbait phrases, emotional words, urgency-to-forward phrases ("forward karen", "share karen", "delete hone se pehle"), URL/domain extraction, number and date claim detection, source attribution and named-institution detection.
- **Machine learning from scratch** — a TF-IDF vectorizer and a Multinomial Naive Bayes classifier implemented in pure Python standard library (no scikit-learn or NumPy), with top contributing tokens as an explanation.
- **Credibility signals** — rule-based scoring for source attribution, sensational language, urgency to forward, caps/punctuation, emotional load, unverifiable claims, and known-source reputation, combined with the model probability into verdict bands.
- **Synthetic training corpus** — a deterministic, balanced, template-generated corpus in English and Roman Urdu (real-style vs fake-style). No real news is copied.
- **Three interfaces** — FastAPI service, Streamlit UI, and a command line tool with single, batch CSV, metrics and demo modes.
- **Roman Urdu output** — every verdict includes a Roman Urdu summary, share advice, and a verification checklist.

## How it works

1. **Text layer** (`text.py`) normalizes and tokenizes the input and extracts style features and language.
2. **Model layer** (`model.py`) converts text to TF-IDF vectors and classifies it with Multinomial Naive Bayes trained on the synthetic corpus, returning a fake-style probability and the tokens that pushed the verdict.
3. **Credibility layer** (`credibility.py`) scores rule-based signals, blends them with the model probability (55% model, 45% signals), and maps the result to a verdict band with reasons, a Roman Urdu summary, a checklist, and share advice.

## Quickstart

```bash
git clone https://github.com/httpstalha/FakeNewsDetector.git
cd FakeNewsDetector
pip install -r requirements.txt
```

### Command line

```bash
PYTHONPATH=src python -m fake_news_detector.cli analyze "SHOCKING!!! Secret miracle cure, forward this before it is deleted!!!"
PYTHONPATH=src python -m fake_news_detector.cli analyze --source sbp.org.pk "According to the State Bank, exports rose by 12 percent, officials said in a statement."
PYTHONPATH=src python -m fake_news_detector.cli batch data/sample_articles.csv results.csv
PYTHONPATH=src python -m fake_news_detector.cli metrics
PYTHONPATH=src python -m fake_news_detector.cli demo
```

Installing the package (`pip install .`) also provides a `fake-news-detector` console command.

### API

```bash
PYTHONPATH=src uvicorn fake_news_detector.api:app --reload
```

Then open `http://127.0.0.1:8000/docs` for interactive API documentation.

### Streamlit UI

```bash
PYTHONPATH=src streamlit run app.py
```

### Docker

```bash
docker compose up --build
```

The API is then available at `http://127.0.0.1:8000`.

## API endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/health` | Service status, version and disclaimer |
| POST | `/analyze` | Analyze one text, with an optional source |
| POST | `/analyze/batch` | Analyze a list of texts |
| GET | `/model/metrics` | Held-out evaluation metrics on the synthetic corpus |
| GET | `/sources` | Known-source sample list with reputation tiers |

## Example

Request:

```bash
curl -X POST http://127.0.0.1:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "Hairan kun khabar!!! Muft paisa mil raha hai, ghar baithe kamaen, jaldi share karen har group mein!!!"}'
```

Response (trimmed):

```json
{
  "verdict": "likely_fake",
  "confidence": 0.91,
  "fake_probability": 0.91,
  "model_probability": 0.99,
  "signal_score": 0.68,
  "language": "roman_urdu",
  "reasons": [
    "Pressure to forward/share: share karen, jaldi share",
    "Sensational/clickbait phrases: hairan kun, muft paisa, ghar baithe kamaen",
    "No named source or attribution ('according to' / 'ke mutabiq' missing)"
  ],
  "summary_roman_urdu": "Yeh message jhooti/viral forward wali alamat rakhta hai — share karne se pehle ruken aur mustanad source se tasdeeq karen.",
  "share_advice": "Share na karen jab tak tasdeeq na ho jaye. Ghalat khabar aage bhejna nuqsan deh ho sakta hai.",
  "disclaimer": "This tool is not a fact-checker. ..."
}
```

## Project structure

```text
FakeNewsDetector/
├── app.py                        # Streamlit UI
├── data/
│   ├── sample_articles.csv       # Synthetic labeled examples
│   └── sample_sources.csv        # Sample source reputation list
├── eval/
│   └── run_eval.py               # Held-out evaluation with pass threshold
├── scripts/
│   └── check_data.py             # Validates the sample CSV files
├── src/fake_news_detector/
│   ├── text.py                   # Normalization, features, language detection
│   ├── dataset.py                # Deterministic synthetic corpus
│   ├── model.py                  # TF-IDF + Naive Bayes from scratch
│   ├── credibility.py            # Signals, verdicts, checklist
│   ├── schemas.py                # Pydantic request/response models
│   ├── api.py                    # FastAPI app
│   └── cli.py                    # Command line interface
└── tests/                        # Pytest suite
```

## Testing and evaluation

```bash
python -m pytest -q
python eval/run_eval.py
python scripts/check_data.py
```

The evaluation trains on a train split of the synthetic corpus and scores a held-out test split, printing accuracy, precision, recall, F1 and the confusion matrix. It exits non-zero if accuracy falls below the threshold. These numbers measure style classification on generated data, not real-world fact-checking performance.

## Limitations and disclaimer

- **Not a fact-checker.** The tool judges writing style and credibility signals, never the truth of a claim. A well-written false story can score as low risk, and a poorly written true story can score as high risk.
- **Synthetic training data.** The model is trained on template-generated examples, so its metrics do not transfer directly to real news. Training on a properly labeled, licensed real corpus is the natural next step.
- **Sample source list.** The known-source list contains generic and institutional examples for demonstration; treat it as sample data and extend it with sources you trust.
- **Language scope.** English and Roman Urdu are supported. Urdu script, images, videos and audio forwards are out of scope.
- **Always verify.** Before sharing anything important, check the original source, search the headline, confirm the date and numbers, and be extra careful when a message pushes you to forward it quickly.

## License

MIT — see [LICENSE](LICENSE).

Author: Muhammad Talha Mazhar
