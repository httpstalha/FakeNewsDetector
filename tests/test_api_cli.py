import csv

import pytest
from fastapi.testclient import TestClient

from fake_news_detector.api import app
from fake_news_detector.cli import main

client = TestClient(app)

REAL = "According to the State Bank, exports rose by 12 percent in March, officials said in a statement."
FAKE = "SHOCKING!!! Secret miracle cure, forward this before it is deleted, share to everyone!!!"


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "FakeNewsDetector"
    assert "not a fact-checker" in body["disclaimer"]


@pytest.mark.parametrize("text,verdict", [(REAL, "likely_real"), (FAKE, "likely_fake")])
def test_analyze_endpoint(text, verdict):
    response = client.post("/analyze", json={"text": text})
    assert response.status_code == 200
    body = response.json()
    assert body["verdict"] == verdict
    assert body["reasons"] and body["checklist"] and body["summary_roman_urdu"]
    assert "not a fact-checker" in body["disclaimer"]
    assert 0.0 <= body["fake_probability"] <= 1.0


def test_analyze_with_source():
    response = client.post("/analyze", json={"text": REAL, "source": "sbp.org.pk"})
    assert response.status_code == 200
    assert response.json()["verdict"] == "likely_real"


def test_analyze_validation_error():
    assert client.post("/analyze", json={"text": "x"}).status_code == 422
    assert client.post("/analyze", json={}).status_code == 422


def test_batch_endpoint():
    response = client.post("/analyze/batch", json={
        "items": [{"text": REAL}, {"text": FAKE}]})
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert [r["verdict"] for r in body["results"]] == ["likely_real", "likely_fake"]


def test_batch_empty_rejected():
    assert client.post("/analyze/batch", json={"items": []}).status_code == 422


def test_metrics_endpoint():
    response = client.get("/model/metrics")
    assert response.status_code == 200
    body = response.json()
    assert body["accuracy"] >= 0.80
    assert set(body["confusion_matrix"]) == {"tp", "tn", "fp", "fn"}


def test_sources_endpoint():
    response = client.get("/sources")
    assert response.status_code == 200
    body = response.json()
    assert len(body) >= 8
    assert all({"name", "type", "tier", "domain"} <= set(s) for s in body)


def test_cli_analyze(capsys):
    assert main(["analyze", FAKE]) == 0
    out = capsys.readouterr().out
    assert "likely_fake" in out
    assert "Roman Urdu summary" in out
    assert "not a fact-checker" in out


def test_cli_analyze_real(capsys):
    assert main(["analyze", "--source", "sbp.org.pk", REAL]) == 0
    assert "likely_real" in capsys.readouterr().out


def test_cli_metrics(capsys):
    assert main(["metrics"]) == 0
    out = capsys.readouterr().out
    assert "accuracy" in out and "confusion_matrix" in out


def test_cli_demo(capsys):
    assert main(["demo"]) == 0
    out = capsys.readouterr().out
    assert out.count("Verdict:") == 4


def test_cli_batch(tmp_path, capsys):
    in_csv = tmp_path / "in.csv"
    out_csv = tmp_path / "out.csv"
    with in_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["text", "source"])
        writer.writerow([REAL, "sbp.org.pk"])
        writer.writerow([FAKE, ""])
    assert main(["batch", str(in_csv), str(out_csv)]) == 0
    with out_csv.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["verdict"] for r in rows] == ["likely_real", "likely_fake"]
    assert all(r["summary_roman_urdu"] for r in rows)


def test_cli_batch_missing_file(tmp_path):
    assert main(["batch", str(tmp_path / "nope.csv"), str(tmp_path / "o.csv")]) == 2


def test_cli_batch_bad_columns(tmp_path):
    in_csv = tmp_path / "in.csv"
    in_csv.write_text("headline\nhello\n", encoding="utf-8")
    assert main(["batch", str(in_csv), str(tmp_path / "o.csv")]) == 2
