"""Command line interface: analyze / batch / metrics / demo."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from .credibility import DISCLAIMER, analyze
from .model import evaluate_held_out, get_default_model

DEMO_TEXTS = [
    "According to the State Bank, exports rose by 12 percent in March, officials said in a statement.",
    "SHOCKING!!! Secret miracle cure exposed, forward this before it is deleted, share to everyone!!!",
    "Wazarat e Sehat ke mutabiq Lahore mein teeka kari ki sharah 85 feesad rahi, tarjuman ne kaha ke report jald aayegi.",
    "Hairan kun khabar!!! Muft paisa mil raha hai, ghar baithe kamaen, jaldi share karen har group mein!!!",
]


def _print_analysis(text: str, source: str | None = None) -> None:
    result = analyze(text, source=source, model=get_default_model())
    print(f"Text: {text}")
    print(f"Verdict: {result.verdict} (confidence {result.confidence:.2f}, "
          f"fake probability {result.fake_probability:.2f}, language {result.language})")
    print("Reasons:")
    for reason in result.reasons:
        print(f"  - {reason}")
    print(f"Roman Urdu summary: {result.summary_roman_urdu}")
    print(f"Share advice: {result.share_advice}")
    print("Share karne se pehle checklist:")
    for item in result.checklist:
        print(f"  * {item}")
    print(f"Disclaimer: {DISCLAIMER}")


def _cmd_analyze(args: argparse.Namespace) -> int:
    _print_analysis(" ".join(args.text), source=args.source)
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    in_path, out_path = Path(args.input), Path(args.output)
    if not in_path.exists():
        print(f"Input file not found: {in_path}", file=sys.stderr)
        return 2
    with in_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows or "text" not in rows[0]:
        print("Input CSV must have a 'text' column", file=sys.stderr)
        return 2
    model = get_default_model()
    out_rows = []
    for row in rows:
        result = analyze(row["text"], source=row.get("source") or None, model=model)
        out_rows.append({
            "text": row["text"], "verdict": result.verdict,
            "confidence": result.confidence,
            "fake_probability": result.fake_probability,
            "language": result.language,
            "summary_roman_urdu": result.summary_roman_urdu,
        })
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(out_rows[0]))
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"Wrote {len(out_rows)} rows to {out_path}")
    return 0


def _cmd_metrics(_args: argparse.Namespace) -> int:
    metrics = evaluate_held_out()
    print("Held-out evaluation on synthetic corpus (not real-world accuracy):")
    for key in ("accuracy", "precision", "recall", "f1", "train_size",
                "test_size", "vocabulary_size"):
        print(f"  {key}: {metrics[key]}")
    print(f"  confusion_matrix: {metrics['confusion_matrix']}")
    return 0


def _cmd_demo(_args: argparse.Namespace) -> int:
    for text in DEMO_TEXTS:
        _print_analysis(text)
        print("-" * 60)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fake-news-detector",
        description="Fake news & viral forward risk checker (English + Roman Urdu). Not a fact-checker.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("analyze", help="Analyze one headline/forward")
    p.add_argument("text", nargs="+", help="Text to analyze")
    p.add_argument("--source", default=None, help="Optional source name or domain")
    p.set_defaults(func=_cmd_analyze)

    p = sub.add_parser("batch", help="Analyze a CSV with a 'text' column")
    p.add_argument("input")
    p.add_argument("output")
    p.set_defaults(func=_cmd_batch)

    p = sub.add_parser("metrics", help="Held-out model metrics")
    p.set_defaults(func=_cmd_metrics)

    p = sub.add_parser("demo", help="Run built-in examples")
    p.set_defaults(func=_cmd_demo)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
