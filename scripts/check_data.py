"""Validate the sample CSV files: columns, labels, non-empty rows."""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def check_articles(path: Path) -> list[str]:
    errors = []
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return [f"{path.name}: no rows"]
    for i, row in enumerate(rows, start=2):
        if not (row.get("text") or "").strip():
            errors.append(f"{path.name}:{i}: empty text")
        if row.get("label") not in ("real", "fake"):
            errors.append(f"{path.name}:{i}: bad label {row.get('label')!r}")
        if row.get("language") not in ("english", "roman_urdu", "mixed"):
            errors.append(f"{path.name}:{i}: bad language {row.get('language')!r}")
    labels = {r["label"] for r in rows}
    if labels != {"real", "fake"}:
        errors.append(f"{path.name}: labels must include both real and fake, got {labels}")
    return errors


def check_sources(path: Path) -> list[str]:
    errors = []
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return [f"{path.name}: no rows"]
    for i, row in enumerate(rows, start=2):
        for col in ("name", "type", "tier", "domain"):
            if not (row.get(col) or "").strip():
                errors.append(f"{path.name}:{i}: empty {col}")
        if row.get("tier") not in ("high", "medium", "low"):
            errors.append(f"{path.name}:{i}: bad tier {row.get('tier')!r}")
    return errors


def main() -> int:
    errors = check_articles(DATA_DIR / "sample_articles.csv")
    errors += check_sources(DATA_DIR / "sample_sources.csv")
    if errors:
        print("Data check FAILED:")
        for error in errors:
            print(f"  - {error}")
        return 1
    print("Data check passed: sample_articles.csv and sample_sources.csv are valid.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
