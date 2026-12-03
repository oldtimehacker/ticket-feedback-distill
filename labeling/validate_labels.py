"""Validate a completed gold-labels CSV and print every violation.

Usage: python labeling/validate_labels.py path/to/labels.csv
Exit code is 1 if any violation is found.
"""

import argparse
import sys

import pandas as pd

ALLOWED = {
    "is_product_feedback": {"true", "false"},
    "feedback_type": {"bug", "performance", "usability", "feature_request", "pricing", "none"},
    "product_area": {
        "api_integrations",
        "billing_plans",
        "data_sync",
        "performance_platform",
        "account_access",
        "other",
    },
    "severity": {"blocker", "major", "minor"},
}
# Must be empty when is_product_feedback is false.
EMPTY_WHEN_NOT_FEEDBACK = ["product_area", "severity", "requested_outcome", "evidence_quote"]
REQUIRED_COLUMNS = ["ticket_id", "text", *ALLOWED, "requested_outcome", "evidence_quote"]


def norm(value) -> str:
    return "" if pd.isna(value) else str(value).strip()


def validate(df: pd.DataFrame) -> list[str]:
    errors = []
    for _, row in df.iterrows():
        tid = norm(row["ticket_id"]) or "<no ticket_id>"
        err = lambda msg: errors.append(f"{tid}: {msg}")  # noqa: E731

        fb = norm(row["is_product_feedback"]).lower()
        ftype = norm(row["feedback_type"])

        # Enum checks (empty enum fields other than is_product_feedback are handled below).
        if fb not in ALLOWED["is_product_feedback"]:
            err(f"is_product_feedback={fb!r} not in {sorted(ALLOWED['is_product_feedback'])}")
        for col in ("feedback_type", "product_area", "severity"):
            val = norm(row[col])
            if val and val not in ALLOWED[col]:
                err(f"{col}={val!r} not in {sorted(ALLOWED[col])}")

        # feedback_type is 'none' iff is_product_feedback is false.
        if fb == "false" and ftype != "none":
            err(f"is_product_feedback=false but feedback_type={ftype!r} (must be 'none')")
        if fb == "true" and ftype in ("none", ""):
            err(f"is_product_feedback=true but feedback_type={ftype!r} (must be a real type)")

        if fb == "false":
            for col in EMPTY_WHEN_NOT_FEEDBACK:
                if norm(row[col]):
                    err(f"is_product_feedback=false but {col} is not empty: {norm(row[col])!r}")

        # evidence_quote must be an exact substring of text (not stripped).
        quote = "" if pd.isna(row["evidence_quote"]) else str(row["evidence_quote"])
        text = "" if pd.isna(row["text"]) else str(row["text"])
        if quote and quote not in text:
            err(f"evidence_quote is not an exact substring of text: {quote!r}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("labels_csv")
    args = parser.parse_args()

    df = pd.read_csv(args.labels_csv, dtype=str, keep_default_na=False)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        sys.exit(f"Missing columns: {missing}")

    errors = validate(df)
    for e in errors:
        print(e)
    print(f"\n{len(df)} rows checked, {len(errors)} violation(s).")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
