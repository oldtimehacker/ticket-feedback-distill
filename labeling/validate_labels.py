"""Validate a completed gold-labels CSV and print every violation.

Usage: python labeling/validate_labels.py path/to/labels.csv
Exit code is 1 if any violation is found.
"""

import argparse
import re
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


# Curly quotes -> straight, non-breaking spaces -> normal spaces.
QUOTE_SPACE_MAP = str.maketrans({
    "\u2018": "'",  # left single quote
    "\u2019": "'",  # right single quote / apostrophe
    "\u201c": '"',  # left double quote
    "\u201d": '"',  # right double quote
    "\u00a0": " ",  # no-break space
    "\u202f": " ",  # narrow no-break space
})


def normalize_for_match(s: str) -> str:
    """Normalize quotes and whitespace for the evidence_quote check; case is kept."""
    return re.sub(r"\s+", " ", s.translate(QUOTE_SPACE_MAP)).strip()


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

        # evidence_quote must be a substring of text after quote/whitespace normalization
        # (case-sensitive). Errors show the original strings.
        quote = "" if pd.isna(row["evidence_quote"]) else str(row["evidence_quote"])
        text = "" if pd.isna(row["text"]) else str(row["text"])
        norm_quote = normalize_for_match(quote)
        if norm_quote and norm_quote not in normalize_for_match(text):
            err(f"evidence_quote is not a substring of text: quote={quote!r} text={text!r}")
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
