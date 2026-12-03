"""Draw a 100-ticket stratified gold set from data/raw/test.jsonl for manual labelling.

Outputs:
  labeling/gold_to_label.csv     - tickets with empty label columns, for the labeller
  labeling/gold_routing_key.csv  - ticket_id -> original routing label (kept separate)
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TEST_PATH = ROOT / "data" / "raw" / "test.jsonl"
OUT_DIR = ROOT / "labeling"

SEED = 42
LABELS = ["api", "billing", "cancellation", "complaint", "technical", "upgrade"]
TOTAL = 100
DEV_FRACTION = 0.2
N_DEV = 20  # dev total is forced to exactly this

LABEL_COLUMNS = [
    "is_product_feedback",
    "feedback_type",
    "product_area",
    "severity",
    "requested_outcome",
    "evidence_quote",
    "notes",
]


def quotas(rng: np.random.Generator) -> dict[str, int]:
    """17 tickets for four labels, 16 for two; which two get 16 is chosen by the seeded RNG."""
    base, extra = divmod(TOTAL, len(LABELS))  # 16, 4
    bumped = set(rng.choice(LABELS, size=extra, replace=False))
    return {label: base + (label in bumped) for label in LABELS}


def dev_quotas(per_label: dict[str, int]) -> dict[str, int]:
    """round(0.2 * n) dev tickets per label, then adjust so the dev total is exactly N_DEV.

    Adjustments go one ticket at a time to the labels whose ideal share (0.2 * n) was rounded
    furthest away; ties are broken by a separately seeded shuffle of the labels.
    """
    ideal = {label: DEV_FRACTION * n for label, n in per_label.items()}
    dev = {label: round(x) for label, x in ideal.items()}
    tiebreak = list(np.random.default_rng(SEED).permutation(LABELS))
    diff = N_DEV - sum(dev.values())
    step = 1 if diff > 0 else -1
    # Labels that lost the most to rounding gain first (or, if removing, gained the most).
    order = sorted(tiebreak, key=lambda label: step * (dev[label] - ideal[label]))
    for label in order[: abs(diff)]:
        dev[label] += step
    return dev


def main() -> None:
    df = pd.read_json(TEST_PATH, lines=True)  # test split only, never train
    unknown = set(df["label"]) - set(LABELS)
    if unknown:
        raise SystemExit(f"Unexpected labels in {TEST_PATH}: {sorted(unknown)}")

    rng = np.random.default_rng(SEED)
    per_label = quotas(rng)

    per_label_dev = dev_quotas(per_label)

    parts = []
    for label, n in per_label.items():
        pool = df[df["label"] == label]
        if len(pool) < n:
            raise SystemExit(f"Only {len(pool)} '{label}' tickets in test split, need {n}")
        drawn = pool.sample(n=n, random_state=SEED)
        # Split within the label: shuffle, first k go to dev, the rest to test.
        drawn = drawn.sample(frac=1, random_state=SEED)
        k = per_label_dev[label]
        drawn["split"] = ["dev"] * k + ["test"] * (n - k)
        parts.append(drawn)

    gold = pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)
    gold["ticket_id"] = [f"G{i:03d}" for i in range(1, len(gold) + 1)]
    assert (gold["split"] == "dev").sum() == N_DEV

    to_label = gold[["ticket_id", "split", "text"]].copy()
    for col in LABEL_COLUMNS:
        to_label[col] = ""
    to_label.to_csv(OUT_DIR / "gold_to_label.csv", index=False)
    gold[["ticket_id", "label"]].to_csv(OUT_DIR / "gold_routing_key.csv", index=False)

    print(f"Sampled {len(gold)} tickets from {TEST_PATH.relative_to(ROOT)} (seed {SEED})\n")
    print("Per label:")
    print(gold["label"].value_counts().reindex(LABELS).to_string(), "\n")
    print("Per split:")
    print(gold["split"].value_counts().reindex(["test", "dev"]).to_string(), "\n")
    print("Per label, test/dev:")
    table = pd.crosstab(gold["label"], gold["split"], margins=True, margins_name="total")
    print(table[["test", "dev", "total"]].to_string())


if __name__ == "__main__":
    main()
