"""Download the processed train/test splits of the support-ticket dataset into data/raw/."""

import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download  # installed with `datasets`

REPO_ID = "cngchis/Support-Ticket-Router-12K-Cleaned"
FILES = ["processed/train.jsonl", "processed/test.jsonl"]
RAW_DIR = Path(__file__).resolve().parent / "raw"


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for remote in FILES:
        cached = hf_hub_download(repo_id=REPO_ID, filename=remote, repo_type="dataset")
        dest = RAW_DIR / Path(remote).name
        shutil.copyfile(cached, dest)
        n_lines = sum(1 for line in dest.open(encoding="utf-8") if line.strip())
        print(f"{remote} -> {dest.relative_to(RAW_DIR.parent.parent)} ({n_lines} records)")


if __name__ == "__main__":
    main()
