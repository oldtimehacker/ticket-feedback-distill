# ticket-feedback-distill

Training a model to analyze support tickets to feed structured product feedback data into product management.

Fine-tunes a small LLM to turn raw support tickets into structured product feedback
(is it feedback, feedback type, product area, severity, requested outcome, evidence quote).

## Layout

| Folder      | Purpose                                                         |
|-------------|-----------------------------------------------------------------|
| `data/`     | Download scripts; raw data lands in `data/raw/` (git-ignored)    |
| `labeling/` | Gold-set sampling, labelling sheets, label validation           |
| `eval/`     | Evaluation harness and metrics                                  |
| `train/`    | Fine-tuning code and configs                                    |
| `serve/`    | Inference / serving                                             |
| `reports/`  | Results and write-ups                                           |

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Data and gold set

```bash
python data/download.py          # -> data/raw/{train,test}.jsonl
python labeling/sample_gold.py   # -> labeling/gold_to_label.csv, labeling/gold_routing_key.csv
python labeling/validate_labels.py labeling/gold_labeled.csv
```

Source: Hugging Face dataset `cngchis/Support-Ticket-Router-12K-Cleaned`
(fields: `text`, `label`, `length`). The gold set is sampled from the test split only.
`gold_routing_key.csv` holds the original routing labels and is kept apart so the
labeller does not see them.
