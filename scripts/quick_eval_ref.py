"""Rescore reference predictions without loading weights. Run with python -m."""
import argparse
import json
from pathlib import Path

from ref.metrics import score, summarize

LOGS = Path(__file__).resolve().parents[1] / "logs"
ARCHIVE = LOGS / "ref_logs/ref-1.5b/predictions.jsonl"


def rescore(path):
    records = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    if path.resolve() == ARCHIVE.resolve():
        meta = json.loads((LOGS / "data_split/SPLIT_META.json").read_text(encoding="utf8"))
        sources = [name for name, ds in meta["datasets"].items() for _ in range(ds["sft_val"])]
        if len(sources) != len(records):
            raise ValueError("Historical predictions require their original SFT_VAL metadata")
        for i, row in enumerate(records):
            if row["index"] != i:
                raise ValueError("Unexpected historical row order")
            row["dataset"] = sources[i]
    for row in records:
        text = row["prediction"]
        if text.startswith("system\n"):
            text = text.partition("\nassistant\n")[2]
        row.setdefault("dataset", "unknown")
        row["predicted_answer"], _, row["is_correct"] = score(text, row["gold_answer"])
    return summarize(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", nargs="?", type=Path, default=ARCHIVE)
    print(json.dumps(rescore(parser.parse_args().path), indent=2))
