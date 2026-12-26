"""Reference model scoring and adapter selection."""
from pathlib import Path

from utils.utils import extract_boxed_answer


def resolve_adapter(root, checkpoint=None):
    if not root:
        raise ValueError("Set REF_SAVE in .env")
    base = Path(root)
    if checkpoint:
        path = base / checkpoint
    elif (base / "adapter_config.json").is_file():
        path = base
    else:
        candidates = [p for p in base.glob("checkpoint-*")
                      if p.name[11:].isdigit() and (p / "adapter_config.json").is_file()]
        if not candidates:
            raise FileNotFoundError(f"No LoRA checkpoint in {base}")
        path = max(candidates, key=lambda p: int(p.name[11:]))
    if not (path / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {path}")
    return str(path)


def score(completion, gold):
    # Retain legacy \box support for existing GSM8K adapters.
    pred = extract_boxed_answer(completion)
    target = extract_boxed_answer(gold) or gold.strip()
    return pred, target, bool(pred and target and pred == target)


def summarize(records):
    by_dataset = {}
    correct = total = valid = 0
    for row in records:
        name = row["dataset"]
        counts = by_dataset.setdefault(name, {"total": 0, "correct": 0, "valid": 0})
        counts["total"] += 1
        total += 1
        counts["correct"] += int(row["is_correct"])
        correct += int(row["is_correct"])
        valid += bool(row["predicted_answer"])
        counts["valid"] += bool(row["predicted_answer"])
    if not total:
        raise ValueError("Empty evaluation split")
    for c in by_dataset.values():
        c["accuracy"] = c["correct"] / c["total"]
        c["format_rate"] = c["valid"] / c["total"]
    return {"total": total, "correct": correct, "accuracy": correct / total,
            "format_rate": valid / total, "by_dataset": by_dataset}
