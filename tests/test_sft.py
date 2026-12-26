import json
import tempfile
import unittest
from pathlib import Path

from DataLoader.GMS8K import normalize_answer
from ref.metrics import resolve_adapter, score, summarize
from scripts.quick_eval_ref import ARCHIVE, rescore
from utils.dataloader import DataLoader


class SFTTests(unittest.TestCase):
    def test_format(self):
        answer, gold = normalize_answer("48 + 24\n#### 72")
        self.assertTrue(answer.endswith(r"\boxed{72}"))
        self.assertEqual(score(answer, gold), ("72", "72", True))
        with self.assertRaises(ValueError):
            normalize_answer("missing")

    def test_score(self):
        self.assertTrue(score(r"\box{0} \boxed{\frac{1}{2}}", r"\frac{1}{2}")[2])
        self.assertTrue(score(r"\box{42}", "42")[2])
        for completion in ["", "42", r"\boxed{}", r"\boxed{42", r"\boxed{41}"]:
            self.assertFalse(score(completion, "42")[2])
        self.assertFalse(score("", "")[2])

    def test_adapter(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                resolve_adapter(d)
            for step in (9, 10, 11):
                path = Path(d) / f"checkpoint-{step}"
                path.mkdir()
                if step != 11:
                    (path / "adapter_config.json").touch()
            self.assertEqual(Path(resolve_adapter(d)).name, "checkpoint-10")
            self.assertEqual(Path(resolve_adapter(d, "checkpoint-9")).name, "checkpoint-9")
            with self.assertRaises(FileNotFoundError):
                resolve_adapter(d, "checkpoint-11")

    def test_aggregate(self):
        rows = [{"dataset": name, "predicted_answer": pred, "is_correct": ok}
                for name, pred, ok in [("a", "1", True), ("a", "", False), ("b", "7", False)]]
        result = summarize(rows)
        self.assertEqual(result["accuracy"], 1 / 3)
        self.assertEqual(result["format_rate"], 2 / 3)
        self.assertEqual(result["by_dataset"]["a"]["accuracy"], 0.5)

    def test_dataset_order_and_prompt(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "SFT_VAL").mkdir()
            meta = {}
            for name in ("GSM8K", "MATH"):
                data = root / name / "processed"
                data.mkdir(parents=True)
                (data / "train.json").write_text(json.dumps([
                    dict(question=name, answer=["secret"], final_answer="42")]))
                (root / "SFT_VAL" / (name + ".json")).write_text('["2"]')
                meta[name] = dict(file_order=["test.json", "train.json"],
                                  file_lengths={"test.json": 2, "train.json": 1})
            (root / "SPLIT_META.json").write_text(json.dumps({"datasets": meta}))
            loader = DataLoader(d, d, "SFT_VAL", 1, shuffle=False, include_answer=False)
            self.assertEqual([r["source_dataset"] for r in loader.raw_data], list(meta))
            self.assertEqual(loader.questions, list(meta))
            self.assertNotIn("secret", str(loader.data))

    def test_archived_predictions(self):
        summary = rescore(ARCHIVE)
        self.assertEqual((summary["correct"], summary["total"]), (197, 414))
        for name, expected in [("GSM8K", (195, 375)), ("MATH", (2, 39))]:
            ds = summary["by_dataset"][name]
            self.assertEqual((ds["correct"], ds["total"]), expected)
