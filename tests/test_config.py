import tempfile
import unittest
from pathlib import Path

from utils.config import load_env


class PathTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.env = self.root / ".env"
        self.env.write_text(
            "BASEMODEL_DIR=/models/qwen\nDATA_DIR=/data\n"
            "DATA_SPLIT_DIR=/workspace/logs/data_split\nPRM_SAVE=/models/prm\n"
            "CHECKPOINT_DIR=checkpoint-200\nSFT_TRAIN_RATE=0.25 # fraction\n",
            encoding="utf-8")

    def test_container_keeps_mounts(self):
        (self.root / ".env.windows").write_text("DATA_DIR=D:/other")
        config = load_env(self.env, windows=False)
        self.assertEqual(config["DATA_DIR"], "/data")
        self.assertEqual(config["BASEMODEL_DIR"], "/models/qwen")
        self.assertEqual(config["DATA_SPLIT_DIR"], "/workspace/logs/data_split")

    def test_windows_paths_and_non_paths(self):
        config = load_env(self.env, windows=True)
        self.assertEqual(Path(config["DATA_DIR"]), self.root / ".runtime/data")
        self.assertEqual(Path(config["BASEMODEL_DIR"]), self.root / ".runtime/models/qwen")
        self.assertEqual(Path(config["DATA_SPLIT_DIR"]), self.root / "logs/data_split")
        self.assertEqual(config["CHECKPOINT_DIR"], "checkpoint-200")
        self.assertEqual(config["SFT_TRAIN_RATE"], "0.25")

    def test_local_override(self):
        target = self.root / "另一个目录" / "my #data"
        (self.root / ".env.windows").write_text(
            f'DATA_DIR="{target}" # training data\nPRM_SAVE=results/prm\nREF_SAVE=\n',
            encoding="utf-8-sig")
        config = load_env(self.env, windows=True)
        self.assertEqual(Path(config["DATA_DIR"]), target)
        self.assertEqual(Path(config["PRM_SAVE"]), self.root / "results/prm")
        self.assertEqual(config["REF_SAVE"], "")
