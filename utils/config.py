"""Shared project paths for the Linux container and native Windows."""
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
PATH_KEYS = ("DATA_DIR", "DATA_SPLIT_DIR", "BASEMODEL_DIR", "REF_SAVE",
             "PRM_DIR", "PRM_SAVE", "GRPO_SAVE")


def _read(path):
    values = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            key, sep, value = line.partition("=")
            key = key.strip()
            if sep and key and not key.startswith("#"):
                value = value.strip()
                quoted = re.fullmatch(r"""(["'])(.*)\1\s*(?:#.*)?""", value)
                if quoted:
                    values[key] = quoted.group(2)
                else:
                    values[key] = re.split(r"(?:^|\s)#", value, maxsplit=1)[0].strip()
    return values


def _native_path(root, value):
    # Translate only complete mount names. Preserve explicit drive and UNC paths.
    for mount, target in (("/workspace", root), ("/data", root / ".runtime/data"),
                          ("/models", root / ".runtime/models")):
        if value == mount or value.startswith(mount + "/"):
            return str(target / value[len(mount):].lstrip("/"))
    return str(root / Path(os.path.expandvars(value)).expanduser())


def load_env(env_path=ROOT / ".env", *, windows=None):
    path = Path(env_path).resolve()
    values = _read(path)
    if windows is None:
        windows = os.name == "nt"
    if windows:
        values.update(_read(path.with_name(".env.windows")))
        for key in PATH_KEYS:
            if values.get(key):
                values[key] = _native_path(path.parent, values[key])
    return values


def log_dir(name, *, runtime=False):
    base = ROOT / ".runtime" if runtime or os.name == "nt" else ROOT
    return str(base / "logs" / name)
