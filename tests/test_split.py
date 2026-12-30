"""Run: python tests/test_split.py"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from train import split_files

with tempfile.TemporaryDirectory() as root:
    dirs = [Path(root) / "full", Path(root) / "cropped"]
    photographers = {}
    for data_dir in dirs:
        for class_name in ("crow", "swan"):
            (data_dir / class_name).mkdir(parents=True)
            for i in range(100):
                (data_dir / class_name / f"{i}.jpg").touch()
                photographers[f"{class_name}/{i}.jpg"] = f"person {i // 3}"

    class_names, parts = split_files(dirs, photographers)
    assert class_names == ["crow", "swan"]
    assert sum(len(files) for files in parts.values()) == 400
    assert 60 <= len(parts["test"]) <= 72 and 60 <= len(parts["validation"]) <= 72

    def groups(part):
        return {(p.parent.name, photographers[f"{p.parent.name}/{p.name}"]) for p in parts[part]}

    assert not groups("training") & groups("validation")
    assert not groups("training") & groups("test")
    assert not groups("validation") & groups("test")
print("ok")
