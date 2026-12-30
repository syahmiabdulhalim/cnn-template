"""Create dataset class folders for any subject.

Examples:
    python scripts/create_classes.py crow ostrich penguin pigeon swan
    python scripts/create_classes.py rose tulip sunflower daisy orchid
    python scripts/create_classes.py apple banana mango orange pineapple
    python scripts/create_classes.py cat dog rabbit --remove-empty
"""
import argparse
import re
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "dataset"


def clean_name(name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    if not cleaned:
        raise ValueError(f"Invalid class name: {name!r}")
    return cleaned


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("classes", nargs="+", help="Class names, e.g. rose tulip sunflower")
    parser.add_argument(
        "--remove-empty",
        action="store_true",
        help="Remove old class folders that contain no images (only .gitkeep).",
    )
    args = parser.parse_args()

    classes = []
    for name in args.classes:
        cleaned = clean_name(name)
        if cleaned not in classes:
            classes.append(cleaned)

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if args.remove_empty:
        for folder in DATA_DIR.iterdir():
            if not folder.is_dir() or folder.name in classes:
                continue
            # Windows downloads also leave a ".gitkeep:Zone.Identifier" file.
            placeholders = {".gitkeep", ".gitkeep:Zone.Identifier"}
            files = list(folder.iterdir())
            if all(p.name in placeholders for p in files):
                for p in files:
                    p.unlink()
                folder.rmdir()
                print(f"Removed empty folder: {folder.name}")

    for name in classes:
        folder = DATA_DIR / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / ".gitkeep").touch(exist_ok=True)
        print(f"Ready: data/dataset/{name}/")

    print("\nPut images into each folder, then run: python src/train.py")


if __name__ == "__main__":
    main()
