"""Train a CNN for any image classes in data/dataset/.

Example:
    python src/train.py
    python src/train.py --epochs 80 --img-size 160
    python src/train.py --data-dir data/dataset data/cropped
"""
import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from config import (
    BATCH_SIZE,
    BEST_MODEL_FILENAME,
    DATA_DIR,
    EPOCHS,
    IMG_SIZE,
    LABELS_FILENAME,
    MODEL_DIR,
    MODEL_FILENAME,
    OUTPUT_DIR,
    SEED,
    SOURCES_FILE,
    TEST_SPLIT,
    VALIDATION_SPLIT,
)
from model import build_model
from predict import load_image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def check_dataset(data_dir: Path):
    if not data_dir.exists():
        raise SystemExit(f"Dataset folder not found: {data_dir}")

    class_dirs = sorted(p for p in data_dir.iterdir() if p.is_dir())
    if len(class_dirs) < 2:
        raise SystemExit("Need at least 2 class folders inside data/dataset/.")

    print("Dataset:")
    for class_dir in class_dirs:
        count = sum(1 for p in class_dir.glob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
        print(f"  {class_dir.name}: {count} images")
        if count < 10:
            raise SystemExit(f"Class '{class_dir.name}' has only {count} images. Add more first.")


def load_photographers():
    if not SOURCES_FILE.exists():
        return {}
    with SOURCES_FILE.open(encoding="utf-8", newline="") as file:
        return {row["file"]: row["attribution"] for row in csv.DictReader(file)}


def split_files(data_dirs, photographers):
    """Split each class into training, validation and test files.

    Files with the same class/name in several folders (e.g. full and cropped)
    and photos by the same photographer always land in the same part.
    """
    names = defaultdict(lambda: defaultdict(list))
    for data_dir in data_dirs:
        for path in sorted(data_dir.glob("*/*")):
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                names[path.parent.name][path.name].append(path)

    parts = {"training": [], "validation": [], "test": []}
    for class_name, files in sorted(names.items()):
        groups = defaultdict(list)
        for name in files:
            groups[photographers.get(f"{class_name}/{name}", name)].append(name)
        groups = list(groups.values())
        random.Random(SEED).shuffle(groups)
        for part, share in (("test", TEST_SPLIT), ("validation", VALIDATION_SPLIT), ("training", 1)):
            taken = 0
            while groups and taken < share * len(files):
                group = groups.pop()
                taken += len(group)
                parts[part] += [path for name in group for path in files[name]]
    return sorted(names), parts


def save_history_plot(history, path: Path):
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="train")
    plt.plot(history.history["val_accuracy"], label="validation")
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="train")
    plt.plot(history.history["val_loss"], label="validation")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.legend()

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_evaluation(y_true, y_pred, class_names, output_dir: Path):

    report = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)
    (output_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    print(report)

    matrix = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 6))
    plt.imshow(matrix, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks(range(len(class_names)), class_names, rotation=30, ha="left")
    plt.yticks(range(len(class_names)), class_names)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            plt.text(j, i, str(matrix[i, j]), ha="center", va="center")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, nargs="+", default=[DATA_DIR], help="One or more dataset folders")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--img-size", type=int, default=IMG_SIZE[0], help="Square image size, e.g. 128")
    args = parser.parse_args()

    img_size = (args.img_size, args.img_size)
    for data_dir in args.data_dir:
        check_dataset(data_dir)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    class_names, parts = split_files(args.data_dir, load_photographers())
    print("Classes:", class_names)
    (MODEL_DIR / LABELS_FILENAME).write_text(json.dumps(class_names, indent=2), encoding="utf-8")

    # shortcut: all images are held in memory (about 50 KB each at 128x128), stream from disk past ~50,000 images
    data = {}
    for part, files in parts.items():
        print(f"{part}: {len(files)} images")
        data[part] = (
            np.stack([load_image(path, img_size) for path in files]),
            np.array([class_names.index(path.parent.name) for path in files]),
        )

    model = build_model(num_classes=len(class_names), img_size=img_size)
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_DIR / BEST_MODEL_FILENAME,
            monitor="val_accuracy",
            save_best_only=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, verbose=1),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,  # longer than the plateau patience, so lower rates get a chance
            restore_best_weights=True,
        ),
    ]

    history = model.fit(
        *data["training"],
        validation_data=data["validation"],
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
    )

    model.save(MODEL_DIR / MODEL_FILENAME)
    save_history_plot(history, OUTPUT_DIR / "training_history.png")

    # The test images were not used for training or for choosing the best epoch.
    x_test, y_test = data["test"]
    y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)
    save_evaluation(y_test, y_pred, class_names, OUTPUT_DIR)
    print(f"Test accuracy: {np.mean(y_pred == y_test):.2%}")
    for data_dir in args.data_dir:
        chosen = np.array([path.parent.parent == data_dir for path in parts["test"]])
        print(f"  {data_dir}: {np.mean(y_pred[chosen] == y_test[chosen]):.2%}")
    print(f"Model saved to: {MODEL_DIR / MODEL_FILENAME}")


if __name__ == "__main__":
    main()
