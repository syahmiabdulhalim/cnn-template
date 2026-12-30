"""Train a CNN for any image classes in data/dataset/.

Example:
    python src/train.py
    python src/train.py --epochs 80 --img-size 160
"""
import argparse
import json
import sys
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
    VALIDATION_SPLIT,
)
from model import build_model

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def check_dataset(data_dir: Path):
    if not data_dir.exists():
        raise SystemExit(f"Dataset folder not found: {data_dir}")

    class_dirs = sorted(p for p in data_dir.iterdir() if p.is_dir())
    if len(class_dirs) < 2:
        raise SystemExit("Need at least 2 class folders inside data/dataset/.")

    print("Dataset:")
    for class_dir in class_dirs:
        count = sum(1 for p in class_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
        print(f"  {class_dir.name}: {count} images")
        if count < 10:
            raise SystemExit(f"Class '{class_dir.name}' has only {count} images. Add more first.")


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


def save_evaluation(model, val_ds, class_names, output_dir: Path):
    y_true = np.concatenate([labels.numpy() for _, labels in val_ds])
    probabilities = model.predict(val_ds, verbose=0)
    y_pred = np.argmax(probabilities, axis=1)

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
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--img-size", type=int, default=IMG_SIZE[0], help="Square image size, e.g. 128")
    args = parser.parse_args()

    img_size = (args.img_size, args.img_size)
    check_dataset(args.data_dir)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    common = dict(
        directory=args.data_dir,
        validation_split=VALIDATION_SPLIT,
        seed=SEED,
        image_size=img_size,
        batch_size=args.batch_size,
        label_mode="int",
    )
    # Both subsets need the same shuffle and seed, otherwise they overlap.
    train_ds = tf.keras.utils.image_dataset_from_directory(subset="training", shuffle=True, **common)
    val_ds = tf.keras.utils.image_dataset_from_directory(subset="validation", shuffle=True, **common)

    class_names = train_ds.class_names
    print("Classes:", class_names)
    (MODEL_DIR / LABELS_FILENAME).write_text(json.dumps(class_names, indent=2), encoding="utf-8")

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000, seed=SEED).prefetch(autotune)
    # cache() also freezes the validation order, which save_evaluation relies on.
    val_ds = val_ds.cache().prefetch(autotune)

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
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    model.save(MODEL_DIR / MODEL_FILENAME)
    save_history_plot(history, OUTPUT_DIR / "training_history.png")
    save_evaluation(model, val_ds, class_names, OUTPUT_DIR)

    loss, accuracy = model.evaluate(val_ds, verbose=0)
    print(f"Validation loss: {loss:.4f}")
    print(f"Validation accuracy: {accuracy:.2%}")
    print(f"Model saved to: {MODEL_DIR / MODEL_FILENAME}")


if __name__ == "__main__":
    main()
