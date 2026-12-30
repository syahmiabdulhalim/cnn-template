"""Predict one image from the terminal.

Example:
    python src/predict.py path/to/image.jpg
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import tensorflow as tf

from config import LABELS_FILENAME, MODEL_DIR, MODEL_FILENAME


def load_labels(path: Path):
    if not path.exists():
        raise SystemExit(f"Labels file not found: {path}. Train the model first.")
    return json.loads(path.read_text(encoding="utf-8"))


def load_image(source, img_size):
    """Raw pixels 0-255; the model rescales internally. Shared by training and prediction."""
    image = tf.keras.utils.load_img(source, target_size=img_size, interpolation="bilinear")
    return np.asarray(image, dtype="uint8")


def predict_image(model, class_names, image_path: Path):
    array = np.expand_dims(load_image(image_path, model.input_shape[1:3]), axis=0)
    probabilities = model.predict(array, verbose=0)[0]
    ranking = np.argsort(probabilities)[::-1]
    return [(class_names[i], float(probabilities[i])) for i in ranking]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=MODEL_DIR / MODEL_FILENAME)
    parser.add_argument("--labels", type=Path, default=MODEL_DIR / LABELS_FILENAME)
    args = parser.parse_args()

    if not args.image.exists():
        raise SystemExit(f"Image not found: {args.image}")
    if not args.model.exists():
        raise SystemExit(f"Model not found: {args.model}. Run: python src/train.py")

    class_names = load_labels(args.labels)
    model = tf.keras.models.load_model(args.model)
    results = predict_image(model, class_names, args.image)

    print(f"Prediction: {results[0][0]} ({results[0][1]:.2%})")
    print("Top 3:")
    for name, score in results[:3]:
        print(f"  {name}: {score:.2%}")


if __name__ == "__main__":
    main()
