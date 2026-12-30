from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "dataset"
MODEL_DIR = ROOT_DIR / "models"
OUTPUT_DIR = ROOT_DIR / "outputs"

# Change this title for your project, e.g. "Flower Identification".
APP_TITLE = "Image Identification"

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 50
VALIDATION_SPLIT = 0.20
SEED = 42

MODEL_FILENAME = "image_classifier.keras"
BEST_MODEL_FILENAME = "image_classifier_best.keras"
LABELS_FILENAME = "class_names.json"

# No fixed classes here. Every folder inside data/dataset/ becomes one class:
# birds, flowers, fruits, animals, food, products, etc.
