from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "dataset"
MODEL_DIR = ROOT_DIR / "models"
OUTPUT_DIR = ROOT_DIR / "outputs"
# Optional: columns "file" (class/name.jpg) and "attribution" keep one photographer in one split.
SOURCES_FILE = ROOT_DIR / "data" / "SOURCES.csv"

# Change this title for your project, e.g. "Flower Identification".
APP_TITLE = "Image Identification"

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 50
VALIDATION_SPLIT = 0.15
TEST_SPLIT = 0.15
SEED = 42

MODEL_FILENAME = "image_classifier.keras"
BEST_MODEL_FILENAME = "image_classifier_best.keras"
LABELS_FILENAME = "class_names.json"

# No fixed classes here. Every folder inside data/dataset/ becomes one class:
# birds, flowers, fruits, animals, food, products, etc.
