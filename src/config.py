from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "cifar-10-python.tar.gz"
OUTPUT_DIR = ROOT / "outputs" / "CNN_final"

SEED = 42
VALID_SIZE = 5000  
N_CLASSES = 10

CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

TRAIN_PARAMS = dict(
    epochs=40,
    batch_size=32,
    lr=0.008,
    momentum=0.9,
    num_workers=2,
)
