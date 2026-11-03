import json
import logging
import random

import numpy as np
import torch
from sklearn.metrics import classification_report

from config import CLASS_NAMES, OUTPUT_DIR, SEED, TRAIN_PARAMS, VALID_SIZE
from data import load_data
from evaluate import compute_metrics, plot_confusion_matrix, plot_learning_curve, predict
from train import train_model

logger = logging.getLogger(__name__)


def setup_logger(log_path):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path, mode="w", encoding="utf-8"),
        ],
    )


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    out_dir = OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logger(out_dir / ".log")

    set_seed(SEED)
    device = get_device()
    config = {"seed": SEED, "valid_size": VALID_SIZE, **TRAIN_PARAMS,
              "device": str(device), "torch": torch.__version__}
    logger.info(f"config: {config}")
    with open(out_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    train_loader, valid_loader, test_loader = load_data()
    logger.info(
        f"train_size: {len(train_loader.dataset)}, valid_size: {len(valid_loader.dataset)}, "
        f"test_size: {len(test_loader.dataset)}"
    )

    model, history, best_epoch = train_model(train_loader, valid_loader, device)
    torch.save(model.state_dict(), out_dir / "model.pt")

    y_val, val_prob = predict(model, valid_loader, device)
    y_test, test_prob = predict(model, test_loader, device)
    valid_metrics = compute_metrics(y_val, val_prob)
    test_metrics = compute_metrics(y_test, test_prob)
    logger.info(f"classification report\n{classification_report(y_test, test_prob.argmax(axis=1), target_names=CLASS_NAMES, digits=4)}")

    metrics = {
        "best_epoch": best_epoch,
        "valid": {k: float(v) for k, v in valid_metrics.items()},
        "test": {k: float(v) for k, v in test_metrics.items()},
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    plot_confusion_matrix(y_test, test_prob, out_dir / "confusion_matrix_test.png")
    plot_learning_curve(history, out_dir / "learning_curve.png")

    print("Done!!!")


if __name__ == "__main__":
    main()
