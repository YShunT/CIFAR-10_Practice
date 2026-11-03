import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score, log_loss

from config import CLASS_NAMES, N_CLASSES


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    labels, probs = [], []
    for images, y in loader:
        logits = model(images.to(device))
        # MPS は float64 非対応なので CPU に移してから確率に変換する
        probs.append(logits.cpu().double().softmax(dim=1))
        labels.append(y)
    return torch.cat(labels).numpy(), torch.cat(probs).numpy()


def compute_metrics(y_true, prob):
    y_pred = prob.argmax(axis=1)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "logloss": log_loss(y_true, prob, labels=range(N_CLASSES)),
    }


def plot_confusion_matrix(y_true, prob, save_path):
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        prob.argmax(axis=1),
        display_labels=CLASS_NAMES,
        normalize="true",
        values_format=".2f",
        xticks_rotation=45,
        cmap="Reds",
        ax=ax,
    )
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_learning_curve(history, save_path):
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, metric in zip(axes, ["error", "logloss"]):
        for data_name in ["train", "valid"]:
            ax.plot(epochs, [h[f"{data_name}_{metric}"] for h in history], label=data_name)
        ax.set_xlabel("epoch")
        ax.set_ylabel(metric)
        ax.legend()
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
