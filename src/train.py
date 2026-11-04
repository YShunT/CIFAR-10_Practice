import copy
import logging

import torch
import torch.nn as nn

from config import TRAIN_PARAMS
from evaluate import compute_metrics, predict
from models import Net

logger = logging.getLogger(__name__)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def train_model(train_loader, valid_loader, device):
    epochs = TRAIN_PARAMS["epochs"]
    model = Net().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=TRAIN_PARAMS["lr"], momentum=TRAIN_PARAMS["momentum"]
    )
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = []
    best_epoch, best_acc, best_state = 0, 0.0, None

    logger.info(f"Start Training ({epochs} epochs)")
    for epoch in range(1, epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        scheduler.step()
        y_val, val_prob = predict(model, valid_loader, device)
        val_metrics = compute_metrics(y_val, val_prob)

        history.append({
            "epoch": epoch,
            "train_error": 1 - train_acc,
            "train_logloss": train_loss,
            "valid_error": 1 - val_metrics["accuracy"],
            "valid_logloss": val_metrics["logloss"],
        })
        logger.info(
            f"Epoch {epoch}/{epochs} - lr: {lr:.6f}, "
            f"train_loss: {train_loss:.4f}, train_acc: {train_acc:.4f}, "
            f"valid_loss: {val_metrics['logloss']:.4f}, valid_acc: {val_metrics['accuracy']:.4f}"
        )

        if val_metrics["accuracy"] > best_acc:
            best_epoch, best_acc = epoch, val_metrics["accuracy"]
            best_state = copy.deepcopy(model.state_dict())

    logger.info(f"Best Epoch: {best_epoch} (valid_acc={best_acc:.4f})")
    model.load_state_dict(best_state)
    return model, history, best_epoch
