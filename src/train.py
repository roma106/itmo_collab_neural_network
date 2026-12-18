import copy
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class ExperimentResult:
    name: str
    val_acc_history: list[float]
    train_loss_history: list[float]
    test_acc_fp32: float
    test_acc_int8: float


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return 100.0 * correct / total


def fake_quantize_weights_int8(model: nn.Module) -> nn.Module:
    """Симуляция перевода весов с 32 бит на 8 бит для оценки робастности."""
    q_model = copy.deepcopy(model)
    with torch.no_grad():
        for param in q_model.parameters():
            if param.ndim >= 2:
                max_val = param.abs().max().clamp(min=1e-8)
                scale = max_val / 127.0
                param.copy_(torch.round(param / scale).clamp(-127, 127) * scale)
    return q_model


def run_experiment(
    name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int = 5,
    lr: float = 1e-3,
) -> ExperimentResult:
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    val_acc_history: list[float] = []
    train_loss_history: list[float] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)

        avg_loss = running_loss / len(train_loader.dataset)
        val_acc = evaluate(model, val_loader, device)
        train_loss_history.append(avg_loss)
        val_acc_history.append(val_acc)
        print(f"  [{name}] Epoch {epoch}/{epochs} | loss={avg_loss:.4f} | val_acc={val_acc:.2f}%")

    test_acc_fp32 = evaluate(model, test_loader, device)
    int8_model = fake_quantize_weights_int8(model).to(device)
    test_acc_int8 = evaluate(int8_model, test_loader, device)

    return ExperimentResult(
        name=name,
        val_acc_history=val_acc_history,
        train_loss_history=train_loss_history,
        test_acc_fp32=test_acc_fp32,
        test_acc_int8=test_acc_int8,
    )