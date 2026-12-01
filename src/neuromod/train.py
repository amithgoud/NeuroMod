"""Fixed-budget classifier training and independent final evaluations."""
import random

import numpy as np
import torch
from torch import nn

from .data import noisy
from .models import Modulated, optimizer


def train(cfg, run, data):
    seed = run["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(cfg["device"])
    x, y, splits = data
    inputs = {}
    for number, (name, indices) in enumerate(splits.items()):
        inputs[name] = (torch.as_tensor(noisy(x[indices], run["noise_std"], cfg["data_seed"], number), device=device),
                        torch.as_tensor(y[indices], device=device))
    model = Modulated(run["gain"], run["attention_suppression"]).to(device)
    opt = optimizer(model, cfg["base_lr"], run["learning_multiplier"])
    loss_fn = nn.CrossEntropyLoss()
    order = torch.Generator().manual_seed(seed + 100003)
    train_x, train_y = inputs["train"]

    @torch.inference_mode()
    def evaluate(features, labels):
        logits = model(features)
        loss = loss_fn(logits, labels).item()
        if not np.isfinite(loss):
            raise FloatingPointError("Nonfinite cross entropy")
        return loss, (logits.argmax(1) == labels).float().mean().item()

    curves = []
    for epoch in range(1, cfg["epochs"] + 1):
        for indices in torch.randperm(len(train_y), generator=order).split(cfg["batch_size"]):
            opt.zero_grad()
            loss = loss_fn(model(train_x[indices]), train_y[indices])
            loss.backward()
            opt.step()
        train_loss, train_accuracy = evaluate(*inputs["train"])
        val_loss, val_accuracy = evaluate(*inputs["val"])
        curves.append(dict(run_id=run["run_id"], epoch=epoch, train_loss=train_loss,
                           train_accuracy=train_accuracy, val_loss=val_loss, val_accuracy=val_accuracy))

    clean_accuracy = evaluate(torch.as_tensor(x[splits["val"]], device=device), inputs["val"][1])[1]
    test_loss, test_accuracy = evaluate(*inputs["test"])
    metrics = dict(final_train_loss=train_loss, final_val_loss=val_loss, final_val_accuracy=val_accuracy,
                   clean_val_accuracy=clean_accuracy,
                   convergence_epoch=next((row["epoch"] for row in curves if row["val_loss"] <= cfg["threshold"]), None))
    return metrics, curves, dict(run_id=run["run_id"], test_loss=test_loss, test_accuracy=test_accuracy)
