"""Inner-only attention fine-tuning from the first fixed ensemble member."""

from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd
import torch

from data_in_beef.data.catalog import Catalog
from data_in_beef.data.sources import InstanceSource
from data_in_beef.errors import LeakageError
from data_in_beef.models.base import FitReport
from data_in_beef.models.psnet_mil import PSNetMIL
from data_in_beef.spectra.augment import AugmentSettings, augment_batch
from data_in_beef.splits import Fold, validate_fold
from data_in_beef.training.losses import multitask_loss
from data_in_beef.training.state import EarlyStopping
from data_in_beef.training.validation import validation_loss
from data_in_beef.utils.seeding import seed_everything

logger = logging.getLogger(__name__)
MAX_ATTENTION_EPOCHS = 20


def train_attention(  # noqa: PLR0913, PLR0915 - explicit provenance and fixed final duration
    model: PSNetMIL,
    fold: Fold,
    source: InstanceSource,
    catalog: Catalog,
    seed: int,
    *,
    final_epochs: int | None = None,
) -> FitReport:
    """Fine-tune eight fresh bags per training patty for at most 20 epochs."""
    started = time.perf_counter()
    validate_fold(fold, catalog)
    if final_epochs is not None:
        if (
            not 1 <= final_epochs <= MAX_ATTENTION_EPOCHS
            or fold.val
            or fold.test
            or set(fold.train) != set(catalog.codes)
            or not model.provenance.get("final_model")
        ):
            raise LeakageError("final attention requires an all-patty encoder and a fixed duration")
    elif model.provenance.get("fold") != fold.to_dict() or not fold.val:
        raise LeakageError("attention encoder must originate from the same inner-training fold")
    seed_everything(seed)
    # Reset only the new attention parameters after setting the dedicated seed.
    for layer in (
        model.bag_module.attention.v,
        model.bag_module.attention.u,
        model.bag_module.attention.w,
    ):
        layer.reset_parameters()
    rng = np.random.default_rng(seed)
    generator = torch.Generator(device=model.device).manual_seed(seed)
    arrays = {c: source.instances(c) for c in fold.train}
    validation = {c: source.instances(c) for c in fold.val}
    network = model.fitted_module().network
    encoder: list[torch.nn.Parameter] = []
    heads: list[torch.nn.Parameter] = []
    for name, parameter in network.named_parameters():
        (heads if name.startswith(("type_head.", "level_head.")) else encoder).append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder, "lr": 0.0005},
            {"params": [*heads, *model.bag_module.attention.parameters()], "lr": 0.002},
        ],
        weight_decay=model.config.training.weight_decay,
    )
    stopper = EarlyStopping(5)
    rows = []
    bag_size = 5 if source.name == "micronir_scans" else 256
    for epoch in range(final_epochs or 20):
        model.bag_module.train()
        order = rng.permutation(np.repeat(np.arange(len(fold.train)), 8))
        total_loss = 0.0
        for start in range(0, len(order), 8):
            codes = [fold.train[int(i)] for i in order[start : start + 8]]
            bags = np.stack(
                [
                    arrays[c][
                        rng.choice(len(arrays[c]), bag_size, replace=len(arrays[c]) < bag_size)
                    ]
                    for c in codes
                ]
            )
            tensor = torch.from_numpy(bags).to(model.device)
            shape = tensor.shape
            tensor = augment_batch(
                tensor.reshape(-1, shape[-1]), AugmentSettings(), generator
            ).reshape(shape)
            protein = torch.tensor(
                [int(catalog.patty(c).protein) for c in codes], device=model.device
            )
            level = torch.tensor(
                [float(catalog.patty(c).level) for c in codes], device=model.device
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=model.device.type,
                dtype=torch.bfloat16,
                enabled=model.device.type == "cuda",
            ):
                logits, predicted = model.bag_module(tensor)
                cfg = model.config.training
                loss = multitask_loss(
                    logits.float(),
                    predicted.float(),
                    protein,
                    level,
                    label_smoothing=cfg.label_smoothing,
                    level_loss_weight=cfg.level_loss_weight,
                    huber_delta=cfg.huber_delta,
                )
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
            total_loss += float(loss.detach()) * len(codes)
        if final_epochs is None:
            val_loss = validation_loss(model.predict_arrays(validation), catalog, model)
            stopped = stopper.update(epoch + 1, val_loss, model.bag_module)
        else:
            val_loss, stopped = float("nan"), False
        rows.append(
            {"epoch": epoch + 1, "train_loss": total_loss / len(order), "val_loss": val_loss}
        )
        logger.info("%s attention epoch %d: validation %.4f", fold.key, epoch + 1, val_loss)
        if stopped:
            break
    if final_epochs is None:
        stopper.restore(model.bag_module)
    model.bag_module.eval()
    model.provenance = {
        **model.provenance,
        "attention_seed": seed,
        "attention_best_epoch": final_epochs or stopper.best_epoch,
        "attention_best_val_loss": None if final_epochs is not None else stopper.best_loss,
        "bag_size": bag_size,
        "bags_per_patty": 8,
    }
    return FitReport(
        time.perf_counter() - started,
        model.predict_arrays(validation) if final_epochs is None else None,
        final_epochs or stopper.best_epoch,
        pd.DataFrame(rows),
        model.provenance,
    )
