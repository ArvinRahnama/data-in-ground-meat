"""Out-of-fold chemical-map rendering with explicit pixel-order provenance."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from numpy.typing import NDArray
from PIL import Image

from data_in_beef.errors import LeakageError


def validate_map_provenance(code: str, fold: Mapping[str, Any]) -> None:
    """Reject maps of training/validation patties or absent test identities."""
    if code not in fold["test"] or code in fold["train"] or code in fold["val"]:
        raise LeakageError(f"map for {code} must come from its out-of-fold model")


def spatial_layer(
    values: NDArray[np.floating], coords: NDArray[np.int16], mask: NDArray[np.bool_]
) -> NDArray[np.float64]:
    """Place values in the verified row-major mask order, leaving background NaN."""
    if len(values) != len(coords) or not np.array_equal(coords, np.argwhere(mask)):
        raise ValueError("map outputs and row-major mask coordinates disagree")
    output = np.full(mask.shape, np.nan)
    output[coords[:, 0], coords[:, 1]] = values
    return output


def render_map(  # noqa: PLR0913, PLR0917 - explicit spatial arrays and destination
    path: Path,
    code: str,
    background: NDArray[np.float32],
    mask: NDArray[np.bool_],
    coords: NDArray[np.int16],
    proba: NDArray[np.float32],
    levels: NDArray[np.float32],
    predicted_type: int,
    fold: Mapping[str, Any],
    *,
    attention: NDArray[np.float32] | None = None,
) -> None:
    """Save type, confidence and selected-protein level over the 1248 nm background."""
    validate_map_provenance(code, fold)
    if (
        proba.shape != (len(coords), 4)
        or levels.shape != (len(coords), 3)
        or not np.isfinite(proba).all()
        or not np.isfinite(levels).all()
    ):
        raise ValueError("invalid map output shape or non-finite value")
    values: tuple[NDArray[np.float32], ...] = (
        proba.argmax(axis=1).astype(np.float32),
        proba.max(axis=1),
        np.zeros(len(coords), dtype=np.float32)
        if predicted_type == 0
        else np.clip(levels[:, predicted_type - 1], 0, 6),
    )
    titles: tuple[str, ...] = ("Pixel protein type", "Pixel confidence", "Inclusion (% w/w)")
    uppers: tuple[float, ...] = (3.0, 1.0, 6.0)
    if attention is not None:
        if (
            attention.shape != (len(coords),)
            or not np.isfinite(attention).all()
            or (attention < 0).any()
            or not np.isclose(attention.sum(), 1, atol=1e-5)
        ):
            raise ValueError("attention weights must be finite, nonnegative and sum to one")
        values += (attention,)
        titles += ("Attention weight (first member)",)
        uppers += (float(attention.max()),)
    figure = Figure(figsize=(4 * len(values), 4), constrained_layout=True)
    FigureCanvasAgg(figure)
    palette = ListedColormap(["#46637a", "#e4b046", "#5c9e6d", "#b76677"])
    for ax, value, title, cmap, upper in zip(
        figure.subplots(1, len(values)),
        values,
        titles,
        (palette, "viridis", "magma", "cividis")[: len(values)],
        uppers,
        strict=True,
    ):
        ax.imshow(background, cmap="gray")
        layer = spatial_layer(value, coords, mask)
        artist = ax.imshow(layer, cmap=cmap, vmin=0, vmax=upper, alpha=np.where(mask, 0.9, 0))
        bar = figure.colorbar(artist, ax=ax, shrink=0.7)
        if title == "Pixel protein type":
            bar.set_ticks([0, 1, 2, 3], labels=["C", "PP", "SP", "CP"])
        ax.set_title(title)
        ax.set_axis_off()
    figure.suptitle(f"Patty {code} · out-of-fold P1 r{fold['repeat']} f{fold['fold']}")
    figure.savefig(path, dpi=120)
    figure.clear()


def contact_sheet(paths: Sequence[Path], destination: Path) -> None:
    """Assemble map thumbnails in deterministic input order."""
    width, height, columns = 600, 200, 3
    rows = (len(paths) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * width, rows * height), "white")
    for index, path in enumerate(paths):
        with Image.open(path) as original:
            thumbnail = original.convert("RGB")
            thumbnail.thumbnail((width, height))
            sheet.paste(thumbnail, ((index % columns) * width, (index // columns) * height))
    sheet.save(destination)
