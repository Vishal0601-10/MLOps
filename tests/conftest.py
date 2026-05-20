from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image


@pytest.fixture()
def tmp_dataset_dir(tmp_path: Path) -> Path:
    return tmp_path


@pytest.fixture()
def sample_image_dataset(tmp_path: Path) -> Path:
    root = tmp_path / "img_ds"
    root.mkdir(parents=True, exist_ok=True)
    classes = ["a", "b", "c"]
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    for cls, color in zip(classes, colors):
        cdir = root / cls
        cdir.mkdir(parents=True, exist_ok=True)
        for i in range(10):
            img = Image.new("RGB", (32, 32), color=color)
            img.save(cdir / f"{i}.png")
    return root


@pytest.fixture()
def sample_tabular_csv(tmp_path: Path) -> Path:
    p = tmp_path / "tab.csv"
    n = 100
    df = pd.DataFrame(
        {
            "f1": np.random.randn(n),
            "f2": np.random.randn(n),
            "f3": np.random.randint(0, 5, n),
            "f4": np.random.choice(["x", "y", "z"], size=n),
            "f5": np.random.randn(n),
            "target": np.random.randint(0, 2, n),
        }
    )
    df.to_csv(p, index=False)
    return p
