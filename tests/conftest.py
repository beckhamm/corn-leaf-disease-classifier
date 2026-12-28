import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from leafnet.data import CLASSES  # noqa: E402


@pytest.fixture
def fake_dataset(tmp_path):
    """Tiny PlantVillage-shaped folder: 4 classes, leaves with 'copy' duplicates."""
    rng = np.random.default_rng(0)
    for k, folder in enumerate(CLASSES):
        d = tmp_path / folder
        d.mkdir()
        for leaf in range(14):
            for suffix in ["", " copy", " copy 2"][: 1 + leaf % 3]:
                img = np.full((32, 32, 3), 40 * k, dtype=np.uint8) + rng.integers(0, 30, (32, 32, 3), dtype=np.uint8)
                Image.fromarray(img).save(d / f"{rng.integers(1e9)}___RS_X {k}{leaf:03d}{suffix}.JPG")
    return tmp_path
