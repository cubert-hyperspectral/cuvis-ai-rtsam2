"""The image transforms of the two vendored trees run without TorchScript (gone in torch 2.16)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torchvision.transforms.functional import normalize, resize, to_tensor

from efficient_track_anything.utils.transforms import EfficientTAMTransforms
from sam2.utils.transforms import SAM2Transforms

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


@pytest.mark.unit
@pytest.mark.parametrize("cls", [SAM2Transforms, EfficientTAMTransforms])
def test_transforms_resize_and_normalize(cls: type, monkeypatch: pytest.MonkeyPatch) -> None:
    """Resize to the model resolution, then normalize with the ImageNet statistics."""
    monkeypatch.delattr(torch.jit, "script", raising=False)  # as in torch 2.16
    image = np.random.default_rng(0).integers(0, 256, (12, 20, 3), dtype=np.uint8)
    transforms = cls(resolution=16, mask_threshold=0.0)
    expected = normalize(resize(to_tensor(image), [16, 16]), MEAN, STD)
    torch.testing.assert_close(transforms(image), expected)
    assert transforms.forward_batch([image, image]).shape == (2, 3, 16, 16)
