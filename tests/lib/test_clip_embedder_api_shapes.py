"""embed_texts / embed_images work with both transformers CLIP API shapes (#429).

transformers 4.x: get_*_features() returns the projected (N, 512) tensor.
transformers 5.x: it returns BaseModelOutputWithPooling whose pooler_output
is that projected tensor (modeling_clip sets pooler_output = projection(pooled)).
torch/transformers are faked so the test runs without the 350 MB model.
"""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

import lib.clip_embedder as clip_embedder


class _FakeTensor:
    def __init__(self, array: np.ndarray) -> None:
        self.array = np.asarray(array, dtype=np.float32)

    def norm(self, dim: int = -1, keepdim: bool = False) -> "_FakeTensor":
        return _FakeTensor(np.linalg.norm(self.array, axis=dim, keepdims=keepdim))

    def clamp_min(self, value: float) -> "_FakeTensor":
        return _FakeTensor(np.maximum(self.array, value))

    def __truediv__(self, other: "_FakeTensor") -> "_FakeTensor":
        return _FakeTensor(self.array / other.array)

    def cpu(self) -> "_FakeTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self.array


class _BaseModelOutputWithPooling:
    def __init__(self, pooler_output: _FakeTensor) -> None:
        self.pooler_output = pooler_output
        self.last_hidden_state = _FakeTensor(np.zeros((1, 7, 768)))


class _Batch(dict):
    def to(self, device: str) -> "_Batch":
        return self


class _FakeProcessor:
    def __call__(self, text=None, images=None, **kwargs) -> _Batch:
        count = len(text if text is not None else images)
        return _Batch(count=count)


class _FakeModel:
    def __init__(self, wrap: bool) -> None:
        self.wrap = wrap

    def _features(self, count: int):
        rng = np.random.default_rng(0)
        projected = _FakeTensor(rng.normal(size=(count, 512)) * 3.0)
        return _BaseModelOutputWithPooling(projected) if self.wrap else projected

    def get_text_features(self, count: int, **kwargs):
        return self._features(count)

    def get_image_features(self, count: int, **kwargs):
        return self._features(count)


@pytest.fixture(params=[False, True], ids=["transformers4-tensor", "transformers5-model-output"])
def fake_clip(request, monkeypatch):
    fake_torch = types.ModuleType("torch")

    class _NoGrad:
        def __enter__(self):
            return None

        def __exit__(self, *exc):
            return False

    fake_torch.no_grad = _NoGrad
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(clip_embedder, "_MODEL", _FakeModel(wrap=request.param))
    monkeypatch.setattr(clip_embedder, "_PROCESSOR", _FakeProcessor())
    monkeypatch.setattr(clip_embedder, "_DEVICE", "cpu")


def _assert_unit_rows(matrix: np.ndarray, rows: int) -> None:
    assert matrix.shape == (rows, 512)
    assert matrix.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1.0, rtol=1e-5)


def test_embed_texts_returns_normalised_512d_rows(fake_clip) -> None:
    _assert_unit_rows(clip_embedder.embed_texts(["a person lifting weights", ""]), 2)


def test_embed_images_returns_normalised_512d_rows(fake_clip, tmp_path) -> None:
    from PIL import Image

    paths = []
    for index in range(3):
        path = tmp_path / f"frame_{index:02d}.jpg"
        Image.new("RGB", (8, 8), (index * 40, 10, 10)).save(path)
        paths.append(path)

    _assert_unit_rows(clip_embedder.embed_images(paths), 3)
