"""CLIP-style encoders behind one small interface.

Both checkpoints under test (D5) are open_clip models, so they share this
wrapper. Vectors come back L2-normalised float32, which makes inner product
equal to cosine similarity and lets FAISS use a flat IP index.

Image and text vectors live in the same space but in offset regions of it (the
modality gap), so raw scores are comparable *within* a modality pair and not
across index types. Fusion happens on ranks, never on scores.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from shoesearch.config import ModelSpec

if TYPE_CHECKING:  # heavy imports stay out of module import time
    import torch

logger = logging.getLogger(__name__)


def resolve_device(requested: str = "auto") -> str:
    """Pick a torch device. ``auto`` prefers Apple Silicon's MPS backend."""
    import torch

    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class _ImageDataset:
    """Loads and preprocesses images for a torch DataLoader.

    Returns ``(tensor, ok)`` so a corrupt file costs one zero vector rather
    than the whole job.
    """

    def __init__(self, paths: Sequence[Path], preprocess: Any) -> None:
        self.paths = list(paths)
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, bool]:
        import torch
        from PIL import Image

        path = self.paths[index]
        try:
            with Image.open(path) as image:
                return self.preprocess(image.convert("RGB")), True
        except Exception:  # noqa: BLE001 - one bad file must not stop 50k
            logger.warning("could not read %s; emitting a zero vector", path)
            return torch.zeros(3, 224, 224), False


@dataclass
class EncodeResult:
    vectors: np.ndarray
    failures: list[int]


class ClipEncoder:
    """One loaded open_clip checkpoint."""

    def __init__(self, spec: ModelSpec, device: str = "auto", precision: str = "fp32") -> None:
        import open_clip
        import torch

        self.spec = spec
        self.device = resolve_device(device)
        self.precision = precision
        logger.info("loading %s on %s (%s)", spec.open_clip_model, self.device, precision)

        model, _, preprocess = open_clip.create_model_and_transforms(
            spec.open_clip_model,
            pretrained=spec.pretrained_or_none,
        )
        model = model.to(self.device).eval()
        if precision == "fp16":
            model = model.half()
        elif precision != "fp32":
            raise ValueError(f"unknown precision {precision!r}; use 'fp32' or 'fp16'")
        self.model = model
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(spec.open_clip_model)
        self._torch = torch

    @property
    def _dtype(self) -> torch.dtype:
        return self._torch.float16 if self.precision == "fp16" else self._torch.float32

    @property
    def label(self) -> str:
        return self.spec.label

    @property
    def dim(self) -> int:
        return int(self.model.visual.output_dim)

    def encode_images(
        self,
        paths: Sequence[Path],
        batch_size: int = 64,
        num_workers: int = 0,
        progress: bool = False,
    ) -> EncodeResult:
        torch = self._torch
        from torch.utils.data import DataLoader

        dataset = _ImageDataset(paths, self.preprocess)
        loader = DataLoader(
            dataset,  # type: ignore[arg-type]
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=self.device == "cuda",
        )

        chunks: list[np.ndarray] = []
        failures: list[int] = []
        offset = 0
        iterator: Any = loader
        if progress:
            from tqdm import tqdm

            iterator = tqdm(loader, desc=self.label, unit="batch")

        with torch.inference_mode():
            for images, ok in iterator:
                features = self.model.encode_image(images.to(self.device, dtype=self._dtype))
                chunks.append(_normalise(features))
                failures.extend((offset + i for i, good in enumerate(ok.tolist()) if not good))
                offset += images.shape[0]

        vectors = (
            np.concatenate(chunks, axis=0) if chunks else np.zeros((0, self.dim), dtype=np.float32)
        )
        return EncodeResult(vectors=vectors, failures=failures)

    def encode_texts(self, texts: Sequence[str], batch_size: int = 256) -> np.ndarray:
        torch = self._torch
        chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                tokens = self.tokenizer(list(texts[start : start + batch_size])).to(self.device)
                chunks.append(_normalise(self.model.encode_text(tokens)))
        if not chunks:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.concatenate(chunks, axis=0)


def _normalise(features: torch.Tensor) -> np.ndarray:
    """L2-normalise and bring back to CPU float32."""
    features = features.float()
    features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return features.cpu().numpy().astype(np.float32, copy=False)
