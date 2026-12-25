"""Data-independent preprocessing of circuit descriptors."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any

import numpy as np
import torch

from ..circuit.descriptor_v2_397 import SCHEMA_397, fixed_log1p_397
from .config import semantic_sha256


VECTOR397_DIM = 397
VECTOR397_SCHEMA_SHA256 = SCHEMA_397.sha256
FIXED_LOG1P_FORMAT = "s5_hypernet_vector397_fixed_log1p_v1"


class StrictDataError(ValueError):
    """Raised when the circuit descriptor is malformed."""


def _fixed_log1p_mask() -> np.ndarray:
    return np.ascontiguousarray(np.asarray(SCHEMA_397.log1p_mask.numpy(), dtype=np.bool_))


def _array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


FIXED_LOG1P_MASK_SHA256 = _array_sha256(_fixed_log1p_mask())


def fixed_log1p_vector397(vector: Any, *, descriptor_schema_sha256: str | None = None) -> np.ndarray:
    """Apply the frozen Vector397 mask, without clipping any coordinate."""

    value = np.asarray(vector, dtype=np.float32)
    if value.shape != (VECTOR397_DIM,):
        raise StrictDataError("Vector397 input must have shape [397]")
    if not np.isfinite(value).all():
        raise StrictDataError("Vector397 input contains non-finite values")
    expected_schema = VECTOR397_SCHEMA_SHA256
    if descriptor_schema_sha256 is not None and str(descriptor_schema_sha256) != expected_schema:
        raise StrictDataError("descriptor_schema_sha256 does not match frozen Vector397 schema")
    try:
        result = fixed_log1p_397(torch.from_numpy(np.ascontiguousarray(value)))
    except ValueError as error:
        raise StrictDataError(str(error)) from error
    return np.ascontiguousarray(result.numpy(), dtype=np.float32)


@dataclass(frozen=True)
class FixedLog1pVector397:
    """Data-independent initial A/B input treatment; no fitted statistics."""

    descriptor_schema_sha256: str = VECTOR397_SCHEMA_SHA256
    fixed_log1p_mask_sha256: str = FIXED_LOG1P_MASK_SHA256

    def __post_init__(self) -> None:
        if self.descriptor_schema_sha256 != VECTOR397_SCHEMA_SHA256:
            raise StrictDataError("fixed-log1p schema identity mismatch")
        if self.fixed_log1p_mask_sha256 != FIXED_LOG1P_MASK_SHA256:
            raise StrictDataError("fixed-log1p mask identity mismatch")

    @property
    def artifact_sha256(self) -> str:
        return semantic_sha256(self.metadata())

    def transform(self, vector: Any, *, descriptor_schema_sha256: str | None = None) -> np.ndarray:
        result = fixed_log1p_vector397(
            vector,
            descriptor_schema_sha256=(
                descriptor_schema_sha256 or self.descriptor_schema_sha256
            ),
        )
        return np.ascontiguousarray(result, dtype=np.float32)

    def transform_row(self, row: Any) -> np.ndarray:
        if row.identity["descriptor_schema_sha256"] != self.descriptor_schema_sha256:
            raise StrictDataError("row descriptor schema identity mismatch")
        return self.transform(row.vector)

    def metadata(self) -> dict[str, Any]:
        return {
            "format": FIXED_LOG1P_FORMAT,
            "descriptor_schema_sha256": self.descriptor_schema_sha256,
            "fixed_log1p_mask_sha256": self.fixed_log1p_mask_sha256,
            "transform": "fixed_schema_log1p_no_zscore_no_clip",
            "fitted_statistics": False,
        }
