"""Configuration and immutable identities for the S5 HyperNet experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any, Mapping


BASE_CONTENT_IDENTITY_FIELDS = (
    "checkpoint_sha256",
    "model_state_sha256",
    "config_sha256",
    "step",
)


def semantic_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
            "utf-8"
        )
    ).hexdigest()


@dataclass(frozen=True)
class S5BaseIdentity:
    checkpoint_path: str
    # ``config_sha256`` is the protocol identity stored inside the resolved
    # architecture/checkpoint envelope.  It is deliberately different from
    # the byte hash of ``resolved_config.json``.  Keep the path explicit so a
    # launcher cannot silently select a nearby architecture file.
    architecture_config_path: str
    checkpoint_sha256: str
    model_state_sha256: str
    config_sha256: str
    step: int

    def __post_init__(self) -> None:
        if not str(self.checkpoint_path):
            raise ValueError("checkpoint_path must not be empty")
        for name in ("checkpoint_sha256", "model_state_sha256", "config_sha256"):
            value = str(getattr(self, name))
            if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError(f"{name} must be a lowercase SHA256")
        if int(self.step) <= 0:
            raise ValueError("S5 HyperNet Base step must be positive")


def base_content_identity(value: Mapping[str, Any] | S5BaseIdentity) -> dict[str, Any]:
    """Return the mount-path-independent Base identity fields."""

    if isinstance(value, S5BaseIdentity):
        source: Mapping[str, Any] = asdict(value)
    else:
        source = value
    return {field: source.get(field) for field in BASE_CONTENT_IDENTITY_FIELDS}


def base_content_identity_matches(
    actual: Mapping[str, Any] | S5BaseIdentity,
    expected: Mapping[str, Any] | S5BaseIdentity,
) -> bool:
    """Compare Base identities across different mount points."""

    return base_content_identity(actual) == base_content_identity(expected)
