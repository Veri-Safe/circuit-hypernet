from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import json
from pathlib import Path

from .config import NvarcCircuitConfig
from .identity import semantic_sha256
from .policy import ProductionPolicy, validate_policy_settings


WIRING_AUDIT_POLICY_FORMAT = "nvarc_rearc_wiring_audit_policy_v1"
WIRING_AUDIT_PURPOSE = "diagnostic_wiring_only"
WIRING_AUDIT_EVIDENCE_KEYS = {
    "full_parity",
    "source_config",
    "target_preflight",
}


@dataclass(frozen=True)
class WiringAuditPolicy(ProductionPolicy):
    evidence_sha256: Mapping[str, str]
    purpose: str
    production_eligible: bool

    @property
    def semantic_sha256(self) -> str:
        return semantic_sha256(
            {"format": WIRING_AUDIT_POLICY_FORMAT, **asdict(self)}
        )

    def validate(self, config: NvarcCircuitConfig) -> None:
        validate_policy_settings(self, config)
        identity_hashes = {
            "model_identity_sha256": self.model_identity_sha256,
            "tokenizer_identity_sha256": self.tokenizer_identity_sha256,
            "transcoder_identity_sha256": self.transcoder_identity_sha256,
            **dict(self.evidence_sha256),
        }
        if any(
            not isinstance(value, str) or len(value) != 64
            for value in identity_hashes.values()
        ):
            raise ValueError("Wiring-audit policy contains a malformed hash")
        if self.gate_sha256:
            raise ValueError("Wiring-audit policy cannot claim production gates")
        if set(self.evidence_sha256) != WIRING_AUDIT_EVIDENCE_KEYS:
            raise ValueError("Wiring-audit evidence coverage changed")
        if self.purpose != WIRING_AUDIT_PURPOSE:
            raise ValueError("Wiring-audit policy purpose changed")
        if self.production_eligible is not False:
            raise ValueError("Wiring-audit policy cannot be production eligible")


def load_wiring_audit_policy(
    path: str | Path,
    *,
    config: NvarcCircuitConfig,
) -> WiringAuditPolicy:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        not isinstance(value, dict)
        or value.pop("format", None) != WIRING_AUDIT_POLICY_FORMAT
    ):
        raise ValueError("Unsupported wiring-audit policy format")
    recorded_sha = value.pop("policy_sha256", None)
    policy = WiringAuditPolicy(**value)
    policy.validate(config)
    if recorded_sha != policy.semantic_sha256:
        raise ValueError("Wiring-audit policy checksum changed")
    return policy
