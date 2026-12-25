from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .identity import semantic_sha256


POLICY_FORMAT = "nvarc_transcoder_production_lr_policy_v2"
COMPARISON_FORMAT = "nvarc_transcoder_audit_run_comparison_v1"
SENTINEL_LAYERS = (0, 16, 18, 33, 34, 35)
AUDIT_RUN_BY_LEARNING_RATE = {
    5.0e-6: "audit_lr5e6",
    1.0e-5: "audit_lr1e5",
    2.0e-5: "audit_lr2e5",
}


def resolve_snapshot_bound_policy_identity(
    snapshot_manifest: Mapping[str, Any],
    *,
    profile_sha256: str,
) -> dict[str, str]:
    manifest_profile_sha256 = str(snapshot_manifest.get("profile_sha256", ""))
    if manifest_profile_sha256 != profile_sha256:
        raise ValueError(
            "Frozen snapshot profile identity mismatch: "
            f"expected={profile_sha256} actual={manifest_profile_sha256}"
        )
    config_sha256 = str(snapshot_manifest.get("source_config_sha256", ""))
    if len(config_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in config_sha256
    ):
        raise ValueError("Frozen snapshot has no valid source config identity")
    return {
        "config_sha256": config_sha256,
        "profile_sha256": profile_sha256,
    }


def _canonical_learning_rate(value: object, candidates: Sequence[float]) -> float:
    learning_rate = float(value)
    for candidate in candidates:
        if learning_rate == float(candidate):
            return float(candidate)
    raise ValueError(
        f"Learning rate {learning_rate} is outside the audited candidates: "
        f"{tuple(float(item) for item in candidates)}"
    )


def build_production_lr_policy(
    *,
    config_sha256: str,
    profile_sha256: str,
    num_layers: int,
    learning_rate_candidates: Sequence[float],
    audited_learning_rate_candidates: Sequence[float] | None = None,
    default_learning_rate: float,
    comparisons: Mapping[int, Mapping[str, Any]],
) -> dict[str, Any]:
    candidates = tuple(float(item) for item in learning_rate_candidates)
    audited_candidates = tuple(
        _canonical_learning_rate(item, candidates)
        for item in (
            candidates
            if audited_learning_rate_candidates is None
            else audited_learning_rate_candidates
        )
    )
    if len(audited_candidates) < 2:
        raise ValueError("Production LR policy requires at least two audited candidates")
    if len(audited_candidates) != len(set(audited_candidates)):
        raise ValueError("Audited learning-rate candidates must be unique")
    excluded_candidates = tuple(
        candidate for candidate in candidates if candidate not in audited_candidates
    )
    default_lr = _canonical_learning_rate(default_learning_rate, audited_candidates)
    run_by_lr = {
        candidate: AUDIT_RUN_BY_LEARNING_RATE[candidate]
        for candidate in audited_candidates
    }
    expected_sentinels = {layer for layer in SENTINEL_LAYERS if layer < num_layers}
    if set(comparisons) != expected_sentinels:
        raise ValueError(
            "Audit comparisons must cover exactly the sentinel layers: "
            f"expected={sorted(expected_sentinels)} actual={sorted(comparisons)}"
        )

    layer_learning_rates = {str(layer): default_lr for layer in range(num_layers)}
    overrides: dict[str, dict[str, Any]] = {}
    audit_evidence: dict[str, dict[str, Any]] = {}
    default_run_id = run_by_lr[default_lr]

    for layer in sorted(expected_sentinels):
        comparison = dict(comparisons[layer])
        if (
            comparison.get("format") != COMPARISON_FORMAT
            or comparison.get("status") != "complete"
            or int(comparison.get("layer", -1)) != layer
        ):
            raise ValueError(f"Layer {layer} audit comparison is incomplete or mismatched")
        if comparison.get("config_sha256") != config_sha256:
            raise ValueError(
                f"Layer {layer} audit comparison does not belong to the frozen config"
            )
        recommended = comparison.get("recommended")
        if not isinstance(recommended, Mapping):
            raise ValueError(f"Layer {layer} audit comparison has no recommendation")
        recommended_lr = _canonical_learning_rate(
            recommended.get("learning_rate"), audited_candidates
        )
        recommended_run_id = str(recommended.get("run_id"))
        if run_by_lr[recommended_lr] != recommended_run_id:
            raise ValueError(
                f"Layer {layer} recommendation has inconsistent run ID and LR"
            )
        retained_run_ids = tuple(str(item) for item in comparison["retained_run_ids"])
        if recommended_run_id not in retained_run_ids:
            raise ValueError(f"Layer {layer} recommendation is not retained")

        default_retained = default_run_id in retained_run_ids
        if not default_retained:
            layer_learning_rates[str(layer)] = recommended_lr
            overrides[str(layer)] = {
                "learning_rate": recommended_lr,
                "run_id": recommended_run_id,
                "reason": "default_rejected_by_paired_one_se",
            }
        audit_evidence[str(layer)] = {
            "comparison_sha256": semantic_sha256(comparison),
            "config_sha256": config_sha256,
            "recommended_learning_rate": recommended_lr,
            "recommended_run_id": recommended_run_id,
            "retained_run_ids": list(retained_run_ids),
            "default_retained": default_retained,
        }

    policy: dict[str, Any] = {
        "format": POLICY_FORMAT,
        "status": "complete",
        "config_sha256": config_sha256,
        "profile_sha256": profile_sha256,
        "num_layers": num_layers,
        "learning_rate_candidates": list(candidates),
        "audited_learning_rate_candidates": list(audited_candidates),
        "excluded_learning_rate_candidates": list(excluded_candidates),
        "default_learning_rate": default_lr,
        "layer_learning_rates": layer_learning_rates,
        "overrides": overrides,
        "audit_evidence": audit_evidence,
    }
    policy["policy_sha256"] = semantic_sha256(policy)
    return policy


def validate_production_lr_policy(
    policy: Mapping[str, Any],
    *,
    config_sha256: str,
    profile_sha256: str,
    num_layers: int,
    learning_rate_candidates: Sequence[float],
) -> dict[int, float]:
    value = dict(policy)
    policy_sha256 = value.pop("policy_sha256", None)
    if policy_sha256 != semantic_sha256(value):
        raise ValueError("Production LR policy content hash mismatch")
    expected = {
        "format": POLICY_FORMAT,
        "status": "complete",
        "config_sha256": config_sha256,
        "profile_sha256": profile_sha256,
        "num_layers": num_layers,
    }
    mismatches = {
        key: {"expected": expected_value, "actual": value.get(key)}
        for key, expected_value in expected.items()
        if value.get(key) != expected_value
    }
    if mismatches:
        raise ValueError(f"Production LR policy identity mismatch: {mismatches}")

    candidates = tuple(float(item) for item in learning_rate_candidates)
    policy_candidates = tuple(float(item) for item in value["learning_rate_candidates"])
    if policy_candidates != candidates:
        raise ValueError("Production LR policy candidate set mismatch")
    audited_candidates = tuple(
        _canonical_learning_rate(item, candidates)
        for item in value["audited_learning_rate_candidates"]
    )
    excluded_candidates = tuple(
        _canonical_learning_rate(item, candidates)
        for item in value["excluded_learning_rate_candidates"]
    )
    if len(audited_candidates) < 2:
        raise ValueError("Production LR policy requires at least two audited candidates")
    if len(audited_candidates) != len(set(audited_candidates)):
        raise ValueError("Production LR policy has duplicate audited candidates")
    expected_excluded = tuple(
        candidate for candidate in candidates if candidate not in audited_candidates
    )
    if excluded_candidates != expected_excluded:
        raise ValueError("Production LR policy excluded candidate set mismatch")
    _canonical_learning_rate(value["default_learning_rate"], audited_candidates)

    layer_values = value.get("layer_learning_rates")
    if not isinstance(layer_values, Mapping):
        raise ValueError("Production LR policy has no layer mapping")
    expected_keys = {str(layer) for layer in range(num_layers)}
    if set(layer_values) != expected_keys:
        raise ValueError("Production LR policy must map every layer exactly once")
    resolved = {
        int(layer): _canonical_learning_rate(learning_rate, audited_candidates)
        for layer, learning_rate in layer_values.items()
    }

    evidence = value.get("audit_evidence")
    expected_sentinels = {str(layer) for layer in SENTINEL_LAYERS if layer < num_layers}
    if not isinstance(evidence, Mapping) or set(evidence) != expected_sentinels:
        raise ValueError("Production LR policy has incomplete sentinel audit evidence")
    return resolved
