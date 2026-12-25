from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class DatasetSplitSpec:
    name: str
    path_suffix: str
    fingerprint: str
    rows: int
    puzzles: int


@dataclass(frozen=True)
class ExperimentProfile:
    profile_id: str
    format_version: str
    source_kind: str
    source_step: int
    source_run_name: str | None
    source_run_kind: str | None
    source_data_batches_sha256: str | None
    source_data_permutation_sha256: str | None
    train_splits: tuple[DatasetSplitSpec, ...]
    train_rows: int
    train_puzzles: int
    dev_path_suffix: str
    dev_fingerprint: str
    dev_rows: int
    dev_puzzles: int
    max_steps: int
    milestone_steps: tuple[int, ...]
    protocol_kind: str
    pair_count_distribution: tuple[tuple[int, int], ...] = ()
    expected_event_count: int | None = None
    source_run_max_steps: int | None = None
    source_run_max_epochs: int = 1
    data_seed: int = 24
    micro_row_batch: int = 8
    global_row_batch: int = 256
    train_epochs: int = 1
    rows_per_logical_epoch: int | None = None
    schedule_sha256: str | None = None
    hf_artifact_sha256: tuple[tuple[str, str], ...] = ()
    hf_aggregate_sha256: str | None = None
    tokenizer_config_sha256: str | None = None
    token_mapping_sha256: str | None = None

    @property
    def expected_source_run_max_steps(self) -> int:
        return (
            self.source_step
            if self.source_run_max_steps is None
            else self.source_run_max_steps
        )

    @property
    def expected_source_run_max_epochs(self) -> int:
        return self.source_run_max_epochs


K8_PROFILE = ExperimentProfile(
    profile_id="k8_fullft_step1400",
    format_version="nvarc_pg_k8_v1",
    source_kind="nvarc_full_ft_k8",
    source_step=1400,
    source_run_name=None,
    source_run_kind=None,
    source_data_batches_sha256=None,
    source_data_permutation_sha256=None,
    train_splits=(
        DatasetSplitSpec(
            name="train_k8",
            path_suffix="/train_k8",
            fingerprint="",
            rows=378_549,
            puzzles=47_337,
        ),
    ),
    train_rows=378_549,
    train_puzzles=47_337,
    dev_path_suffix="/view_holdout",
    dev_fingerprint="",
    dev_rows=47_137,
    dev_puzzles=47_137,
    max_steps=1_478,
    milestone_steps=(0, 148, 370, 739, 1109, 1478),
    protocol_kind="arc_agi2_internal",
    micro_row_batch=1,
)


ARC1_REARC8_S42_STEP130_PROFILE = ExperimentProfile(
    profile_id="arc1_rearc8_s42_step130",
    format_version="nvarc_pg_arc1_rearc8_s42_step130_v1",
    source_kind="nvarc_rearc8_s42_fullft",
    source_step=130,
    source_run_name=None,
    source_run_kind=None,
    source_data_batches_sha256=None,
    source_data_permutation_sha256=None,
    train_splits=(
        DatasetSplitSpec(
            "rearc8_pg_s24_excl_base_s42_v1",
            "/rearc8_pg_s24_excl_base_s42_v1/hf/train",
            "",
            3_200,
            400,
        ),
    ),
    train_rows=3_200,
    train_puzzles=400,
    dev_path_suffix="",
    dev_fingerprint="",
    dev_rows=0,
    dev_puzzles=0,
    max_steps=650,
    milestone_steps=(130, 260, 390, 520, 650),
    protocol_kind="arc_agi1_public_validation",
    pair_count_distribution=((6, 1_574), (7, 1_626)),
    expected_event_count=20_826,
    source_run_max_steps=650,
    source_run_max_epochs=50,
    data_seed=42,
    micro_row_batch=32,
    train_epochs=50,
    rows_per_logical_epoch=3_328,
    schedule_sha256=(
        "2a98e42bb28f5be78e6c48d852d461d84b2ad4f3980100043ac3c2582f650868"
    ),
)

def _bound(profile: ExperimentProfile) -> ExperimentProfile:
    if profile != ARC1_REARC8_S42_STEP130_PROFILE:
        return profile
    import json
    import os
    from pathlib import Path

    path = Path(os.environ.get("HC_ROOT", ".")) / "outputs/arc_base.json"
    if not path.is_file():
        raise FileNotFoundError(f"Run bind_inputs.py on this workspace first: {path}")
    identity = json.loads(path.read_text(encoding="utf-8"))
    if not identity.get("expected_files"):
        raise ValueError("Empty base model identity")
    return replace(profile,
                   hf_artifact_sha256=tuple(sorted(identity["expected_files"].items())),
                   hf_aggregate_sha256=identity["aggregate_sha256"],
                   tokenizer_config_sha256=identity["tokenizer_config_sha256"],
                   token_mapping_sha256=identity["token_mapping_sha256"])


PROFILES = {
    profile.format_version: profile
    for profile in (
        K8_PROFILE,
        ARC1_REARC8_S42_STEP130_PROFILE,
    )
}
PROFILES_BY_ID = {profile.profile_id: profile for profile in PROFILES.values()}


def profile_for_format(format_version: str) -> ExperimentProfile:
    try:
        return _bound(PROFILES[format_version])
    except KeyError as error:
        raise ValueError(f"Unknown NVARC PG format_version: {format_version!r}") from error


def profile_for_id(profile_id: str) -> ExperimentProfile:
    try:
        return _bound(PROFILES_BY_ID[profile_id])
    except KeyError as error:
        raise ValueError(f"Unknown NVARC PG profile_id: {profile_id!r}") from error
