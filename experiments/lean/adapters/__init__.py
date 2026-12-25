"""S5 target layout and shared S2-based Generated-LoRA Parameter Generator."""

from .target_layout import (
    DEFAULT_S5_TARGET_LAYOUT,
    S5_LEAN_CIRCUIT_MODULES,
    S5_PG_MAPPING,
    S5_TARGET_MAP,
    S5_TARGET_MODULES,
    S5TargetLayout,
    TargetModuleSpec,
    build_s5_target_layout,
)
from .config import S5BaseIdentity
from .runtime import S5HyperNet, load_s5_base_model
from .raw_weight import S5RawWeightCache, build_s5_raw_weight_cache
