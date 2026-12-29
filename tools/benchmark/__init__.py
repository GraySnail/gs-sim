"""CARLA UE5 A/B comparison and Config A/B/C bandwidth benchmark harness for gs-sim."""

from .carla_ab_harness import (
    CAMERA_CONFIGS,
    COLOR_FORMATS_BPP,
    GPU_STAGE_BUDGETS_MS,
    GT_CHANNELS_BPP,
    LINK_RATES_GBPS,
    VISUAL_FOCUS_AREAS,
    LockedABMetadata,
    compute_bandwidth_matrix,
    compute_config_bandwidth,
    generate_ab_comparison_report,
    render_markdown_report,
    validate_locked_metadata,
)

__all__ = [
    "CAMERA_CONFIGS",
    "COLOR_FORMATS_BPP",
    "GT_CHANNELS_BPP",
    "LINK_RATES_GBPS",
    "GPU_STAGE_BUDGETS_MS",
    "VISUAL_FOCUS_AREAS",
    "LockedABMetadata",
    "compute_config_bandwidth",
    "compute_bandwidth_matrix",
    "validate_locked_metadata",
    "generate_ab_comparison_report",
    "render_markdown_report",
]
