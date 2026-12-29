"""Offline filesystem-backed Asset Library Manager for gs-sim (zero SQLite/DB dependencies)."""

from .schema import (
    REQUIRED_METADATA_GROUPS,
    REQUIRED_USAGE_RIGHTS,
    VALID_RIGHT_VALUES,
    validate_asset_metadata,
)
from .indexer import (
    AssetIndex,
    import_local_pack,
    load_or_scan_index,
    query_assets,
    rebuild_index,
    reverse_lookup,
    scaffold_library,
    scan_library,
    verify_asset_integrity,
)
from .downloader import AmbientCGClient, PolyHavenClient

__all__ = [
    "REQUIRED_METADATA_GROUPS",
    "REQUIRED_USAGE_RIGHTS",
    "VALID_RIGHT_VALUES",
    "validate_asset_metadata",
    "AssetIndex",
    "scaffold_library",
    "scan_library",
    "rebuild_index",
    "load_or_scan_index",
    "verify_asset_integrity",
    "query_assets",
    "reverse_lookup",
    "import_local_pack",
    "AmbientCGClient",
    "PolyHavenClient",
]
