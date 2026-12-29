"""Strict schema validation for asset.json (7 metadata groups + 6-way usage rights)."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

REQUIRED_METADATA_GROUPS: Tuple[str, ...] = (
    "source",
    "rights",
    "identity",
    "scale_placement",
    "appearance_geometry",
    "sensor_physics",
    "production_quality",
)

REQUIRED_USAGE_RIGHTS: Tuple[str, ...] = (
    "download",
    "modify",
    "commercial_use",
    "send_preview_external",
    "bundle_with_map",
    "standalone_source_delivery",
)

VALID_RIGHT_VALUES = frozenset({"allow", "deny", "unverified"})

VALID_ADMISSION_STATUSES = frozenset(
    {
        "candidate",
        "source_archived",
        "pending_acceptance",
        "offline_accepted",
        "runtime_accepted",
        "quarantined",
        "deprecated",
    }
)

GROUP_REQUIRED_FIELDS: Dict[str, Tuple[str, ...]] = {
    "source": (
        "platform",
        "external_id",
        "detail_url",
        "author",
        "acquired_at",
        "source_version",
        "variant",
        "format",
        "file_size_bytes",
        "source_digest",
        "local_sha256",
    ),
    "rights": (
        "license_name",
        "license_version",
        "terms_url",
        "evidence_ref",
        "usage_rights",
        "obligations",
        "restrictions",
        "review_record",
    ),
    "identity": (
        "asset_id",
        "revision",
        "parent_asset_id",
        "part_id",
        "category",
        "tags",
        "creation_method",
        "regions",
        "intended_uses",
    ),
    "scale_placement": (
        "unit",
        "coord_frame",
        "bbox_m",
        "pivot",
        "anchors",
        "clearance_m",
        "physical_coverage_m",
    ),
    "appearance_geometry": (
        "texture_channels",
        "color_spaces",
        "normal_convention",
        "tileable_axes",
        "lod_triangles",
        "material_slots",
        "texture_budget_mb",
    ),
    "sensor_physics": (
        "physical_material_id",
        "physical_material_version",
        "semantic_class_id",
        "sensor_visibility_mask",
        "collision_proxy",
        "ranging_proxy",
        "measurement_basis",
        "validation_scope",
    ),
    "production_quality": (
        "recipe",
        "tool_versions",
        "input_digests",
        "output_digests",
        "check_results",
        "failure_reasons",
        "admission_status",
        "superseded_by",
    ),
}


def validate_asset_metadata(data: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Validate all 7 metadata groups, 6-way usage rights, files, and dependencies."""
    errors: List[str] = []
    if not isinstance(data, dict):
        return False, ["asset.json root must be a JSON object"]

    if data.get("schema_version") != 1:
        errors.append(f"schema_version must be 1, got {data.get('schema_version')!r}")

    for group in REQUIRED_METADATA_GROUPS:
        gval = data.get(group)
        if not isinstance(gval, dict):
            errors.append(f"Missing or invalid metadata group '{group}'")
            continue
        for field in GROUP_REQUIRED_FIELDS[group]:
            if field not in gval:
                errors.append(f"Group '{group}' missing required field '{field}'")

    # Validate 6-way usage rights strictly
    rights = data.get("rights")
    if isinstance(rights, dict):
        ur = rights.get("usage_rights")
        if not isinstance(ur, dict):
            errors.append("rights.usage_rights must be an object with all 6 usage rights")
        else:
            for rk in REQUIRED_USAGE_RIGHTS:
                if rk not in ur:
                    errors.append(f"rights.usage_rights missing required key '{rk}'")
                elif ur[rk] not in VALID_RIGHT_VALUES:
                    errors.append(
                        f"rights.usage_rights.{rk} must be one of "
                        f"{sorted(VALID_RIGHT_VALUES)}, got {ur[rk]!r}"
                    )

    # Validate identity fields
    ident = data.get("identity")
    if isinstance(ident, dict):
        if not isinstance(ident.get("asset_id"), str) or not ident["asset_id"].strip():
            errors.append("identity.asset_id must be a non-empty string")
        if not isinstance(ident.get("revision"), str) or not ident["revision"].strip():
            errors.append("identity.revision must be a non-empty string")
        if not isinstance(ident.get("tags"), list):
            errors.append("identity.tags must be a list")

    # Validate scale_placement unit & coordinate frame
    sp = data.get("scale_placement")
    if isinstance(sp, dict):
        if sp.get("unit") != "meters":
            errors.append(f"scale_placement.unit must be 'meters', got {sp.get('unit')!r}")
        if sp.get("coord_frame") != "enu":
            errors.append(f"scale_placement.coord_frame must be 'enu', got {sp.get('coord_frame')!r}")

    # Validate admission_status
    pq = data.get("production_quality")
    if isinstance(pq, dict):
        status = pq.get("admission_status")
        if status not in VALID_ADMISSION_STATUSES:
            errors.append(
                f"production_quality.admission_status '{status}' not in "
                f"{sorted(VALID_ADMISSION_STATUSES)}"
            )

    # Validate files list
    files = data.get("files")
    if not isinstance(files, list) or len(files) == 0:
        errors.append("files must be a non-empty list of file entries")
    else:
        for i, fe in enumerate(files):
            if not isinstance(fe, dict):
                errors.append(f"files[{i}] must be an object")
                continue
            for req in ("path", "role", "size_bytes", "sha256"):
                if req not in fe:
                    errors.append(f"files[{i}] missing required field '{req}'")
            sha = fe.get("sha256", "")
            if not isinstance(sha, str) or len(sha) != 64:
                errors.append(f"files[{i}].sha256 must be a 64-char hex digest")

    # Validate optional dependencies list
    deps = data.get("dependencies", [])
    if not isinstance(deps, list):
        errors.append("dependencies must be a list")
    else:
        for i, dep in enumerate(deps):
            if not isinstance(dep, dict) or not dep.get("asset_id"):
                errors.append(f"dependencies[{i}] must be an object with 'asset_id'")

    return (len(errors) == 0), errors


def make_asset_metadata_template(
    *,
    asset_id: str,
    revision: str = "r1",
    category: str = "asphalt",
    platform: str = "custom",
    external_id: str = "",
    license_name: str = "CC0",
    license_version: str = "1.0",
    usage_rights: Dict[str, str] | None = None,
    tags: List[str] | None = None,
    regions: List[str] | None = None,
    files: List[Dict[str, Any]] | None = None,
    dependencies: List[Dict[str, Any]] | None = None,
    admission_status: str = "offline_accepted",
    measurement_basis: str = "measured",
    local_sha256: str = "",
) -> Dict[str, Any]:
    """Construct a complete, schema-compliant asset.json dictionary."""
    ur = {k: "allow" for k in REQUIRED_USAGE_RIGHTS}
    if usage_rights:
        ur.update(usage_rights)

    return {
        "schema_version": 1,
        "source": {
            "platform": platform,
            "external_id": external_id or asset_id,
            "detail_url": f"https://example.invalid/{platform}/{external_id or asset_id}",
            "author": "gs-sim",
            "acquired_at": "2026-01-01T00:00:00Z",
            "source_version": revision,
            "variant": "2K",
            "format": "png",
            "file_size_bytes": sum(int(f.get("size_bytes", 0)) for f in (files or [])),
            "source_digest": local_sha256 or ("0" * 64),
            "local_sha256": local_sha256 or ("0" * 64),
        },
        "rights": {
            "license_name": license_name,
            "license_version": license_version,
            "terms_url": "https://creativecommons.org/publicdomain/zero/1.0/",
            "evidence_ref": "manifests/license_evidence.json",
            "usage_rights": ur,
            "obligations": [],
            "restrictions": [],
            "review_record": {"reviewer": "offline-policy", "status": "approved"},
        },
        "identity": {
            "asset_id": asset_id,
            "revision": revision,
            "parent_asset_id": None,
            "part_id": 1,
            "category": category,
            "tags": list(tags or [category]),
            "creation_method": "photogrammetry",
            "regions": list(regions or ["global"]),
            "intended_uses": ["level2_map_generation"],
        },
        "scale_placement": {
            "unit": "meters",
            "coord_frame": "enu",
            "bbox_m": [4.0, 4.0, 0.01],
            "pivot": [0.0, 0.0, 0.0],
            "anchors": [],
            "clearance_m": 0.0,
            "physical_coverage_m": [4.0, 4.0],
        },
        "appearance_geometry": {
            "texture_channels": ["BaseColor", "Normal", "Roughness"],
            "color_spaces": {"BaseColor": "sRGB", "Normal": "linear", "Roughness": "linear"},
            "normal_convention": "opengl_y_up",
            "tileable_axes": ["x", "y"],
            "lod_triangles": {"LOD0": 0},
            "material_slots": 1,
            "texture_budget_mb": 4.0,
        },
        "sensor_physics": {
            "physical_material_id": 1,
            "physical_material_version": "1.0",
            "semantic_class_id": 1,
            "sensor_visibility_mask": ["camera", "lidar", "radar"],
            "collision_proxy": "none",
            "ranging_proxy": "none",
            "measurement_basis": measurement_basis,
            "validation_scope": ["offline_visual", "lidar_reflectivity"],
        },
        "production_quality": {
            "recipe": "standard_pbr_v1",
            "tool_versions": {"asset_manager": "1.0.0"},
            "input_digests": {},
            "output_digests": {},
            "check_results": {"schema": "pass", "integrity": "pass"},
            "failure_reasons": [],
            "admission_status": admission_status,
            "superseded_by": None,
        },
        "files": list(files or []),
        "dependencies": list(dependencies or []),
    }
