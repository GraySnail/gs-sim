"""Pure filesystem asset scanner, in-memory index, rebuildable index.json,
local licensed pack importer (with zip-slip & script guards), seeded query,
SHA-256 verification, and transitive dependency reverse-lookup.

Strictly zero SQLite or external database dependencies.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .schema import REQUIRED_USAGE_RIGHTS, validate_asset_metadata

LIBRARY_SCAFFOLD_DIRS: Tuple[str, ...] = (
    "incoming",
    "quarantine",
    "source/ambientcg",
    "source/polyhaven",
    "source/texturecan",
    "source/quaternius",
    "source/polypizza",
    "source/carla",
    "source/custom",
    "materials/asphalt",
    "materials/concrete",
    "materials/metal",
    "materials/glass",
    "materials/road_marking",
    "materials/vegetation",
    "decals/cracks",
    "decals/potholes",
    "decals/repairs",
    "decals/tire_marks",
    "decals/manholes",
    "models/buildings",
    "models/vehicles",
    "models/pedestrians",
    "models/vegetation",
    "models/traffic_signs",
    "models/traffic_lights",
    "models/street_furniture",
    "hdri",
    "physical_materials",
    "compiled",
    "manifests",
    "releases",
)

PUBLISHABLE_ROOTS: Tuple[str, ...] = (
    "materials",
    "decals",
    "models",
    "hdri",
    "physical_materials",
    "compiled",
)

FORBIDDEN_SCRIPT_EXTENSIONS = frozenset(
    {
        ".py",
        ".pyc",
        ".pyo",
        ".sh",
        ".bash",
        ".zsh",
        ".bat",
        ".cmd",
        ".ps1",
        ".exe",
        ".dll",
        ".so",
        ".dylib",
        ".js",
        ".vbs",
    }
)


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_metadata_content_digest(meta: Dict[str, Any]) -> str:
    canonical = json.dumps(
        {
            "files": meta.get("files", []),
            "dependencies": meta.get("dependencies", []),
            "rights": meta.get("rights", {}),
            "identity": meta.get("identity", {}),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def is_safe_relative_path(base_dir: Path, rel_path: str) -> Tuple[bool, Optional[Path], str]:
    """Reject empty paths, absolute paths, '..' segments, or symlinks escaping base_dir."""
    if not rel_path or not isinstance(rel_path, str):
        return False, None, "Empty or non-string relative path"
    norm = rel_path.replace("\\", "/")
    if norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":"):
        return False, None, f"Absolute path forbidden: {rel_path}"
    parts = [p for p in norm.split("/") if p]
    if any(p == ".." for p in parts):
        return False, None, f"Path escape '..' forbidden: {rel_path}"

    base_resolved = base_dir.resolve()
    walk = base_resolved
    for part in parts:
        walk = walk / part
        if walk.is_symlink():
            target = walk.resolve()
            try:
                target.relative_to(base_resolved)
            except ValueError:
                return False, None, f"Symlink escapes directory root: {rel_path}"

    resolved = (base_resolved / Path(*parts)).resolve()
    try:
        resolved.relative_to(base_resolved)
    except ValueError:
        return False, None, f"Resolved path escapes root: {rel_path}"
    return True, resolved, ""


def scaffold_library(root_dir: str | Path) -> Path:
    root = Path(root_dir)
    root.mkdir(parents=True, exist_ok=True)
    for rel in LIBRARY_SCAFFOLD_DIRS:
        (root / rel).mkdir(parents=True, exist_ok=True)
    return root


@dataclass
class IndexedAsset:
    asset_id: str
    revision: str
    rel_dir: str
    asset_json_rel: str
    content_digest: str
    metadata: Dict[str, Any]


@dataclass
class ScanIssue:
    code: str
    path: str
    message: str


@dataclass
class AssetIndex:
    schema_version: int = 1
    assets: Dict[Tuple[str, str], IndexedAsset] = field(default_factory=dict)
    issues: List[ScanIssue] = field(default_factory=list)

    def to_json_dict(self) -> Dict[str, Any]:
        entries = []
        for key in sorted(self.assets.keys()):
            a = self.assets[key]
            entries.append(
                {
                    "asset_id": a.asset_id,
                    "revision": a.revision,
                    "rel_dir": a.rel_dir,
                    "asset_json_rel": a.asset_json_rel,
                    "content_digest": a.content_digest,
                    "category": a.metadata["identity"]["category"],
                    "tags": a.metadata["identity"]["tags"],
                    "regions": a.metadata["identity"]["regions"],
                    "admission_status": a.metadata["production_quality"]["admission_status"],
                    "usage_rights": a.metadata["rights"]["usage_rights"],
                    "dependencies": a.metadata.get("dependencies", []),
                }
            )
        return {
            "schema_version": self.schema_version,
            "entry_count": len(entries),
            "entries": entries,
            "issues": [
                {"code": iss.code, "path": iss.path, "message": iss.message}
                for iss in self.issues
            ],
        }


def _detect_dependency_cycles(
    assets: Dict[Tuple[str, str], IndexedAsset]
) -> Set[Tuple[str, str]]:
    """Return all (asset_id, revision) nodes participating in or reaching a dependency cycle."""
    # Build lookup by asset_id -> latest revision if revision omitted
    latest_by_id: Dict[str, Tuple[str, str]] = {}
    for aid, rev in sorted(assets.keys()):
        latest_by_id[aid] = (aid, rev)

    adj: Dict[Tuple[str, str], List[Tuple[str, str]]] = {}
    for key, asset in assets.items():
        neighbors: List[Tuple[str, str]] = []
        for dep in asset.metadata.get("dependencies", []):
            dep_id = dep.get("asset_id")
            dep_rev = dep.get("revision")
            if dep_id and dep_rev and (dep_id, dep_rev) in assets:
                neighbors.append((dep_id, dep_rev))
            elif dep_id and dep_id in latest_by_id:
                neighbors.append(latest_by_id[dep_id])
        adj[key] = neighbors

    state: Dict[Tuple[str, str], int] = {}  # 0=unvisited, 1=visiting, 2=done
    cyclic: Set[Tuple[str, str]] = set()

    def dfs(u: Tuple[str, str], stack: List[Tuple[str, str]]) -> bool:
        state[u] = 1
        stack.append(u)
        found_cycle = False
        for v in adj.get(u, []):
            st = state.get(v, 0)
            if st == 1:
                idx = stack.index(v)
                for node in stack[idx:]:
                    cyclic.add(node)
                found_cycle = True
            elif st == 0:
                if dfs(v, stack):
                    found_cycle = True
            elif v in cyclic:
                cyclic.add(u)
                found_cycle = True
        stack.pop()
        state[u] = 2
        if found_cycle:
            cyclic.add(u)
        return found_cycle

    for node in sorted(assets.keys()):
        if state.get(node, 0) == 0:
            dfs(node, [])
    return cyclic


def scan_library(root_dir: str | Path) -> AssetIndex:
    """Scan publishable directories, validate all asset.json files, and detect conflicts/cycles."""
    root = Path(root_dir).resolve()
    index = AssetIndex()
    candidates: Dict[Tuple[str, str], IndexedAsset] = {}
    duplicate_conflicts: Set[Tuple[str, str]] = set()

    asset_json_paths: List[Path] = []
    for sub in PUBLISHABLE_ROOTS:
        sub_path = root / sub
        if not sub_path.is_dir():
            continue
        for dirpath, _dirnames, filenames in os.walk(sub_path):
            if "asset.json" in filenames:
                asset_json_paths.append(Path(dirpath) / "asset.json")

    for aj_path in sorted(asset_json_paths):
        rel_aj = aj_path.relative_to(root).as_posix()
        rev_dir = aj_path.parent
        rel_dir = rev_dir.relative_to(root).as_posix()

        try:
            meta = json.loads(aj_path.read_text(encoding="utf-8"))
        except Exception as exc:
            index.issues.append(ScanIssue("json_parse_error", rel_aj, str(exc)))
            continue

        ok, errs = validate_asset_metadata(meta)
        if not ok:
            index.issues.append(ScanIssue("schema_invalid", rel_aj, "; ".join(errs)))
            continue

        # Validate every referenced file is inside rev_dir and exists
        file_ok = True
        for fe in meta["files"]:
            safe, resolved, err = is_safe_relative_path(rev_dir, fe["path"])
            if not safe or resolved is None:
                index.issues.append(ScanIssue("path_escape", rel_aj, err))
                file_ok = False
                break
            if not resolved.is_file():
                index.issues.append(
                    ScanIssue("missing_file", rel_aj, f"Referenced file missing: {fe['path']}")
                )
                file_ok = False
                break
        if not file_ok:
            continue

        aid = meta["identity"]["asset_id"]
        rev = meta["identity"]["revision"]
        key = (aid, rev)
        digest = compute_metadata_content_digest(meta)

        if key in candidates:
            existing = candidates[key]
            if existing.content_digest != digest:
                duplicate_conflicts.add(key)
                index.issues.append(
                    ScanIssue(
                        "duplicate_id_mismatch",
                        rel_aj,
                        f"Duplicate ({aid}, {rev}) with mismatched content vs {existing.asset_json_rel}",
                    )
                )
            continue

        candidates[key] = IndexedAsset(
            asset_id=aid,
            revision=rev,
            rel_dir=rel_dir,
            asset_json_rel=rel_aj,
            content_digest=digest,
            metadata=meta,
        )

    for bad_key in duplicate_conflicts:
        candidates.pop(bad_key, None)

    cyclic_nodes = _detect_dependency_cycles(candidates)
    for node in sorted(cyclic_nodes):
        bad = candidates.pop(node)
        index.issues.append(
            ScanIssue(
                "dependency_cycle",
                bad.asset_json_rel,
                f"Dependency cycle detected involving ({node[0]}, {node[1]})",
            )
        )

    index.assets = candidates
    return index


def rebuild_index(root_dir: str | Path) -> AssetIndex:
    """Full filesystem rescan and atomic write of optional index.json cache."""
    root = Path(root_dir).resolve()
    idx = scan_library(root)
    idx_path = root / "index.json"
    tmp_path = root / f".index.json.tmp.{uuid.uuid4().hex}"
    tmp_path.write_text(json.dumps(idx.to_json_dict(), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, idx_path)
    return idx


def _try_load_cached_index(root: Path) -> Optional[AssetIndex]:
    """Load and validate cached index.json if present and up-to-date; return None if stale/corrupt."""
    idx_path = root / "index.json"
    if not idx_path.is_file():
        return None

    try:
        idx_mtime_ns = idx_path.stat().st_mtime_ns
        raw = json.loads(idx_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        return None
    entries = raw.get("entries")
    raw_issues = raw.get("issues", [])
    if not isinstance(entries, list) or not isinstance(raw_issues, list):
        return None
    if raw_issues:
        return None
    if "entry_count" in raw and raw["entry_count"] != len(entries):
        return None

    cached_aj_rels: Set[str] = set()
    for e in entries:
        if not isinstance(e, dict):
            return None
        aj_rel = e.get("asset_json_rel")
        if not isinstance(aj_rel, str) or not aj_rel:
            return None
        cached_aj_rels.add(aj_rel)
    if len(cached_aj_rels) != len(entries):
        return None

    # Check publishable root directory timestamps AND exact discovered asset.json path set
    # for additions/removals after index.json write (eliminates coarse-mtime race).
    discovered_aj_rels: Set[str] = set()
    for sub in PUBLISHABLE_ROOTS:
        sub_path = root / sub
        if not sub_path.is_dir():
            continue
        try:
            for dirpath, _dirnames, filenames in os.walk(sub_path):
                dp = Path(dirpath)
                if dp.stat().st_mtime_ns > idx_mtime_ns:
                    return None
                if "asset.json" in filenames:
                    discovered_aj_rels.add((dp / "asset.json").relative_to(root).as_posix())
        except OSError:
            return None

    if discovered_aj_rels != cached_aj_rels:
        return None

    cached = AssetIndex(schema_version=1)
    for e in entries:
        if not isinstance(e, dict):
            return None
        aid = e.get("asset_id")
        rev = e.get("revision")
        rel_dir = e.get("rel_dir")
        aj_rel = e.get("asset_json_rel")
        digest = e.get("content_digest")
        if not all(isinstance(v, str) and v for v in (aid, rev, rel_dir, aj_rel, digest)):
            return None

        safe, aj_path, _err = is_safe_relative_path(root, aj_rel)
        if not safe or aj_path is None or not aj_path.is_file():
            return None
        try:
            if aj_path.stat().st_mtime_ns > idx_mtime_ns:
                return None
            meta = json.loads(aj_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(meta, dict):
            return None
        if compute_metadata_content_digest(meta) != digest:
            return None

        cached.assets[(aid, rev)] = IndexedAsset(
            asset_id=aid,
            revision=rev,
            rel_dir=rel_dir,
            asset_json_rel=aj_rel,
            content_digest=digest,
            metadata=meta,
        )

    for iss in raw_issues:
        if isinstance(iss, dict):
            cached.issues.append(
                ScanIssue(
                    code=str(iss.get("code", "unknown")),
                    path=str(iss.get("path", "")),
                    message=str(iss.get("message", "")),
                )
            )
    return cached


def load_or_scan_index(root_dir: str | Path) -> AssetIndex:
    """Return cached index.json when valid and up-to-date, falling back to full filesystem scan."""
    root = Path(root_dir).resolve()
    cached = _try_load_cached_index(root)
    if cached is not None:
        return cached
    return scan_library(root)


def verify_asset_integrity(
    root_dir: str | Path, asset_id: str, revision: str
) -> Tuple[bool, List[str]]:
    """Re-verify SHA-256 digests and path safety on disk for a selected asset revision."""
    root = Path(root_dir).resolve()
    idx = scan_library(root)
    asset = idx.assets.get((asset_id, revision))
    if asset is None:
        return False, [f"Asset ({asset_id}, {revision}) not found in valid index"]

    rev_dir = root / asset.rel_dir
    errors: List[str] = []
    for fe in asset.metadata.get("files", []):
        safe, resolved, err = is_safe_relative_path(rev_dir, fe["path"])
        if not safe or resolved is None:
            errors.append(err)
            continue
        if not resolved.is_file():
            errors.append(f"Missing file: {fe['path']}")
            continue
        actual_sha = compute_file_sha256(resolved)
        if actual_sha != fe["sha256"]:
            errors.append(
                f"SHA-256 tamper/mismatch for '{fe['path']}': "
                f"expected {fe['sha256']}, got {actual_sha}"
            )
    return (len(errors) == 0), errors


def query_assets(
    root_dir: str | Path,
    *,
    category: Optional[str] = None,
    tags: Optional[Iterable[str]] = None,
    region: Optional[str] = None,
    required_rights: Optional[Iterable[str]] = None,
    admission_statuses: Optional[Iterable[str]] = None,
    strict_calibration: bool = False,
    seed: Optional[int] = None,
    limit: Optional[int] = None,
    verify_sha256: bool = True,
) -> Tuple[List[IndexedAsset], List[str]]:
    """Deterministically query assets with rights filtering, SHA-256 verification, and seeded selection."""
    root = Path(root_dir).resolve()
    idx = scan_library(root)
    req_tags = set(tags or [])
    req_rights = list(required_rights or ("bundle_with_map",))
    allowed_statuses = set(admission_statuses or ("offline_accepted", "runtime_accepted"))

    matched: List[IndexedAsset] = []
    rejected_notes: List[str] = []

    for key in sorted(idx.assets.keys()):
        asset = idx.assets[key]
        meta = asset.metadata
        ident = meta["identity"]
        pq = meta["production_quality"]
        ur = meta["rights"]["usage_rights"]

        if pq["admission_status"] not in allowed_statuses:
            continue
        if category and ident["category"] != category:
            continue
        if req_tags and not req_tags.issubset(set(ident.get("tags", []))):
            continue
        if region and region not in ident.get("regions", []) and "global" not in ident.get("regions", []):
            continue

        # Enforce all requested usage rights strictly ('allow' only; 'deny' or 'unverified' blocked)
        rights_ok = True
        for rk in req_rights:
            if ur.get(rk) != "allow":
                rights_ok = False
                rejected_notes.append(
                    f"Excluded ({asset.asset_id}, {asset.revision}): right '{rk}' is '{ur.get(rk)}'"
                )
                break
        if not rights_ok:
            continue

        if strict_calibration:
            basis = meta["sensor_physics"].get("measurement_basis")
            if basis != "measured":
                rejected_notes.append(
                    f"Excluded ({asset.asset_id}, {asset.revision}): strict_calibration requires "
                    f"measured sensor_physics, got '{basis}'"
                )
                continue

        if verify_sha256:
            ok, errs = verify_asset_integrity(root, asset.asset_id, asset.revision)
            if not ok:
                rejected_notes.append(
                    f"Excluded ({asset.asset_id}, {asset.revision}): integrity failed: {'; '.join(errs)}"
                )
                continue

        matched.append(asset)

    # Deterministic seeded selection / permutation
    if seed is not None and len(matched) > 1:
        rng = random.Random(int(seed))
        matched = list(matched)
        rng.shuffle(matched)

    if limit is not None and limit >= 0:
        matched = matched[:limit]

    return matched, rejected_notes


def reverse_lookup(
    root_dir: str | Path,
    target_asset_id: str,
    target_revision: Optional[str] = None,
    *,
    check_delivery_right: Optional[str] = None,
    map_dirs: Optional[Iterable[str | Path]] = None,
) -> Dict[str, Any]:
    """Transitive reverse-dependency lookup (e.g. restricted texture -> merged atlas -> map)."""
    root = Path(root_dir).resolve()
    idx = scan_library(root)

    # Build reverse adjacency: dep_key -> list of dependent_keys
    rev_adj: Dict[Tuple[str, str], List[Tuple[str, str]]] = {}
    rev_by_id: Dict[str, List[Tuple[str, str]]] = {}
    for key, asset in idx.assets.items():
        for dep in asset.metadata.get("dependencies", []):
            did = dep.get("asset_id")
            drev = dep.get("revision")
            if did:
                rev_by_id.setdefault(did, []).append(key)
                if drev:
                    rev_adj.setdefault((did, drev), []).append(key)

    seed_keys: List[Tuple[str, str]] = []
    for k in sorted(idx.assets.keys()):
        if k[0] == target_asset_id and (target_revision is None or k[1] == target_revision):
            seed_keys.append(k)

    # BFS over transitive dependents
    visited: Set[Tuple[str, str]] = set(seed_keys)
    queue: List[Tuple[str, str]] = list(seed_keys)
    affected_assets: List[Dict[str, Any]] = []

    while queue:
        cur = queue.pop(0)
        dependents = set(rev_adj.get(cur, [])) | set(rev_by_id.get(cur[0], []))
        for nxt in sorted(dependents):
            if nxt in visited:
                continue
            visited.add(nxt)
            queue.append(nxt)
            a = idx.assets[nxt]
            affected_assets.append(
                {
                    "asset_id": a.asset_id,
                    "revision": a.revision,
                    "category": a.metadata["identity"]["category"],
                    "rel_dir": a.rel_dir,
                }
            )

    affected_ids = {k[0] for k in visited}
    sha_to_affected_ids: Dict[str, Set[str]] = {}
    for k in visited:
        a = idx.assets.get(k)
        if a is None:
            continue
        for fe in a.metadata.get("files", []):
            sha = fe.get("sha256")
            if isinstance(sha, str) and sha:
                sha_to_affected_ids.setdefault(sha, set()).add(a.asset_id)

    def _collect_refs_from_path(path_str: str, refs_out: Set[str]) -> None:
        parts = Path(path_str.replace("\\", "/")).parts
        for part in parts:
            if part in affected_ids:
                refs_out.add(part)
        stem = Path(path_str).stem
        if stem in affected_ids:
            refs_out.add(stem)

    affected_maps: List[Dict[str, Any]] = []
    for md in map_dirs or []:
        md_path = Path(md)
        mp = md_path / "map.json"
        if not mp.is_file():
            continue
        try:
            mj = json.loads(mp.read_text(encoding="utf-8"))
        except Exception:
            continue
        refs: Set[str] = set()
        # 1) Legacy / synthetic map.json "assets" list
        for entry in mj.get("assets", []):
            if isinstance(entry, dict) and entry.get("asset_id"):
                refs.add(entry["asset_id"])
            elif isinstance(entry, str):
                refs.add(entry)
        # 2) Real asset_compiler map.json "deduplicated_assets"
        for entry in mj.get("deduplicated_assets", []):
            if isinstance(entry, dict):
                if entry.get("asset_id"):
                    refs.add(str(entry["asset_id"]))
                sha = entry.get("sha256")
                if isinstance(sha, str) and sha in sha_to_affected_ids:
                    refs.update(sha_to_affected_ids[sha])
                for pkey in ("canonical_path", "path"):
                    pval = entry.get(pkey)
                    if isinstance(pval, str) and pval:
                        _collect_refs_from_path(pval, refs)
            elif isinstance(entry, str):
                refs.add(entry)
                _collect_refs_from_path(entry, refs)
        # 3) Real asset_compiler map.json "files" manifest
        for entry in mj.get("files", []):
            if isinstance(entry, dict):
                if entry.get("asset_id"):
                    refs.add(str(entry["asset_id"]))
                sha = entry.get("sha256")
                if isinstance(sha, str) and sha in sha_to_affected_ids:
                    refs.update(sha_to_affected_ids[sha])
                pval = entry.get("path")
                if isinstance(pval, str) and pval:
                    _collect_refs_from_path(pval, refs)
            elif isinstance(entry, str):
                _collect_refs_from_path(entry, refs)
        # 4) Optional bundled_assets_manifest.json inside packaged map assets/
        bm_path = md_path / "assets" / "bundled_assets_manifest.json"
        if bm_path.is_file():
            try:
                bm = json.loads(bm_path.read_text(encoding="utf-8"))
                for entry in bm.get("bundled_assets", []):
                    if isinstance(entry, dict) and entry.get("asset_id"):
                        refs.add(str(entry["asset_id"]))
            except Exception:
                pass

        overlap = sorted(affected_ids & refs)
        if overlap:
            affected_maps.append(
                {
                    "map_id": mj.get("map_id", md_path.name),
                    "map_dir": str(md),
                    "matched_asset_ids": overlap,
                }
            )

    delivery_conflicts: List[Dict[str, Any]] = []
    if check_delivery_right:
        for sk in seed_keys:
            src_asset = idx.assets[sk]
            rval = src_asset.metadata["rights"]["usage_rights"].get(check_delivery_right)
            if rval != "allow":
                delivery_conflicts.append(
                    {
                        "source_asset_id": sk[0],
                        "source_revision": sk[1],
                        "right": check_delivery_right,
                        "value": rval,
                        "blocked_dependents": [a["asset_id"] for a in affected_assets],
                        "blocked_maps": [m["map_id"] for m in affected_maps],
                    }
                )

    return {
        "target_asset_id": target_asset_id,
        "target_revision": target_revision,
        "matched_sources": [{"asset_id": k[0], "revision": k[1]} for k in seed_keys],
        "affected_assets": affected_assets,
        "affected_maps": affected_maps,
        "delivery_conflicts": delivery_conflicts,
    }


def _has_forbidden_script(filename: str) -> bool:
    return Path(filename).suffix.lower() in FORBIDDEN_SCRIPT_EXTENSIONS


def import_local_pack(
    root_dir: str | Path,
    pack_path: str | Path,
    metadata: Dict[str, Any],
    *,
    category_subdir: str = "materials/asphalt",
) -> Tuple[bool, Dict[str, Any]]:
    """Import a local licensed zip or directory with zip-slip guard, script rejection,
    SHA-256 computation, 7-group validation, and atomic non-overwriting revisioning.
    """
    root = Path(root_dir).resolve()
    scaffold_library(root)
    src = Path(pack_path)
    if not src.exists():
        return False, {"error": f"Source pack does not exist: {pack_path}"}

    ident = metadata.get("identity", {})
    asset_id = ident.get("asset_id")
    revision = ident.get("revision")
    if not asset_id or not revision:
        return False, {"error": "Metadata identity.asset_id and identity.revision are required"}

    target_base_safe, target_base, path_err = is_safe_relative_path(root, category_subdir)
    if not target_base_safe or target_base is None:
        return False, {"error": f"Invalid category_subdir: {path_err}"}

    dest_dir = target_base / asset_id / revision
    if dest_dir.exists():
        return False, {
            "error": (
                f"Revision already exists at '{dest_dir.relative_to(root).as_posix()}'; "
                "atomic revisioning forbids overwriting existing revisions"
            )
        }

    stage_dir = root / "incoming" / f"stage_{asset_id}_{revision}_{uuid.uuid4().hex[:8]}"
    stage_dir.mkdir(parents=True, exist_ok=True)

    def quarantine_and_fail(code: str, msg: str) -> Tuple[bool, Dict[str, Any]]:
        q_dir = root / "quarantine" / f"{asset_id}_{revision}_{uuid.uuid4().hex[:8]}"
        q_dir.mkdir(parents=True, exist_ok=True)
        (q_dir / "quarantine_reason.json").write_text(
            json.dumps({"code": code, "message": msg, "source": str(pack_path)}, indent=2) + "\n",
            encoding="utf-8",
        )
        shutil.rmtree(stage_dir, ignore_errors=True)
        return False, {"error_code": code, "error": msg, "quarantine_dir": str(q_dir)}

    try:
        extracted_files: List[Path] = []
        if src.is_file() and src.suffix.lower() == ".zip":
            with zipfile.ZipFile(src, "r") as zf:
                for info in zf.infolist():
                    member = info.filename
                    if member.endswith("/"):
                        continue
                    # Strict Zip-Slip rejection BEFORE extracting any bytes!
                    safe, dst_file, err = is_safe_relative_path(stage_dir, member)
                    if not safe or dst_file is None:
                        return quarantine_and_fail("zip_slip_rejected", f"Zip-slip blocked: {member} ({err})")
                    if _has_forbidden_script(member):
                        return quarantine_and_fail(
                            "bundled_script_rejected",
                            f"Forbidden bundled script rejected in archive: {member}",
                        )
                    dst_file.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info, "r") as zsrc, dst_file.open("wb") as zdst:
                        shutil.copyfileobj(zsrc, zdst)
                    extracted_files.append(dst_file)
        elif src.is_dir():
            for dp, _dn, fnames in os.walk(src):
                for fn in sorted(fnames):
                    sp = Path(dp) / fn
                    rel = sp.relative_to(src).as_posix()
                    if sp.is_symlink():
                        return quarantine_and_fail("symlink_rejected", f"Symlink rejected in import: {rel}")
                    if _has_forbidden_script(rel):
                        return quarantine_and_fail(
                            "bundled_script_rejected",
                            f"Forbidden bundled script rejected in import: {rel}",
                        )
                    safe, dst_file, err = is_safe_relative_path(stage_dir, rel)
                    if not safe or dst_file is None:
                        return quarantine_and_fail("path_escape", err)
                    dst_file.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(sp, dst_file)
                    extracted_files.append(dst_file)
        else:
            return quarantine_and_fail("unsupported_pack", f"Unsupported pack input: {pack_path}")

        if not extracted_files:
            return quarantine_and_fail("empty_pack", "Imported pack contains no files")

        # Populate files list with real byte sizes and SHA-256 digests
        file_entries: List[Dict[str, Any]] = []
        total_bytes = 0
        agg_hash = hashlib.sha256()
        for fp in sorted(extracted_files):
            rel = fp.relative_to(stage_dir).as_posix()
            if rel == "asset.json":
                continue
            sha = compute_file_sha256(fp)
            sz = fp.stat().st_size
            total_bytes += sz
            agg_hash.update(f"{rel}:{sha}\n".encode("utf-8"))
            file_entries.append(
                {
                    "path": rel,
                    "role": "asset_file",
                    "size_bytes": sz,
                    "sha256": sha,
                }
            )

        final_meta = json.loads(json.dumps(metadata))
        final_meta["files"] = file_entries
        final_meta.setdefault("source", {})
        final_meta["source"]["file_size_bytes"] = total_bytes
        final_meta["source"]["local_sha256"] = agg_hash.hexdigest()

        ok, errs = validate_asset_metadata(final_meta)
        if not ok:
            return quarantine_and_fail("schema_invalid", "; ".join(errs))

        (stage_dir / "asset.json").write_text(
            json.dumps(final_meta, indent=2) + "\n", encoding="utf-8"
        )

        # Atomic publish into new revision directory
        dest_dir.parent.mkdir(parents=True, exist_ok=True)
        if dest_dir.exists():
            return quarantine_and_fail("revision_exists", f"Revision {revision} already exists")
        os.replace(stage_dir, dest_dir)

        rebuild_index(root)
        return True, {
            "asset_id": asset_id,
            "revision": revision,
            "published_dir": dest_dir.relative_to(root).as_posix(),
            "file_count": len(file_entries),
            "local_sha256": final_meta["source"]["local_sha256"],
        }
    except Exception as exc:
        return quarantine_and_fail("import_exception", str(exc))
