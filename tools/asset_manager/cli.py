#!/usr/bin/env python3
"""Offline Asset Library Manager CLI for gs-sim (pure filesystem, zero SQLite/DB)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.asset_manager.downloader import AmbientCGClient, PolyHavenClient
from tools.asset_manager.indexer import (
    import_local_pack,
    query_assets,
    rebuild_index,
    reverse_lookup,
    scaffold_library,
    scan_library,
    verify_asset_integrity,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="gs-sim Offline Asset Library Manager")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_scaf = sub.add_parser("scaffold", help="Scaffold full asset_library/ directory tree")
    p_scaf.add_argument("--root", required=True)

    p_scan = sub.add_parser("scan", help="Scan library into memory and report assets & issues")
    p_scan.add_argument("--root", required=True)

    p_reb = sub.add_parser("rebuild-index", help="Rescan library and rebuild index.json")
    p_reb.add_argument("--root", required=True)

    p_imp = sub.add_parser("import-local", help="Import local licensed zip/dir with validation")
    p_imp.add_argument("--root", required=True)
    p_imp.add_argument("--pack", required=True)
    p_imp.add_argument("--metadata", required=True, help="Path to asset metadata JSON")
    p_imp.add_argument("--subdir", default="materials/asphalt")

    p_q = sub.add_parser("query", help="Deterministic seeded asset query")
    p_q.add_argument("--root", required=True)
    p_q.add_argument("--category", default=None)
    p_q.add_argument("--tag", action="append", default=[])
    p_q.add_argument("--region", default=None)
    p_q.add_argument("--right", action="append", default=[])
    p_q.add_argument("--seed", type=int, default=None)
    p_q.add_argument("--limit", type=int, default=None)
    p_q.add_argument("--strict-calibration", action="store_true")

    p_ver = sub.add_parser("verify", help="Verify SHA-256 integrity of an asset revision")
    p_ver.add_argument("--root", required=True)
    p_ver.add_argument("--asset-id", required=True)
    p_ver.add_argument("--revision", required=True)

    p_rev = sub.add_parser("reverse-lookup", help="Reverse dependency lookup for an asset")
    p_rev.add_argument("--root", required=True)
    p_rev.add_argument("--asset-id", required=True)
    p_rev.add_argument("--revision", default=None)
    p_rev.add_argument("--check-right", default=None)
    p_rev.add_argument("--map-dir", action="append", default=[])

    p_dl = sub.add_parser("download", help="Download asset from ambientCG or Poly Haven")
    p_dl.add_argument("--root", required=True)
    p_dl.add_argument("--platform", choices=["ambientcg", "polyhaven"], required=True)
    p_dl.add_argument("--id", required=True)
    p_dl.add_argument("--resolution", default="2K")
    p_dl.add_argument("--format", default="PNG")

    args = parser.parse_args(argv)

    if args.cmd == "scaffold":
        p = scaffold_library(args.root)
        print(json.dumps({"status": "ok", "root": str(p)}, indent=2))
        return 0

    if args.cmd == "scan":
        idx = scan_library(args.root)
        print(json.dumps(idx.to_json_dict(), indent=2))
        return 0

    if args.cmd == "rebuild-index":
        idx = rebuild_index(args.root)
        print(json.dumps(idx.to_json_dict(), indent=2))
        return 0

    if args.cmd == "import-local":
        meta = json.loads(Path(args.metadata).read_text(encoding="utf-8"))
        ok, res = import_local_pack(args.root, args.pack, meta, category_subdir=args.subdir)
        print(json.dumps({"status": "ok" if ok else "error", **res}, indent=2))
        return 0 if ok else 1

    if args.cmd == "query":
        matched, notes = query_assets(
            args.root,
            category=args.category,
            tags=args.tag or None,
            region=args.region,
            required_rights=args.right or None,
            strict_calibration=args.strict_calibration,
            seed=args.seed,
            limit=args.limit,
        )
        out = {
            "status": "ok",
            "count": len(matched),
            "results": [
                {
                    "asset_id": a.asset_id,
                    "revision": a.revision,
                    "rel_dir": a.rel_dir,
                    "category": a.metadata["identity"]["category"],
                }
                for a in matched
            ],
            "notes": notes,
        }
        print(json.dumps(out, indent=2))
        return 0

    if args.cmd == "verify":
        ok, errs = verify_asset_integrity(args.root, args.asset_id, args.revision)
        print(json.dumps({"status": "ok" if ok else "error", "errors": errs}, indent=2))
        return 0 if ok else 1

    if args.cmd == "reverse-lookup":
        res = reverse_lookup(
            args.root,
            args.asset_id,
            args.revision,
            check_delivery_right=args.check_right,
            map_dirs=args.map_dir,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "download":
        if args.platform == "ambientcg":
            rec = AmbientCGClient().sync_asset(
                args.root, args.id, resolution=args.resolution, file_format=args.format
            )
        else:
            rec = PolyHavenClient().sync_asset(
                args.root, args.id, format_key=args.format.lower(), resolution=args.resolution.lower()
            )
        print(json.dumps({"status": "ok", **rec}, indent=2))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
