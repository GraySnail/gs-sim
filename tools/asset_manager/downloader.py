"""ambientCG API v3 and Poly Haven API downloader clients with backoff, Range resume,
version-change guard, SHA-256 integrity verification, and atomic archiving.

Uses pure Python stdlib urllib with pluggable transport so offline unit tests can
fully exercise pagination, backoff, resume, and error handling without network access.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .indexer import compute_file_sha256, scaffold_library


@dataclass
class HttpResponse:
    status: int
    headers: Dict[str, str]
    body: bytes


# Transport signature: (url, headers) -> HttpResponse
HttpTransport = Callable[[str, Dict[str, str]], HttpResponse]


def default_urllib_transport(url: str, headers: Dict[str, str]) -> HttpResponse:
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return HttpResponse(status=resp.status, headers=hdrs, body=resp.read())
    except urllib.error.HTTPError as exc:
        hdrs = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
        return HttpResponse(status=exc.code, headers=hdrs, body=exc.read())


def _request_with_backoff(
    transport: HttpTransport,
    url: str,
    headers: Dict[str, str],
    *,
    max_retries: int = 3,
    base_backoff_s: float = 0.05,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> HttpResponse:
    attempt = 0
    while True:
        resp = transport(url, headers)
        if resp.status in (200, 206):
            return resp
        if resp.status in (429, 500, 502, 503, 504) and attempt < max_retries:
            retry_after = resp.headers.get("retry-after")
            delay = float(retry_after) if retry_after and retry_after.isdigit() else base_backoff_s * (2**attempt)
            sleep_fn(delay)
            attempt += 1
            continue
        return resp


def download_file_with_resume(
    transport: HttpTransport,
    url: str,
    dest_path: Path,
    headers: Dict[str, str],
    *,
    expected_sha256: Optional[str] = None,
    max_retries: int = 3,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Dict[str, Any]:
    """Download file with HTTP Range resume, ETag version check, and SHA-256 verification."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    meta_path = dest_path.with_suffix(dest_path.suffix + ".part.json")

    req_headers = dict(headers)
    existing_size = 0
    prior_etag = None
    if part_path.is_file() and meta_path.is_file():
        try:
            pm = json.loads(meta_path.read_text(encoding="utf-8"))
            prior_etag = pm.get("etag")
            existing_size = part_path.stat().st_size
            if existing_size > 0:
                req_headers["Range"] = f"bytes={existing_size}-"
                if prior_etag:
                    req_headers["If-Range"] = prior_etag
        except Exception:
            existing_size = 0

    resp = _request_with_backoff(
        transport, url, req_headers, max_retries=max_retries, sleep_fn=sleep_fn
    )
    if resp.status not in (200, 206):
        raise RuntimeError(f"Download failed for {url}: HTTP {resp.status}")

    resp_etag = resp.headers.get("etag")
    if resp.status == 206 and existing_size > 0 and (not prior_etag or not resp_etag or resp_etag == prior_etag):
        with part_path.open("ab") as f:
            f.write(resp.body)
        resumed = True
    else:
        # Upstream returned full 200 or ETag changed -> never splice stale partial bytes!
        part_path.write_bytes(resp.body)
        resumed = False

    meta_path.write_text(json.dumps({"url": url, "etag": resp_etag}) + "\n", encoding="utf-8")

    actual_sha = compute_file_sha256(part_path)
    if expected_sha256 and actual_sha.lower() != expected_sha256.lower():
        part_path.unlink(missing_ok=True)
        meta_path.unlink(missing_ok=True)
        raise ValueError(
            f"SHA-256 mismatch downloading {url}: expected {expected_sha256}, got {actual_sha}"
        )

    os.replace(part_path, dest_path)
    meta_path.unlink(missing_ok=True)
    return {
        "path": str(dest_path),
        "size_bytes": dest_path.stat().st_size,
        "sha256": actual_sha,
        "resumed": resumed,
        "etag": resp_etag,
        "upstream_verified": bool(expected_sha256),
    }


class AmbientCGClient:
    """ambientCG API v3 client (/api/v3/assets?include=downloads)."""

    BASE_URL = "https://ambientcg.com/api/v3/assets"

    def __init__(
        self,
        transport: HttpTransport = default_urllib_transport,
        user_agent: str = "gs-sim-asset-manager/1.0",
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.transport = transport
        self.user_agent = user_agent
        self.sleep_fn = sleep_fn

    def list_assets(
        self,
        *,
        asset_id: Optional[str] = None,
        query: Optional[str] = None,
        limit: int = 20,
        offset: int = 0,
    ) -> Dict[str, Any]:
        params = {"include": "downloads", "limit": str(limit), "offset": str(offset)}
        if asset_id:
            params["id"] = asset_id
        if query:
            params["q"] = query
        url = f"{self.BASE_URL}?{urllib.parse.urlencode(params)}"
        resp = _request_with_backoff(
            self.transport, url, {"User-Agent": self.user_agent}, sleep_fn=self.sleep_fn
        )
        if resp.status != 200:
            raise RuntimeError(f"ambientCG API error HTTP {resp.status} for {url}")
        return json.loads(resp.body.decode("utf-8"))

    def sync_asset(
        self,
        library_root: str | Path,
        asset_id: str,
        *,
        resolution: str = "2K",
        file_format: str = "PNG",
    ) -> Dict[str, Any]:
        root = scaffold_library(library_root)
        payload = self.list_assets(asset_id=asset_id, limit=5, offset=0)
        found = payload.get("foundAssets", [])
        match = next((a for a in found if a.get("assetId") == asset_id), None)
        if not match:
            raise LookupError(f"ambientCG asset '{asset_id}' not found")

        dl_entry = None
        for cat in match.get("downloadFolders", {}).values():
            for dcat in cat.get("downloadFiletypeCategories", {}).values():
                for dl in dcat.get("downloads", []):
                    attr = str(dl.get("attribute", "")).upper()
                    if resolution.upper() in attr and file_format.upper() in attr:
                        dl_entry = dl
                        break
                if dl_entry:
                    break
            if dl_entry:
                break

        if not dl_entry or not dl_entry.get("fullDownloadPath"):
            raise LookupError(
                f"ambientCG asset '{asset_id}' missing {resolution}/{file_format} download variant"
            )

        url = dl_entry["fullDownloadPath"]
        expected_sha = dl_entry.get("sha256")
        fname = dl_entry.get("fileName") or f"{asset_id}_{resolution}_{file_format}.zip"

        tmp_dest = root / "incoming" / "ambientcg" / asset_id / fname
        dl_res = download_file_with_resume(
            self.transport,
            url,
            tmp_dest,
            {"User-Agent": self.user_agent},
            expected_sha256=expected_sha,
            sleep_fn=self.sleep_fn,
        )

        rev = dl_res["sha256"][:12]
        archive_dir = root / "source" / "ambientcg" / asset_id / rev
        archive_dir.mkdir(parents=True, exist_ok=True)
        final_file = archive_dir / fname
        os.replace(tmp_dest, final_file)

        record = {
            "platform": "ambientcg",
            "external_id": asset_id,
            "source_revision": rev,
            "license": "CC0-1.0",
            "detail_url": f"https://ambientcg.com/view?id={asset_id}",
            "file": final_file.relative_to(root).as_posix(),
            "sha256": dl_res["sha256"],
            "size_bytes": dl_res["size_bytes"],
            "resumed": dl_res["resumed"],
        }
        (archive_dir / "source_record.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )
        return record


class PolyHavenClient:
    """Poly Haven API client (/assets, /files/{id}) with custom User-Agent and API attribution."""

    BASE_URL = "https://api.polyhaven.com"

    def __init__(
        self,
        transport: HttpTransport = default_urllib_transport,
        user_agent: str = "gs-sim-asset-manager/1.0 (+https://github.com/GraySnail/gs-sim)",
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not user_agent or len(user_agent.strip()) < 5:
            raise ValueError("Poly Haven API requires a non-empty custom User-Agent")
        self.transport = transport
        self.user_agent = user_agent
        self.sleep_fn = sleep_fn

    def list_assets(self, asset_type: Optional[str] = None) -> Dict[str, Any]:
        url = f"{self.BASE_URL}/assets"
        if asset_type:
            url += f"?t={urllib.parse.quote(asset_type)}"
        resp = _request_with_backoff(
            self.transport, url, {"User-Agent": self.user_agent}, sleep_fn=self.sleep_fn
        )
        if resp.status != 200:
            raise RuntimeError(f"Poly Haven /assets error HTTP {resp.status}")
        return json.loads(resp.body.decode("utf-8"))

    def get_files(self, asset_id: str) -> Dict[str, Any]:
        url = f"{self.BASE_URL}/files/{urllib.parse.quote(asset_id)}"
        resp = _request_with_backoff(
            self.transport, url, {"User-Agent": self.user_agent}, sleep_fn=self.sleep_fn
        )
        if resp.status != 200:
            raise RuntimeError(f"Poly Haven /files/{asset_id} error HTTP {resp.status}")
        return json.loads(resp.body.decode("utf-8"))

    def sync_asset(
        self,
        library_root: str | Path,
        asset_id: str,
        *,
        format_key: str = "gltf",
        resolution: str = "2k",
    ) -> Dict[str, Any]:
        root = scaffold_library(library_root)
        files_tree = self.get_files(asset_id)
        fmt_node = files_tree.get(format_key, {})
        res_node = fmt_node.get(resolution, {})
        # Pick primary sub-format entry (e.g., gltf/hdr/exr)
        primary = None
        for _k, val in res_node.items():
            if isinstance(val, dict) and "url" in val:
                primary = val
                break
        if not primary:
            raise LookupError(
                f"Poly Haven asset '{asset_id}' missing format='{format_key}' res='{resolution}'"
            )

        downloaded: List[Dict[str, Any]] = []
        stage_dir = root / "incoming" / "polyhaven" / asset_id

        def fetch_item(rel_name: str, spec: Dict[str, Any]) -> None:
            out_file = stage_dir / rel_name
            res = download_file_with_resume(
                self.transport,
                spec["url"],
                out_file,
                {"User-Agent": self.user_agent},
                expected_sha256=spec.get("sha256"),
                sleep_fn=self.sleep_fn,
            )
            downloaded.append({"rel_name": rel_name, **res})

        primary_name = Path(urllib.parse.urlparse(primary["url"]).path).name or f"{asset_id}.{format_key}"
        fetch_item(primary_name, primary)
        for inc_rel, inc_spec in (primary.get("include") or {}).items():
            if isinstance(inc_spec, dict) and "url" in inc_spec:
                fetch_item(inc_rel, inc_spec)

        agg = hashlib.sha256()
        for d in sorted(downloaded, key=lambda x: x["rel_name"]):
            agg.update(f"{d['rel_name']}:{d['sha256']}\n".encode("utf-8"))
        rev = agg.hexdigest()[:12]

        archive_dir = root / "source" / "polyhaven" / asset_id / rev
        archive_dir.mkdir(parents=True, exist_ok=True)
        archived_files: List[Dict[str, Any]] = []
        for d in downloaded:
            src_f = Path(d["path"])
            dst_f = archive_dir / d["rel_name"]
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            os.replace(src_f, dst_f)
            archived_files.append(
                {
                    "path": dst_f.relative_to(root).as_posix(),
                    "sha256": d["sha256"],
                    "size_bytes": d["size_bytes"],
                }
            )

        record = {
            "platform": "polyhaven",
            "external_id": asset_id,
            "source_revision": rev,
            "asset_license": "CC0-1.0",
            "api_attribution": {
                "required": True,
                "provider": "Poly Haven",
                "url": "https://polyhaven.com",
                "user_agent_used": self.user_agent,
                "note": "API attribution tracked separately from CC0 asset license per docs/asset-library.md",
            },
            "files": archived_files,
        }
        (archive_dir / "source_record.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )
        return record
