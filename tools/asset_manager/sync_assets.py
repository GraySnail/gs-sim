#!/usr/bin/env python3
"""Synchronize and verify pinned common assets for gs-sim from assets.lock.json.

Supports:
  - Git repository backend (default: private GitHub repo GraySnail/gs-sim-assets pinned by tag + commit SHA)
  - Future HTTP/S3/MinIO/GitHub-Release tarball backend ("http_tarball") with SHA-256 & path-traversal checks
  - Lockfile generation (--generate-lock) and offline integrity verification (--verify-only)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from tools.asset_manager.indexer import rebuild_index, scaffold_library  # noqa: E402

SKIP_DIRS = {".git", "incoming", "quarantine", "source", "compiled", "__pycache__"}
SKIP_FILES = {".DS_Store", "index.json"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_tracked_files(root: Path) -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for fname in sorted(filenames):
            if fname in SKIP_FILES:
                continue
            fpath = Path(dirpath) / fname
            rel = fpath.relative_to(root).as_posix()
            records.append({
                "path": rel,
                "size_bytes": fpath.stat().st_size,
                "sha256": sha256_file(fpath),
            })
    records.sort(key=lambda r: str(r["path"]))
    return records


def generate_lockfile(assets_repo_dir: Path, lock_path: Path, repo_url: str, tag: str) -> Dict[str, object]:
    commit = subprocess.check_output(
        ["git", "-C", str(assets_repo_dir), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    files = collect_tracked_files(assets_repo_dir)
    total_bytes = sum(int(f["size_bytes"]) for f in files)
    asset_ids = sorted({
        json.loads((assets_repo_dir / str(f["path"])).read_text(encoding="utf-8"))["identity"]["asset_id"]
        for f in files
        if str(f["path"]).endswith("/asset.json")
    })
    lock = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "type": "git",
            "repository": repo_url,
            "tag": tag,
            "commit": commit,
        },
        "summary": {
            "asset_count": len(asset_ids),
            "file_count": len(files),
            "total_bytes": total_bytes,
            "asset_ids": asset_ids,
        },
        "files": files,
    }
    lock_path.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    return lock


GIT_SUBPROCESS_TIMEOUT_S = 120


def verify_directory(dest: Path, lock: Dict[str, object]) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    expected_files = lock.get("files", [])
    expected_rel_paths = set()
    for entry in expected_files:
        rel = str(entry["path"])
        p = Path(rel)
        if p.is_absolute() or ".." in p.parts:
            errors.append(f"Unsafe path in lockfile: {rel}")
            continue
        norm_rel = p.as_posix()
        expected_rel_paths.add(norm_rel)
        target = dest / norm_rel
        if not target.is_file():
            errors.append(f"Missing file: {norm_rel}")
            continue
        actual_size = target.stat().st_size
        if actual_size != int(entry["size_bytes"]):
            errors.append(f"Size mismatch for {norm_rel}: expected {entry['size_bytes']}, got {actual_size}")
            continue
        actual_sha = sha256_file(target)
        if actual_sha != str(entry["sha256"]):
            errors.append(f"SHA-256 mismatch for {norm_rel}: expected {entry['sha256']}, got {actual_sha}")

    # Detect unexpected/untracked extra files under tracked asset directories
    if dest.is_dir():
        for dirpath, dirnames, filenames in os.walk(dest):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            for fname in sorted(filenames):
                if fname in SKIP_FILES:
                    continue
                fpath = Path(dirpath) / fname
                rel = fpath.relative_to(dest).as_posix()
                if rel not in expected_rel_paths:
                    errors.append(f"Unexpected untracked file: {rel}")

    return len(errors) == 0, errors


def _copy_verified_tree(src_root: Path, dest: Path, lock: Dict[str, object]) -> None:
    scaffold_library(dest)
    for entry in lock.get("files", []):
        rel = str(entry["path"])
        p = Path(rel)
        if p.is_absolute() or ".." in p.parts:
            raise RuntimeError(f"Refusing unsafe relative path: {rel}")
        src = src_root / rel
        if not src.is_file():
            raise RuntimeError(f"Expected file missing in fetched source: {rel}")
        dst = dest / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".sync_tmp")
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)


_GITHUB_HTTPS_RE = re.compile(r"^https://github\.com/([^/@\s]+)/([^/@\s]+?)(?:\.git)?/?$")


def _github_https_to_ssh(url: str) -> str | None:
    m = _GITHUB_HTTPS_RE.match(url.strip())
    if not m:
        return None
    owner, repo = m.group(1), m.group(2)
    return f"git@github.com:{owner}/{repo}.git"


def _repo_origin_uses_ssh(repo_root: Path = REPO_ROOT) -> bool:
    try:
        origin = subprocess.check_output(
            ["git", "-C", str(repo_root), "config", "--get", "remote.origin.url"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return False
    return origin.startswith("git@github.com:") or origin.startswith("ssh://git@github.com/")


def _resolve_git_clone_candidates(
    repo_url: str,
    repo_override: str | None,
    prefer_ssh: bool | None = None,
) -> List[str]:
    if repo_override:
        return [repo_override]
    ssh_url = _github_https_to_ssh(repo_url)
    if not ssh_url:
        return [repo_url]
    if prefer_ssh is None:
        prefer_ssh = _repo_origin_uses_ssh()
    return [ssh_url, repo_url] if prefer_ssh else [repo_url, ssh_url]


def sync_from_git(source: Dict[str, object], dest: Path, lock: Dict[str, object], repo_override: str | None) -> None:
    candidates = _resolve_git_clone_candidates(str(source["repository"]), repo_override)
    tag = str(source.get("tag", ""))
    expected_commit = str(source.get("commit", ""))
    git_env = dict(os.environ)
    git_env.setdefault("GIT_TERMINAL_PROMPT", "0")

    with tempfile.TemporaryDirectory(prefix="gs_sim_assets_sync_") as td:
        clone_dir = Path(td) / "repo"
        cloned = False
        last_error: subprocess.SubprocessError | None = None
        for idx, candidate in enumerate(candidates):
            if clone_dir.exists():
                shutil.rmtree(clone_dir)
            cmd = ["git", "clone", "--depth", "1"]
            if tag:
                cmd += ["--branch", tag]
            cmd += [candidate, str(clone_dir)]
            print(f"[sync_assets] Cloning from {candidate} ...")
            try:
                subprocess.run(cmd, check=True, env=git_env, timeout=GIT_SUBPROCESS_TIMEOUT_S)
                cloned = True
                break
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                last_error = exc
                if idx + 1 < len(candidates):
                    err_desc = (
                        f"timed out after {GIT_SUBPROCESS_TIMEOUT_S}s"
                        if isinstance(exc, subprocess.TimeoutExpired)
                        else f"exit {exc.returncode}"
                    )
                    print(
                        f"[sync_assets] Clone via {candidate} failed ({err_desc}); "
                        f"falling back to {candidates[idx + 1]} ...",
                        file=sys.stderr,
                    )
        if not cloned:
            tried = ", ".join(candidates)
            if isinstance(last_error, subprocess.TimeoutExpired):
                err_info = f"timeout={GIT_SUBPROCESS_TIMEOUT_S}s"
            elif isinstance(last_error, subprocess.CalledProcessError):
                err_info = f"last exit={last_error.returncode}"
            else:
                err_info = "last exit=unknown"
            raise RuntimeError(
                f"Failed to clone assets repository (tried: {tried}; {err_info}). "
                "GitHub does not support HTTPS password authentication for Git operations; "
                "configure an SSH key for GitHub, configure a GitHub PAT / credential helper, "
                "or pass --repo-override <git@github.com:.../gs-sim-assets.git or local path>."
            )

        actual_commit = subprocess.check_output(
            ["git", "-C", str(clone_dir), "rev-parse", "HEAD"],
            text=True,
            timeout=GIT_SUBPROCESS_TIMEOUT_S,
        ).strip()
        if expected_commit and actual_commit != expected_commit:
            # Fetch exact commit in case tag was moved or commit is pinned directly
            subprocess.run(
                ["git", "-C", str(clone_dir), "fetch", "--depth", "1", "origin", expected_commit],
                check=True,
                env=git_env,
                timeout=GIT_SUBPROCESS_TIMEOUT_S,
            )
            subprocess.run(
                ["git", "-C", str(clone_dir), "checkout", "--detach", expected_commit],
                check=True,
                timeout=GIT_SUBPROCESS_TIMEOUT_S,
            )
            actual_commit = subprocess.check_output(
                ["git", "-C", str(clone_dir), "rev-parse", "HEAD"],
                text=True,
                timeout=GIT_SUBPROCESS_TIMEOUT_S,
            ).strip()
            if actual_commit != expected_commit:
                raise RuntimeError(f"Pinned commit mismatch: expected {expected_commit}, got {actual_commit}")

        _copy_verified_tree(clone_dir, dest, lock)


def sync_from_http_tarball(source: Dict[str, object], dest: Path, lock: Dict[str, object]) -> None:
    url = str(source["url"])
    expected_sha = str(source.get("archive_sha256", ""))
    with tempfile.TemporaryDirectory(prefix="gs_sim_assets_tar_") as td:
        tar_path = Path(td) / "assets.tar.gz"
        req = urllib.request.Request(url, headers={"User-Agent": "gs-sim-sync-assets/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(tar_path, "wb") as out:
            shutil.copyfileobj(resp, out)
        if expected_sha:
            actual_sha = sha256_file(tar_path)
            if actual_sha != expected_sha:
                raise RuntimeError(f"Archive SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")
        extract_dir = Path(td) / "extracted"
        extract_dir.mkdir()
        with tarfile.open(tar_path, "r:*") as tf:
            for member in tf.getmembers():
                mp = Path(member.name)
                if mp.is_absolute() or ".." in mp.parts or member.issym() or member.islnk():
                    raise RuntimeError(f"Blocked unsafe tar member: {member.name}")
            tf.extractall(extract_dir)
        _copy_verified_tree(extract_dir, dest, lock)


def main() -> int:
    parser = argparse.ArgumentParser(description="Sync & verify pinned gs-sim common assets from assets.lock.json")
    parser.add_argument("--lock", type=Path, default=REPO_ROOT / "assets.lock.json", help="Path to assets.lock.json")
    parser.add_argument("--dest", type=Path, default=REPO_ROOT / "asset_library", help="Target local asset_library directory")
    parser.add_argument("--repo-override", type=str, default=None, help="Override git repository URL or local path")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing local directory against lockfile")
    parser.add_argument("--force", action="store_true", help="Re-download even if local directory already passes verification")
    parser.add_argument("--generate-lock", type=Path, default=None, help="Generate lockfile from a local gs-sim-assets git repo")
    parser.add_argument("--repo-url", type=str, default="https://github.com/GraySnail/gs-sim-assets.git", help="Repository URL for --generate-lock")
    parser.add_argument("--tag", type=str, default="v1.0.0", help="Release tag for --generate-lock")
    args = parser.parse_args()

    if args.generate_lock is not None:
        lock = generate_lockfile(args.generate_lock, args.lock, args.repo_url, args.tag)
        summary = lock["summary"]
        print(
            f"[sync_assets] Generated {args.lock}: tag={args.tag} commit={lock['source']['commit'][:12]} "
            f"assets={summary['asset_count']} files={summary['file_count']} "
            f"size={summary['total_bytes'] / (1024 * 1024):.2f} MB"
        )
        return 0

    if not args.lock.is_file():
        print(f"[sync_assets] ERROR: lockfile not found: {args.lock}", file=sys.stderr)
        return 1

    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    if lock.get("schema_version") != 1:
        print(f"[sync_assets] ERROR: unsupported lock schema_version: {lock.get('schema_version')}", file=sys.stderr)
        return 1

    if args.verify_only:
        ok, errs = verify_directory(args.dest, lock)
        if not ok:
            print(f"[sync_assets] VERIFY FAILED ({len(errs)} issues):", file=sys.stderr)
            for e in errs[:20]:
                print(f"  - {e}", file=sys.stderr)
            return 2
        idx = rebuild_index(args.dest)
        if idx.issues:
            print(f"[sync_assets] INDEX ISSUES ({len(idx.issues)}):", file=sys.stderr)
            for issue in idx.issues[:10]:
                print(f"  - {issue}", file=sys.stderr)
            return 3
        print(f"[sync_assets] VERIFIED OK: {len(idx.assets)} assets, {len(lock['files'])} files in {args.dest}")
        return 0

    if not args.force and args.dest.exists():
        ok, _ = verify_directory(args.dest, lock)
        if ok:
            idx = rebuild_index(args.dest)
            if not idx.issues:
                print(f"[sync_assets] Already up-to-date and verified ({len(idx.assets)} assets in {args.dest}).")
                return 0

    source = lock.get("source", {})
    src_type = source.get("type", "git")
    print(f"[sync_assets] Syncing pinned assets ({src_type}: {source.get('tag', '')} @ {str(source.get('commit', ''))[:12]}) -> {args.dest}")
    try:
        if src_type == "git":
            sync_from_git(source, args.dest, lock, args.repo_override)
        elif src_type == "http_tarball":
            sync_from_http_tarball(source, args.dest, lock)
        else:
            print(f"[sync_assets] ERROR: unsupported source type: {src_type}", file=sys.stderr)
            return 1
    except RuntimeError as exc:
        print(f"[sync_assets] ERROR: {exc}", file=sys.stderr)
        return 1

    ok, errs = verify_directory(args.dest, lock)
    if not ok:
        print(f"[sync_assets] POST-SYNC VERIFY FAILED ({len(errs)} issues):", file=sys.stderr)
        for e in errs[:20]:
            print(f"  - {e}", file=sys.stderr)
        return 2

    idx = rebuild_index(args.dest)
    if idx.issues:
        print(f"[sync_assets] POST-SYNC INDEX ISSUES ({len(idx.issues)}):", file=sys.stderr)
        for issue in idx.issues[:10]:
            print(f"  - {issue}", file=sys.stderr)
        return 3

    print(
        f"[sync_assets] SYNC COMPLETE: {len(idx.assets)} verified assets, "
        f"{len(lock['files'])} SHA-256 verified files in {args.dest}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
