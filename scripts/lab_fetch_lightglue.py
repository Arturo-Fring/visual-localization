#!/usr/bin/env python3
"""Fetch pinned official source/checkpoints; one payload with SHA256 cache aliases."""

from __future__ import annotations
import json
from pathlib import Path
import subprocess
import sys
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from uirs.research.lab import (
    disk_preflight,
    exclusive_lock,
    hash_file,
    storage_roots,
    write_json,
)


def fetch_weight(asset: dict, root: Path, previous: dict | None) -> dict:
    """Trust HTTPS publisher origin on first fetch; verify the recorded hash on reuse.

    Release API supplies exact sizes but no digest for these two older assets.
    A local digest is an integrity baseline, not a publisher signature.
    """
    if previous is not None:
        if previous["url"] != asset["url"] or previous["bytes"] != asset["bytes"]:
            raise ValueError(
                "Asset definition changed; create a separately versioned registry"
            )
        payload = Path(previous["path"])
        if not payload.is_file() or hash_file(payload) != previous["sha256"]:
            raise ValueError("Existing checkpoint changed: " + str(payload))
        return previous
    staging = root / "tmp" / (asset["id"] + ".part")
    staging.parent.mkdir(parents=True, exist_ok=True)
    # Restart only our unfinished .part file; never overwrite a registered weight.
    with (
        urllib.request.urlopen(asset["url"], timeout=60) as response,
        staging.open("wb") as stream,
    ):
        size = 0
        while True:
            chunk = response.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > asset["bytes"]:
                raise ValueError("Publisher asset exceeds expected size")
            stream.write(chunk)
    if size != asset["bytes"]:
        raise ValueError("Incomplete publisher asset")
    checksum = hash_file(staging)
    if asset["publisher_sha256"] and checksum != asset["publisher_sha256"]:
        raise ValueError("Publisher hash mismatch")
    payload = root / "weights" / (checksum + ".pth")
    payload.parent.mkdir(parents=True, exist_ok=True)
    if payload.exists():
        if hash_file(payload) != checksum:
            raise ValueError("Central weight hash conflict")
        staging.unlink()  # our redundant temporary download, never existing user data
    else:
        staging.replace(payload)
    cache = root / "cache/torch/hub/checkpoints" / asset["torch_cache_name"]
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists() or cache.is_symlink():
        if cache.resolve() != payload:
            raise ValueError("Cache alias conflict")
    else:
        cache.symlink_to(payload)
    return {
        **asset,
        "path": str(payload),
        "sha256": checksum,
        "cache_alias": str(cache),
        "integrity": "local SHA256 and official release size verified; upstream digest unavailable",
    }


def main() -> None:
    root = ROOT / ".lab"
    config = json.loads((ROOT / "configs/lab/lightglue-assets.json").read_text())
    registry = root / "lightglue-assets.json"
    with exclusive_lock(root / "lab.lock"):
        disk_preflight(root, 1_000_000_000, storage_roots())
        source = root / "sources" / config["source"]["directory"]
        if not source.exists():
            source.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--no-checkout",
                    "--filter=blob:none",
                    config["source"]["url"],
                    str(source),
                ],
                check=True,
            )
        current = subprocess.run(
            ["git", "-C", str(source), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
        )
        if current.stdout.strip() != config["source"]["commit"]:
            # Fresh no-checkout clone has no worktree to preserve. For an existing
            # populated source tree, require clean tracked files before switching.
            if (source / "lightglue").exists():
                subprocess.run(
                    ["git", "-C", str(source), "diff", "--exit-code"], check=True
                )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(source),
                    "fetch",
                    "--depth=1",
                    "origin",
                    config["source"]["commit"],
                ],
                check=True,
            )
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(source),
                    "checkout",
                    "--detach",
                    config["source"]["commit"],
                ],
                check=True,
            )
        state = (
            json.loads(registry.read_text())
            if registry.exists()
            else {"source": config["source"], "weights": []}
        )
        if state["source"] != config["source"]:
            raise ValueError("Source pin changed; use a separately versioned registry")
        for asset in config["weights"]:
            prior = next((r for r in state["weights"] if r["id"] == asset["id"]), None)
            if prior is None:
                state["weights"].append(fetch_weight(asset, root, None))
            else:
                fetch_weight(asset, root, prior)
            write_json(registry, state)
        disk_preflight(root, 0, storage_roots())
        print(json.dumps(state, indent=2))


if __name__ == "__main__":
    main()
