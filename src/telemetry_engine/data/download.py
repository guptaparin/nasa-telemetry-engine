"""Verified download of the SMAP/MSL streams (design §2.1).

Every file is written to `*.part`, checked, and only then renamed into place.
There is no fallback to generated data: any mismatch is a hard error.
"""

import argparse
import csv
import io
import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from telemetry_engine.data.manifest import (
    ChecksumError,
    Entry,
    Manifest,
    array_sha256,
    file_sha256,
    read_stream,
)

__all__ = ["ChecksumError", "ensure_data", "sync", "write_manifest"]

REPO_ROOT = Path(__file__).resolve().parents[3]
RAW_ROOT = REPO_ROOT / "data" / "raw"
MANIFEST_PATH = REPO_ROOT / "data" / "manifest.json"

HF_DATASET = "appleparan/telemanom"
HF_REVISION = "2d22e1061be83a88b7b9e48df35163d5147adc9d"
HF_BASE = f"https://huggingface.co/datasets/{HF_DATASET}/resolve/{HF_REVISION}"
HF_TREE = f"https://huggingface.co/api/datasets/{HF_DATASET}/tree/{HF_REVISION}?recursive=true"
TRANAD_URL = "https://github.com/imperial-qore/TranAD.git"
TRANAD_COMMIT = "7ffb98d0c18189cc3d9ab732b4cb0278200a0af0"
LABELS_PATH = "labeled_anomalies.csv"
LABELS_SHA256 = "057ce2d6c8875982bf4e5404aefea14efdcbce413d80826d2b737c95b59b7539"

WORKERS = 8
ATTEMPTS = 3

Source = Literal["hf", "tranad"]


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "telemetry-engine"})
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except OSError:
            if attempt == ATTEMPTS:
                raise
            time.sleep(attempt)
    raise AssertionError("unreachable")


def _part(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.with_name(path.name + ".part")


def _commit(part: Path, final: Path, problem: str | None) -> None:
    if problem:
        part.unlink()
        raise ChecksumError(f"{final.name}: {problem}")
    os.replace(part, final)


def _hf_ok(path: Path, entry: Entry) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == entry.size
        and file_sha256(path) == entry.file_sha256
    )


def _download_hf(entry: Entry, root: Path) -> int:
    final = entry.local(root)
    if _hf_ok(final, entry):
        return 0
    final.unlink(missing_ok=True)
    part = _part(final)
    part.write_bytes(_fetch(f"{HF_BASE}/{entry.path}"))
    _commit(part, final, None if _hf_ok(part, entry) else "size or SHA-256 differs from manifest")
    return 1


def _tranad_target(entry: Entry, root: Path) -> Path:
    local = entry.local(root)
    return local if entry.array_sha256 is None else local.with_suffix(".npy")


def _tranad_ok(path: Path, entry: Entry) -> bool:
    if not path.is_file():
        return False
    if entry.array_sha256 is None:
        return file_sha256(path) == entry.file_sha256
    suffix = Path(path.name.removesuffix(".part")).suffix
    try:
        return array_sha256(read_stream(path, suffix)) == entry.array_sha256
    except (ValueError, EOFError, OSError):
        return False


def _sync_tranad(entries: list[Entry], root: Path) -> int:
    missing = [
        e
        for e in entries
        if not (_hf_ok(e.local(root), e) or _tranad_ok(_tranad_target(e, root), e))
    ]
    if not missing:
        return 0
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        clone = Path(tmp) / "tranad"

        def git(*args: str) -> None:
            # autocrlf off: the label file must keep its published bytes.
            subprocess.run(["git", "-c", "core.autocrlf=false", *args], check=True)

        git("clone", "--quiet", "--filter=blob:none", "--no-checkout", TRANAD_URL, str(clone))
        git("-C", str(clone), "sparse-checkout", "set", "data/SMAP_MSL")
        git("-C", str(clone), "checkout", "--quiet", TRANAD_COMMIT)

        for entry in missing:
            final = _tranad_target(entry, root)
            relative = final.relative_to(root)
            final.unlink(missing_ok=True)
            entry.local(root).unlink(missing_ok=True)  # a damaged parquet would be read first
            part = _part(final)
            shutil.copyfile(clone / "data" / "SMAP_MSL" / relative, part)
            _commit(part, final, None if _tranad_ok(part, entry) else "values differ from manifest")
    return len(missing)


def sync(root: Path, source: Source = "hf") -> int:
    """Bring `root` in line with the manifest. Returns the number of files fetched."""
    entries = Manifest.load(MANIFEST_PATH).entries
    if source == "tranad":
        return _sync_tranad(entries, Path(root))
    with ThreadPoolExecutor(WORKERS) as pool:
        return sum(pool.map(lambda e: _download_hf(e, Path(root)), entries))


def ensure_data(root: Path, source: Source = "hf") -> None:
    sync(root, source)


def _published_entry(item: dict, root: Path) -> Entry:
    """Download one listed file and check it against the hash its publisher gives."""
    path = item["path"]
    data = _fetch(f"{HF_BASE}/{path}")
    digest_entry = Entry(path, len(data), "", None)
    final = digest_entry.local(root)
    part = _part(final)
    part.write_bytes(data)
    digest = file_sha256(part)
    # Hugging Face publishes SHA-256 only for LFS files. The label file is not one,
    # so it is checked against the hash pinned in design §2.1.
    expected = LABELS_SHA256 if path == LABELS_PATH else item["lfs"]["oid"]
    ok = digest == expected and len(data) == item["size"]
    _commit(part, final, None if ok else "differs from the published SHA-256")
    values = None if path == LABELS_PATH else array_sha256(read_stream(final))
    return Entry(path, len(data), digest, values)


def write_manifest(root: Path) -> None:
    """Record the pinned revision's labeled streams. Refuses to overwrite."""
    if MANIFEST_PATH.exists():
        raise FileExistsError(f"{MANIFEST_PATH} is committed history and is never regenerated")
    listing = {
        item["path"]: item for item in json.loads(_fetch(HF_TREE)) if item["type"] == "file"
    }
    labels = _published_entry(listing[LABELS_PATH], root)
    text = labels.local(root).read_text(encoding="utf-8")
    channels = sorted({row["chan_id"] for row in csv.DictReader(io.StringIO(text))})
    wanted = [f"data/{split}/{c}.parquet" for split in ("train", "test") for c in channels]
    published = [listing[p] for p in wanted if p in listing]
    with ThreadPoolExecutor(WORKERS) as pool:
        streams = list(pool.map(lambda item: _published_entry(item, root), published))
    source = {
        "huggingface": f"{HF_DATASET}@{HF_REVISION}",
        "tranad": f"imperial-qore/TranAD@{TRANAD_COMMIT}",
    }
    Manifest([*streams, labels]).save(MANIFEST_PATH, source)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m telemetry_engine.data.download")
    parser.add_argument("--source", choices=("hf", "tranad"), default="hf")
    parser.add_argument("--root", type=Path, default=RAW_ROOT)
    parser.add_argument("--write-manifest", action="store_true")
    args = parser.parse_args(argv)
    if args.write_manifest:
        write_manifest(args.root)
    count = sync(args.root, args.source)
    total = len(Manifest.load(MANIFEST_PATH).entries)
    print(f"downloaded {count} of {total} files; all verified in {args.root}")


if __name__ == "__main__":
    main()
