"""Download, verification and manifest tests. Uses a local HTTP server, never the internet."""

import hashlib
import io
import json
import subprocess
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from telemetry_engine.data import download
from telemetry_engine.data.download import ensure_data
from telemetry_engine.data.manifest import ChecksumError, Manifest, array_sha256, ordered_columns

ARRAY = np.arange(12, dtype=np.float64).reshape(4, 3) / 10
STREAM = "data/train/A-1.parquet"
LABELS = "labeled_anomalies.csv"
LABEL_BYTES = (
    b"chan_id,spacecraft,anomaly_sequences,class,num_values\n"
    b'A-1,SMAP,"[[1, 2]]",[point],4\n'
)


def sha256(data: bytes | Path) -> str:
    if isinstance(data, Path):
        data = data.read_bytes()
    return hashlib.sha256(data).hexdigest()


def parquet_bytes(a: np.ndarray) -> bytes:
    # Columns are stored out of order on purpose: the reader must order them.
    table = pa.table(
        {"timestep": np.arange(len(a)), "cmd_1": a[:, 2], "value": a[:, 0], "cmd_0": a[:, 1]}
    )
    buffer = io.BytesIO()
    pq.write_table(table, buffer)
    return buffer.getvalue()


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def serve(directory: Path):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), partial(QuietHandler, directory=str(directory)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


@pytest.fixture
def remote(tmp_path, monkeypatch):
    """A fake mirror on localhost plus the manifest describing its true bytes."""
    directory = tmp_path / "remote"
    files = {STREAM: parquet_bytes(ARRAY), LABELS: LABEL_BYTES}
    for name, data in files.items():
        (directory / name).parent.mkdir(parents=True, exist_ok=True)
        (directory / name).write_bytes(data)

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "files": [
                    {
                        "path": STREAM,
                        "size": len(files[STREAM]),
                        "file_sha256": sha256(files[STREAM]),
                        "array_sha256": array_sha256(ARRAY),
                    },
                    {
                        "path": LABELS,
                        "size": len(LABEL_BYTES),
                        "file_sha256": sha256(LABEL_BYTES),
                        "array_sha256": None,
                    },
                ]
            }
        )
    )
    httpd, url = serve(directory)
    monkeypatch.setattr(download, "HF_BASE", url)
    monkeypatch.setattr(download, "MANIFEST_PATH", manifest)
    yield directory
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def root(tmp_path):
    return tmp_path / "raw"


def target(root: Path) -> Path:
    return root / "train" / "A-1.parquet"


def test_downloads_verified_files(remote, root):
    ensure_data(root)
    assert target(root).read_bytes() == (remote / STREAM).read_bytes()
    assert (root / LABELS).read_bytes() == LABEL_BYTES


def test_second_run_downloads_nothing(remote, root):
    assert download.sync(root) == 2
    assert download.sync(root) == 0


def test_corrupt_file_is_redownloaded(remote, root):
    ensure_data(root)
    target(root).write_bytes(b"partial")
    ensure_data(root)
    assert sha256(target(root)) == sha256(remote / STREAM)


def test_wrong_remote_bytes_raise_and_leave_no_file(remote, root):
    (remote / STREAM).write_bytes(b"not the pinned bytes")
    with pytest.raises(ChecksumError):
        ensure_data(root)
    assert not target(root).exists()
    assert not list(root.rglob("*.part"))


def test_command_columns_sort_numerically():
    assert ordered_columns(["cmd_10", "cmd_2", "value"]) == ["value", "cmd_2", "cmd_10"]


def test_array_hash_is_independent_of_memory_layout():
    expected = sha256(ARRAY.astype("<f8").tobytes(order="C"))
    assert array_sha256(np.asfortranarray(ARRAY)) == expected


@pytest.fixture
def tranad_repo(tmp_path, monkeypatch, remote):
    """A local git repository laid out like the TranAD fallback."""
    repo = tmp_path / "tranad"
    data = repo / "data" / "SMAP_MSL"
    (data / "train").mkdir(parents=True)
    np.save(data / "train" / "A-1.npy", ARRAY)
    (data / LABELS).write_bytes(LABEL_BYTES)

    def git(*args):
        identity = ["-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.autocrlf=false"]
        done = subprocess.run(
            ["git", *identity, "-C", str(repo), *args], check=True, capture_output=True, text=True
        )
        return done.stdout.strip()

    git("init", "-q")
    git("add", "-A")
    git("commit", "-qm", "data")
    monkeypatch.setattr(download, "TRANAD_URL", repo.as_uri())
    monkeypatch.setattr(download, "TRANAD_COMMIT", git("rev-parse", "HEAD"))
    return data


def test_fallback_is_verified_against_the_same_manifest(tranad_repo, root):
    ensure_data(root, source="tranad")
    assert np.array_equal(np.load(root / "train" / "A-1.npy"), ARRAY)
    assert (root / LABELS).read_bytes() == LABEL_BYTES


def test_fallback_with_different_values_raises(tranad_repo, root):
    np.save(tranad_repo / "train" / "A-1.npy", ARRAY + 1)
    subprocess.run(
        ["git", "-C", str(tranad_repo), "-c", "user.name=t", "-c", "user.email=t@t",
         "commit", "-qam", "changed"],
        check=True,
    )
    head = subprocess.run(
        ["git", "-C", str(tranad_repo), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    download.TRANAD_COMMIT = head  # restored by the monkeypatch in tranad_repo
    with pytest.raises(ChecksumError):
        ensure_data(root, source="tranad")
    assert not (root / "train" / "A-1.npy").exists()


@pytest.fixture
def tree(remote, monkeypatch, tmp_path):
    """Publish the file listing that Hugging Face would, and point the writer at it."""
    stream = (remote / STREAM).read_bytes()
    listing = [
        {"type": "file", "path": STREAM, "size": len(stream), "lfs": {"oid": sha256(stream)}},
        {"type": "file", "path": LABELS, "size": len(LABEL_BYTES)},
        {"type": "file", "path": "data/train/T-10.parquet", "size": 1, "lfs": {"oid": "0"}},
        {"type": "file", "path": "README.md", "size": 1},
    ]
    (remote / "tree.json").write_text(json.dumps(listing))
    monkeypatch.setattr(download, "HF_TREE", f"{download.HF_BASE}/tree.json")
    monkeypatch.setattr(download, "LABELS_SHA256", sha256(LABEL_BYTES))
    monkeypatch.setattr(download, "MANIFEST_PATH", tmp_path / "new_manifest.json")
    return remote


def test_write_manifest_covers_only_labeled_channels(tree, root):
    download.write_manifest(root)
    entries = Manifest.load(download.MANIFEST_PATH).entries
    assert [e.path for e in entries] == [STREAM, LABELS]
    assert entries[0].array_sha256 == array_sha256(ARRAY)


def test_write_manifest_refuses_to_overwrite(tree, root):
    download.write_manifest(root)
    before = download.MANIFEST_PATH.read_bytes()
    with pytest.raises(FileExistsError):
        download.write_manifest(root)
    assert download.MANIFEST_PATH.read_bytes() == before


def test_write_manifest_checks_published_hash(tree, root):
    (tree / STREAM).write_bytes(parquet_bytes(ARRAY + 1))
    with pytest.raises(ChecksumError):
        download.write_manifest(root)
    assert not download.MANIFEST_PATH.exists()


def test_fallback_repairs_a_damaged_parquet_file(tranad_repo, root):
    # The loader prefers parquet, so a damaged one must not survive a fallback run.
    ensure_data(root)
    target(root).write_bytes(b"damaged")
    ensure_data(root, source="tranad")
    assert not target(root).exists()
    assert np.array_equal(np.load(root / "train" / "A-1.npy"), ARRAY)
