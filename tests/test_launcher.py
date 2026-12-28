"""The one-command launchers (design §10). Nothing here installs or starts a server."""

import contextlib
import os
import shutil
import socket
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WINDOWS = os.name == "nt"


def bash() -> str | None:
    """Git's bash on Windows: the `bash` on PATH there can be the WSL stub."""
    if not WINDOWS:
        return shutil.which("bash")
    git = shutil.which("git")
    # git.exe may be found in Git\\cmd or Git\\mingw64\\bin
    for folder in Path(git).parents if git else []:
        if (folder / "bin" / "bash.exe").is_file() and (folder / "cmd" / "git.exe").is_file():
            return str(folder / "bin" / "bash.exe")
    return None


def launch(folder: Path) -> subprocess.CompletedProcess:
    if WINDOWS:
        command = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                   str(folder / "start.ps1"), "-NoBrowser"]
    else:
        command = [bash(), str(folder / "start.sh"), "--no-browser"]
    return subprocess.run(command, capture_output=True, text=True, timeout=120)


@contextlib.contextmanager
def occupied(port: int):
    """Listen on the port. Yields our pid, or None if someone else already listens there."""
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            yield None
            return
        sock.listen()
        yield os.getpid()


@pytest.mark.xdist_group("launcher_ports")
@pytest.mark.parametrize("port", [8000, 3000])
def test_occupied_port_is_named_and_nothing_is_set_up(port, tmp_path):
    folder = tmp_path / "a folder with spaces"
    folder.mkdir()
    for name in ("start.ps1", "start.sh"):
        shutil.copy(ROOT / name, folder / name)
    with occupied(port) as pid:
        done = launch(folder)
    assert done.returncode == 1, done.stdout + done.stderr
    assert f"Port {port} is already in use by " in done.stdout
    if pid:
        assert f"PID {pid}" in done.stdout
    assert sorted(p.name for p in folder.iterdir()) == ["start.ps1", "start.sh"]


@pytest.mark.skipif(bash() is None, reason="no bash")
def test_start_sh_parses():
    done = subprocess.run([bash(), "-n", str(ROOT / "start.sh")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_start_sh_has_unix_line_endings():
    assert b"\r" not in (ROOT / "start.sh").read_bytes()
    assert "*.sh text eol=lf" in (ROOT / ".gitattributes").read_text(encoding="utf-8")


@pytest.mark.parametrize("name", ["start.ps1", "start.sh"])
def test_servers_bind_to_this_machine_only(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    assert "'-H', '127.0.0.1'" in text or "-H 127.0.0.1" in text
