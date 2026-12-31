import os
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.file_security import read_regular_file, _reject_reparse_points


def test_reads_only_approved_regular_file(tmp_path):
    path = tmp_path / "reference.jsonl"
    path.write_bytes(b"reference")
    assert read_regular_file(path, allowed_root=tmp_path, max_bytes=9) == b"reference"
    assert read_regular_file(path.name, allowed_root=tmp_path, max_bytes=9) == b"reference"


@pytest.mark.parametrize("path", ["../outside.jsonl", "nested/../../outside.jsonl"])
def test_rejects_parent_traversal(tmp_path, path):
    with pytest.raises(ValueError, match="approved directory"):
        read_regular_file(path, allowed_root=tmp_path, max_bytes=100)


def test_rejects_absolute_file_outside_root(tmp_path):
    with pytest.raises(ValueError, match="outside"):
        read_regular_file(tmp_path.parent / "outside.jsonl", allowed_root=tmp_path, max_bytes=100)


def test_rejects_relative_root(tmp_path):
    with pytest.raises(ValueError, match="absolute"):
        read_regular_file("reference.jsonl", allowed_root="reference", max_bytes=100)


def test_rejects_oversized_file(tmp_path):
    path = tmp_path / "large.jsonl"
    path.write_bytes(b"x" * 101)
    with pytest.raises(ValueError, match="allowed size"):
        read_regular_file(path, allowed_root=tmp_path, max_bytes=100)


def test_rejects_directory(tmp_path):
    with pytest.raises((ValueError, OSError)):
        read_regular_file(tmp_path, allowed_root=tmp_path, max_bytes=100)


@pytest.mark.parametrize("attributes", [stat.S_IFLNK, stat.S_IFREG])
def test_windows_reparse_and_symlink_guard(tmp_path, monkeypatch, attributes):
    target = tmp_path / "reference.jsonl"
    original = Path.lstat

    def lstat(path):
        if path == target:
            return SimpleNamespace(st_mode=attributes, st_file_attributes=0x400)
        return original(path)

    monkeypatch.setattr(Path, "lstat", lstat)
    with pytest.raises(ValueError, match="Symlinks and reparse points"):
        _reject_reparse_points(target)


def test_symlink_guard_including_parent_components(tmp_path, monkeypatch):
    target = tmp_path / "linked" / "reference.jsonl"
    original = Path.lstat

    def lstat(path):
        if path == target.parent:
            return SimpleNamespace(st_mode=stat.S_IFLNK, st_file_attributes=0x400)
        return original(path)

    monkeypatch.setattr(Path, "lstat", lstat)
    with pytest.raises(ValueError, match="Symlinks"):
        _reject_reparse_points(target)


def test_does_not_follow_linked_parent_directories(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret"
    secret.write_bytes(b"must not be read")
    root = tmp_path / "reference"
    root.mkdir()
    if os.name == "nt":
        # Junction creation does not require Windows symlink privileges.
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(root / "parent"), str(outside)],
            check=True, capture_output=True, timeout=10,
        )
    else:
        (root / "parent").symlink_to(outside, target_is_directory=True)
        (root / "link").symlink_to(secret)
        with pytest.raises(OSError):
            read_regular_file(root / "link", allowed_root=root, max_bytes=100)
    with pytest.raises((ValueError, OSError)):
        read_regular_file(root / "parent" / "secret", allowed_root=root, max_bytes=100)
