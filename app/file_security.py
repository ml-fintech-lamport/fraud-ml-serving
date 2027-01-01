"""Bounded reads of operator-approved files, without following symlinks."""

import os
import stat
from pathlib import Path, PurePath, PureWindowsPath
from string import ascii_letters


def read_regular_file(path: str | Path, *, allowed_root: str | Path, max_bytes: int) -> bytes:
    root = Path(allowed_root)
    candidate = Path(path)
    target = Path(_path_within_root(candidate, root))

    if os.name == "posix":
        descriptor = _open_posix_file(target)
    else:
        # Windows roots must additionally be protected by directory ACLs.
        _reject_reparse_points(target)
        descriptor = os.open(target, os.O_RDONLY | os.O_BINARY)

    with os.fdopen(descriptor, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size > max_bytes:
            raise ValueError("Expected a regular file within the allowed size")
        if os.name == "nt":
            _reject_reparse_points(target)
            if not os.path.samestat(info, target.stat(follow_symlinks=False)):
                raise ValueError("File changed during validation")
        data = stream.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise ValueError("File exceeds the allowed size")
        return data


def _path_within_root(candidate: PurePath, root: PurePath) -> PurePath:
    if not root.is_absolute() or ".." in root.parts or ".." in candidate.parts:
        raise ValueError("File paths must remain within an absolute approved directory")
    if candidate.anchor and not candidate.is_absolute():
        raise ValueError("Anchored file paths must be absolute")
    if isinstance(root, PureWindowsPath):
        _validate_windows_path(root)
        _validate_windows_path(candidate)
    elif root.anchor != "/" or candidate.anchor not in ("", "/"):
        raise ValueError("File paths must use the local filesystem root")

    try:
        relative = candidate.relative_to(root) if candidate.is_absolute() else candidate
    except ValueError:
        raise ValueError("File path is outside the approved directory") from None
    if not relative.parts:
        raise ValueError("Expected a file within the approved directory")
    # Retain the approved root's spelling even on case-sensitive NTFS directories.
    return root / relative


def _validate_windows_path(path: PureWindowsPath) -> None:
    if path.anchor and (
        len(path.drive) != 2 or path.drive[0] not in ascii_letters or path.drive[1] != ":"
    ):
        raise ValueError("Expected a local Windows drive path")

    components = path.parts[1:] if path.anchor else path.parts
    for part in components:
        if (
            part.endswith((".", " "))
            or PureWindowsPath(part).is_reserved()
            or any(char in '<>:"|?*' or ord(char) < 32 for char in part)
        ):
            raise ValueError("Unsafe Windows path component")


def _open_posix_file(target: Path) -> int:
    # Walk from / using held directory descriptors. O_NOFOLLOW protects
    # every component, including the root, against symlink replacement.
    directory = os.open("/", os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in target.parts[1:-1]:
            next_directory = os.open(
                part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=directory,
            )
            os.close(directory)
            directory = next_directory
        return os.open(
            target.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
            dir_fd=directory,
        )
    finally:
        os.close(directory)


def _reject_reparse_points(path: Path) -> None:
    for component in (*reversed(path.parents), path):
        info = component.lstat()
        if stat.S_ISLNK(info.st_mode) or (
            getattr(info, "st_file_attributes", 0)
            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        ):
            raise ValueError("Symlinks and reparse points are not allowed")
