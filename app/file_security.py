"""Bounded reads of operator-approved files, without following symlinks."""

import os
import stat
from pathlib import Path


def read_regular_file(path: str | Path, *, allowed_root: str | Path, max_bytes: int) -> bytes:
    root = Path(allowed_root)
    candidate = Path(path)
    if not root.is_absolute() or ".." in root.parts or ".." in candidate.parts:
        raise ValueError("File paths must remain within an absolute approved directory")
    target = candidate if candidate.is_absolute() else root / candidate
    try:
        target.relative_to(root)
    except ValueError:
        raise ValueError("File path is outside the approved directory") from None

    if os.name == "posix":
        # Walk from / using held directory descriptors. O_NOFOLLOW protects
        # every component, including the root, against symlink replacement.
        directory = os.open(target.anchor, os.O_RDONLY | os.O_DIRECTORY)
        try:
            for part in target.parts[1:-1]:
                next_directory = os.open(
                    part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                    dir_fd=directory,
                )
                os.close(directory)
                directory = next_directory
            descriptor = os.open(
                target.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                dir_fd=directory,
            )
        finally:
            os.close(directory)
    else:
        # Windows roots must additionally be protected by directory ACLs.
        # Reject all reparse points (including junctions), not just symlinks.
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


def _reject_reparse_points(path: Path) -> None:
    for component in (*reversed(path.parents), path):
        info = component.lstat()
        if stat.S_ISLNK(info.st_mode) or (
            getattr(info, "st_file_attributes", 0)
            & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
        ):
            raise ValueError("Symlinks and reparse points are not allowed")
