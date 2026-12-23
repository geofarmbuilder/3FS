"""Resolve the filesystem containing the actual storage directory on Linux."""
import subprocess
from pathlib import Path


def hf3fs_root(directory):
    root = Path(directory).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    result = subprocess.run(
        ["findmnt", "--noheadings", "--output", "FSTYPE", "--target", str(root)],
        check=True, text=True, capture_output=True,
    )
    if result.stdout.strip() != "fuse.hf3fs":
        raise ValueError(f"{root} is not on a fuse.hf3fs mount")
    return root
