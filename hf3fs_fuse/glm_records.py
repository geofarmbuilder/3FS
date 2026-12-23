"""hf3fs_fuse/glm_records.py — immutable opaque packed byte records.

Records are stored under <root>/<ns>/<keyhash> where ns is SHA-256 of the
canonical JSON identity and keyhash is SHA-256 of the UTF-8 key.  Each
record file is a fixed header (magic, payload length, SHA-256 digest)
followed by the payload bytes.  Publication is atomic: a fully written,
fsynced same-directory temporary file is linked into place (first writer
wins).  Pure standard library; no credentials.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
from pathlib import Path

__all__ = ["Records"]

_MAGIC = b"GLMREC01"
_HEADER = struct.Struct(">8sQ32s")  # magic, payload length, SHA-256 digest


class Records:
    """Content-addressed immutable byte-record store under a root directory."""

    def __init__(self, root: Path, identity: dict) -> None:
        if not isinstance(identity, dict):
            raise TypeError("identity must be a dict")
        self._root = Path(root)
        canonical = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
        self._dir = self._root / hashlib.sha256(canonical).hexdigest()

    def _record_path(self, key: str) -> Path:
        if not isinstance(key, str):
            raise TypeError("key must be str")
        return self._dir / hashlib.sha256(key.encode("utf-8")).hexdigest()

    def put(self, key: str, data: bytes) -> Path:
        """Publish data under key; first writer wins, identical put is idempotent.

        Raises ValueError on a conflicting differing record.  The temporary
        file is always removed.
        """
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("data must be bytes-like")
        payload = bytes(data)
        path = self._record_path(key)
        blob = _HEADER.pack(_MAGIC, len(payload), hashlib.sha256(payload).digest()) + payload

        self._dir.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self._dir, prefix=".tmp-", suffix=".rec")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(blob)
                f.flush()
                os.fsync(f.fileno())
            try:
                os.link(tmp, path)  # atomic: fails if a record already exists
            except FileExistsError:
                try:
                    existing = path.read_bytes()
                except FileNotFoundError:
                    os.link(tmp, path)  # record vanished mid-check: claim it
                    return path
                if existing != blob:
                    raise ValueError(f"conflicting record for key {key!r}")
        finally:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
        return path

    def get(self, key: str, expected_size: int | None = None) -> bytes | None:
        """Return payload bytes for key, or None if absent.

        Verifies header length, payload size and SHA-256; corruption or an
        unexpected size raises ValueError.
        """
        path = self._record_path(key)
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            return None
        if len(raw) < _HEADER.size:
            raise ValueError(f"corrupt record for key {key!r}: truncated header")
        magic, length, digest = _HEADER.unpack(raw[: _HEADER.size])
        payload = raw[_HEADER.size:]
        if magic != _MAGIC:
            raise ValueError(f"corrupt record for key {key!r}: bad magic")
        if len(payload) != length:
            raise ValueError(f"corrupt record for key {key!r}: size {len(payload)} != header {length}")
        if hashlib.sha256(payload).digest() != digest:
            raise ValueError(f"corrupt record for key {key!r}: SHA-256 mismatch")
        if expected_size is not None and len(payload) != expected_size:
            raise ValueError(f"record for key {key!r}: size {len(payload)} != expected {expected_size}")
        return payload
