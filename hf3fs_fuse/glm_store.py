"""Immutable full-page storage under a mounted 3FS directory."""
import hashlib
import json
import os
import tempfile
from pathlib import Path


class PageStore:
    """revision must identify weights, quantization and the index-layer mapping."""

    def __init__(self, root, revision):
        if not revision:
            raise ValueError("model/layout revision required")
        self.root = Path(root)
        self.revision = revision

    def _path(self, prefix, layer, layout, shard):
        if len(bytes.fromhex(prefix)) != 32 or len(prefix) != 64:
            raise ValueError("expected a SHA-256 digest of the cumulative token prefix")
        if layout not in ("prefill-fp8", "decode-kv324", "index", "draft"):
            raise ValueError("unknown layout")
        if layer < 0 or (shard is not None and shard < 0):
            raise ValueError("negative layer or shard")
        key = [1, self.revision, prefix.lower(), layer, layout, shard]
        name = hashlib.sha256(json.dumps(key).encode()).hexdigest()
        return self.root / name[:2] / name[2:]

    def put(self, prefix, layer, layout, shard, page):
        """Use shard=None only for replicas. Conflicting writes fail visibly."""
        path = self._path(prefix, layer, layout, shard)
        page = bytes(page)
        width = {"prefill-fp8": 656, "decode-kv324": 324}.get(layout)
        if not page or (width and len(page) != 64 * width):
            raise ValueError("invalid full-page payload size")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            name = tmp.name
        try:
            with open(name, "wb") as output:
                output.write(hashlib.sha256(page).digest())
                output.write(page)
                output.flush()
                os.fsync(output.fileno())
            try:
                os.link(name, path)
            except FileExistsError:
                if self.get(prefix, layer, layout, shard) != page:
                    raise ValueError("conflicting page for the same immutable key")
        finally:
            os.unlink(name)

    def get(self, prefix, layer, layout, shard):
        record = self._path(prefix, layer, layout, shard).read_bytes()
        checksum, page = record[:32], record[32:]
        if hashlib.sha256(page).digest() != checksum:
            raise ValueError("page checksum mismatch")
        return page
