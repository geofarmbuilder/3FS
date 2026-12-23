import hashlib
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hf3fs_fuse.glm_store import PageStore
from hf3fs_fuse.glm_codec import pack_kv324, unpack_kv324


class GlmPagesTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = PageStore(self.root, "target-and-draft-revision")
        self.key = hashlib.sha256(b"fixture prefix").hexdigest(), 17
        self.data = bytes(range(256)) * 72
        self.scales = bytes(reversed(range(256))) * 9

    def test_tp8_replicas(self):
        page = pack_kv324(self.data, self.scales)
        key = (*self.key, "decode-kv324", None)
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda _: self.store.put(*key, page), range(8)))
        restored = self.store.get(*key)
        self.assertEqual(restored, self.data + self.scales)
        self.assertEqual(unpack_kv324(restored), (self.data, self.scales))
        with self.assertRaises(ValueError):
            self.store.put(*key, bytes(len(page)))
        self.assertEqual(len(list(self.root.glob("*/*"))), 1)

    def test_namespaces(self):
        for layout, page in (("prefill-fp8", bytes(64 * 656)), ("draft", b"draft"),
                             ("index", b"index")):
            for shard in (0, 1):
                self.store.put(*self.key, layout, shard, page)
        self.assertEqual(len(list(self.root.glob("*/*"))), 6)
        with self.assertRaises(FileNotFoundError):
            PageStore(self.root, "new revision").get(*self.key, "draft", 0)

    def test_bad_sizes_and_corruption(self):
        with self.assertRaises(ValueError):
            pack_kv324(self.data[:-1], self.scales)
        with self.assertRaises(ValueError):
            unpack_kv324(self.data)
        key = (*self.key, "decode-kv324", 0)
        with self.assertRaises(ValueError):
            self.store.put(*key, self.data)
        self.store.put(*key, self.data + self.scales)
        next(self.root.glob("*/*")).write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.store.get(*key)
