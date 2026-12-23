import tempfile
import unittest
from pathlib import Path

from hf3fs_fuse.glm_records import Records


class RecordTests(unittest.TestCase):
    def test_shared_clients_and_immutable_conflicts(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            writer = Records(root, {"stage": 0})
            reader = Records(root, {"stage": 0})
            data = b"\x00\xff" * 4000
            path = writer.put("engine/key", data)
            self.assertEqual(reader.get("engine/key", len(data)), data)
            self.assertEqual(reader.put("engine/key", data), path)
            with self.assertRaises(ValueError):
                reader.put("engine/key", data[::-1])
            self.assertIsNone(Records(root, {"stage": 1}).get("engine/key"))
            with path.open("r+b") as fp:
                fp.seek(-1, 2)
                fp.write(b"\x01")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                reader.get("engine/key")
