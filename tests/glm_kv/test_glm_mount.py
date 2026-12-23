from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from subprocess import CompletedProcess
from hf3fs_fuse.glm_mount import hf3fs_root


class MountTest(TestCase):
    def test_mount_type_of_resolved_target(self):
        with TemporaryDirectory() as temp, patch("subprocess.run") as run:
            target = Path(temp).resolve()
            run.return_value = CompletedProcess([], 0, "xfs\n")
            with self.assertRaises(ValueError):
                hf3fs_root(target)
            run.return_value = CompletedProcess([], 0, "fuse.hf3fs\n")
            self.assertEqual(hf3fs_root(target), target)
            self.assertEqual(run.call_args.args[0][-2:], ["--target", str(target)])
