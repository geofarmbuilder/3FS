import unittest
from hf3fs_fuse.glm_layout import TargetLayout


class PartitionTest(unittest.TestCase):
    def test_topology_does_not_change_global_keys(self):
        fixture_map = tuple(i * 21 // 78 for i in range(78))
        pp4 = TargetLayout((18, 20, 20, 20), fixture_map)
        pp1 = TargetLayout((78,), fixture_map)
        got = [pp4.layers(stage, local) for stage, count in enumerate(pp4.stage_lengths)
               for local in range(count)]
        self.assertEqual(got, [pp1.layers(0, i) for i in range(78)])
        self.assertEqual(len({index for _, index in got}), 21)
        with self.assertRaises(IndexError):
            pp4.layers(0, 18)
