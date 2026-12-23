"""Integration contract against the deployed SGLang module, using CPU pools."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from sglang.srt.mem_cache.hicache_storage import HiCacheStorageConfig, PoolName, PoolTransfer
from sglang.srt.mem_cache.storage.backend_factory import StorageBackendFactory


class HostPage:
    page_size = 2

    def __init__(self, seed):
        self.value = torch.arange(seed, seed + 12, dtype=torch.int16)

    def get_dummy_flat_data_page(self):
        return torch.empty_like(self.value)

    def get_data_page(self, offset, flat=True):
        assert offset == 0 and flat
        return self.value

    def set_from_flat_data_page(self, offset, data):
        assert offset == 0
        self.value.copy_(data)


class FactoryIntegration(unittest.TestCase):
    def test_two_clients_partial_sidecar_and_byte_parity(self):
        with tempfile.TemporaryDirectory() as directory:
            options = dict(backend_name="glm3fs", module_path="hf3fs_fuse.glm_hicache",
                           class_name="GLMHiCache", root=directory, weights_revision="w",
                           draft_revision="d", layout="kv324", layout_revision="1", page_size=2,
                           required_pools=["kv", "draft"])
            cfg = HiCacheStorageConfig(0, 1, 0, 1, 0, 1, True, False, True, "glm", extra_config=options)
            with patch("hf3fs_fuse.glm_hicache.hf3fs_root", return_value=Path(directory)):
                writer, reader = [StorageBackendFactory.create_backend("dynamic", cfg, None) for _ in range(2)]
            names = [PoolName.KV, PoolName.DRAFT]
            clients = []
            for i, backend in enumerate([writer, reader]):
                pages = [HostPage(i * 50 + j * 20) for j in range(2)]
                clients.append(pages)
                backend.register_mem_pool_host(pages[0])
                for name, page in zip(names, pages):
                    backend.register_mem_host_pool_v2(page, name)
                backend.on_host_pools_registered()
            transfers = [PoolTransfer(name, host_indices=torch.tensor([0, 1]), keys=["prefix"]) for name in names]
            with self.assertRaisesRegex(ValueError, "V2"):
                reader.batch_get_v1(["prefix"], transfers[0].host_indices)
            writer.batch_set_v2(transfers[:1])
            self.assertEqual(reader.batch_exists_v2(["prefix"], transfers).kv_hit_pages, 0)
            writer.batch_set_v2(transfers[1:])
            self.assertEqual(reader.batch_exists_v2(["prefix"], transfers).kv_hit_pages, 1)
            self.assertEqual(reader.batch_get_v2(transfers), {name: [True] for name in names})
            for src, dst in zip(*clients):
                self.assertTrue(torch.equal(src.value, dst.value))
