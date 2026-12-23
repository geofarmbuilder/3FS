"""Dynamic storage backend for the OCC SGLang packed host-page interface."""
import torch

from sglang.srt.mem_cache.hicache_storage import HiCacheFile, PoolName, PoolTransfer

from .glm_mount import hf3fs_root
from .glm_records import Records


class GLMHiCache(HiCacheFile):
    def __init__(self, storage_config, kwargs):
        cfg = storage_config
        if cfg.unified_suffixes is not None:
            raise ValueError("GLM packed sidecars require the legacy page layout")
        self._init_config_suffix(cfg)
        options = cfg.extra_config
        identity = {key: options[key] for key in
                    ("weights_revision", "draft_revision", "layout_revision", "page_size")}
        if not all(identity.values()):
            raise ValueError("Missing GLM page identity")
        layout = options["layout"]
        if layout not in ("fp8", "kv324"):
            raise ValueError(f"Unsupported GLM page layout: {layout}")
        identity["layout"] = layout
        self.page_size = identity["page_size"]
        self.required = tuple(options["required_pools"])
        if PoolName.KV not in self.required:
            raise ValueError("required_pools must include kv")
        identity.update(model=cfg.model_name, tp=cfg.tp_size, pp=cfg.pp_size,
                        cp=cfg.attn_cp_size, dcp=cfg.dcp_size, required=sorted(self.required))
        self.records = Records(hf3fs_root(options["root"]), identity)
        self.registered_pools = {}

    def register_mem_pool_host(self, mem_pool_host):
        if mem_pool_host.page_size != self.page_size:
            raise ValueError("Configured page size differs from host KV page size")
        super().register_mem_pool_host(mem_pool_host)
        self.register_mem_host_pool_v2(mem_pool_host, PoolName.KV)

    def on_host_pools_registered(self):
        missing = set(self.required).difference(self.registered_pools)
        if missing:
            raise ValueError(f"Unregistered GLM pools: {sorted(missing)}")

    def _get_file(self, suffixed, target_location):
        size = target_location.numel() * target_location.element_size()
        payload = self.records.get(suffixed, size)
        if payload is None:
            return None
        tensor = torch.frombuffer(bytearray(payload), dtype=target_location.dtype)
        target_location.copy_(tensor.reshape(target_location.shape))
        return target_location

    def _set_file(self, suffixed, value):
        self.records.put(suffixed, value.contiguous().view(torch.uint8).numpy().tobytes())
        return True

    def _file_exists(self, key):
        return self.records.get(key) is not None

    def _collect_existing_component_keys(self, keys, pool_transfers=None):
        names = {PoolName.KV, *(t.name for t in pool_transfers or [])}
        return {stem + ".bin" for name in names for key in keys
                for stem in self._get_component_keys(key, name) if self._file_exists(stem)}

    def batch_exists_v2(self, keys, pool_transfers=None, extra_info=None):
        transfers = list(pool_transfers or [])
        supplied = {t.name for t in transfers}
        transfers.extend(PoolTransfer(name) for name in self.required
                         if name != PoolName.KV and name not in supplied)
        return super().batch_exists_v2(keys, transfers, extra_info)

    def exists(self, key):
        return bool(self.batch_exists_v2([key]).kv_hit_pages)

    def batch_get_v1(self, keys, host_indices, extra_info=None):
        if set(self.required) != {PoolName.KV}:
            raise ValueError("Sidecar pages require V2 transfers")
        transfer = PoolTransfer(PoolName.KV, host_indices=host_indices, keys=keys)
        return self.batch_get_v2([transfer])[PoolName.KV]

    def batch_set_v1(self, keys, host_indices, extra_info=None):
        if set(self.required) != {PoolName.KV}:
            raise ValueError("Sidecar pages require V2 transfers")
        transfer = PoolTransfer(PoolName.KV, host_indices=host_indices, keys=keys)
        return self.batch_set_v2([transfer])[PoolName.KV]

    def clear(self):
        raise NotImplementedError("Clearing shared immutable GLM pages is unsupported")
