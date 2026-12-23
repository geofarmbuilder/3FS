"""Resolve GLM target layers at the boundary between SGLang and storage."""
from dataclasses import dataclass


@dataclass(frozen=True)
class TargetLayout:
    # Values come from the model and the running partition, not from rank order.
    stage_lengths: tuple[int, ...]
    # Global target layer -> physical index pool layer, including IndexShare aliases.
    index_pool_layers: tuple[int, ...]

    def __post_init__(self):
        if any(n <= 0 for n in self.stage_lengths) or sum(self.stage_lengths) != 78:
            raise ValueError('target partition must cover 78 layers')
        if len(self.index_pool_layers) != 78 or set(self.index_pool_layers) != set(range(21)):
            raise ValueError('index mapping must cover 78 layers and 21 physical pools')

    def layers(self, stage, local_layer):
        if not 0 <= stage < len(self.stage_lengths):
            raise IndexError(stage)
        if not 0 <= local_layer < self.stage_lengths[stage]:
            raise IndexError(local_layer)
        target = sum(self.stage_lengths[:stage]) + local_layer
        return target, self.index_pool_layers[target]
