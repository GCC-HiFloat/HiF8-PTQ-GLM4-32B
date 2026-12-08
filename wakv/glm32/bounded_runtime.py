"""Release temporary tensors at complete-generation boundaries."""
import gc
import json

import torch

from ..model import memory, sync
from .nine_runtime import Runtime


def reclaim():
    sync()
    collected = gc.collect()
    for device in range(torch.npu.device_count()):
        with torch.npu.device(device):
            torch.npu.empty_cache()
    print("MEMORY_RECLAIM", collected, json.dumps(memory()), flush=True)


class BoundedRuntime(Runtime):
    def generate(self, lm, original, context, max_length, stop, **kwargs):
        batch = context.shape[0]
        if batch == 16 and context.shape[1] > 1024:
            return super().generate(lm, original, context, max_length, stop, **kwargs)
        reclaim()
        return super().generate(lm, original, context, max_length, stop, **kwargs)
