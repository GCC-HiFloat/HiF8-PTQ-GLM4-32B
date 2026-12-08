"""Two-stage GLM evaluation over complete, unpadded batches."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import torch
import torch_npu
from transformers.masking_utils import create_causal_mask

from hif8_lab.quantization.batching import sample_batch_shape


class GlmPipeline:
    def __init__(self, model):
        if model.config.model_type != "glm4" or model.config._attn_implementation != "eager":
            raise ValueError("Pipeline scoring requires a supported eager decoder")
        self.model, self.core = model, model.model
        devices = [next(layer.parameters()).device for layer in self.core.layers]
        self.first, self.last = devices[0], devices[-1]
        self.split = devices.index(self.last)
        if (self.first == self.last or
                devices != [self.first] * self.split + [self.last] * (len(devices) - self.split) or
                self.core.embed_tokens.weight.device != self.first or model.lm_head.weight.device != self.last):
            raise ValueError("Pipeline requires two contiguous resident stages, embedding first and head last")
        self.transfer_stream = torch.npu.Stream(device=self.last)

    @torch.inference_mode()
    def first_stage(self, ids):
        torch.npu.set_device(self.first)
        token = sample_batch_shape.set(tuple(ids.shape))
        try:
            hidden = self.core.embed_tokens(ids.to(self.first))
            position = torch.arange(ids.shape[1], device=self.first)
            position_ids = position.unsqueeze(0)
            mask = create_causal_mask(config=self.core.config, input_embeds=hidden, attention_mask=None,
                                      cache_position=position, past_key_values=None, position_ids=position_ids)
            rotary = getattr(self.core.rotary_emb, "_old_forward", self.core.rotary_emb.forward)
            cos, sin = rotary(hidden, position_ids=position_ids)
            for layer in self.core.layers[:self.split]:
                hidden = layer(hidden, attention_mask=mask, position_embeddings=(cos, sin),
                               position_ids=position_ids, past_key_values=None, use_cache=False, cache_position=position)
            ready = torch.npu.Event()
            ready.record()
            ready.synchronize()
            source = (hidden, mask, cos, sin, position)
            with torch.npu.device(self.last), torch.npu.stream(self.transfer_stream):
                transferred = tuple(x.to(self.last, non_blocking=True) if x is not None else None for x in source)
                copied = torch.npu.Event()
                copied.record()
            return transferred, copied, source, tuple(ids.shape)
        finally:
            sample_batch_shape.reset(token)

    @torch.inference_mode()
    def last_stage(self, packet):
        transferred, copied, source, shape = packet
        torch.npu.set_device(self.last)
        token = sample_batch_shape.set(shape)
        try:
            torch.npu.current_stream(self.last).wait_event(copied)
            hidden, mask, cos, sin, position = transferred
            for layer in self.core.layers[self.split:]:
                hidden = layer(hidden, attention_mask=mask, position_embeddings=(cos, sin),
                               position_ids=position.unsqueeze(0), past_key_values=None,
                               use_cache=False, cache_position=position)
            logits = self.model.lm_head(self.core.norm(hidden))
            done = torch.npu.Event()
            done.record()
            done.synchronize()
            return logits
        finally:
            sample_batch_shape.reset(token)

    def batches(self, inputs, mode):
        if mode == "serial":
            for ids in inputs:
                yield self.last_stage(self.first_stage(ids))
        elif mode == "threaded":
            with ThreadPoolExecutor(max_workers=1) as first, ThreadPoolExecutor(max_workers=1) as last:
                pending = deque()
                for ids in inputs:
                    packet = first.submit(self.first_stage, ids)
                    pending.append(last.submit(lambda future: self.last_stage(future.result()), packet))
                    if len(pending) == 2:
                        yield pending.popleft().result()
                while pending:
                    yield pending.popleft().result()
        else:
            raise ValueError(f"Unsupported pipeline mode: {mode}")
