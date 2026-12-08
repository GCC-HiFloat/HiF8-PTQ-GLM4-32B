"""Length-bucketed harness scoring without padding or cross-sample statistics."""
from collections import defaultdict
from unittest.mock import patch

import torch
from lm_eval.models.huggingface import HFLM


class UnpaddedHFLM(HFLM):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.backend != "causal":
            raise NotImplementedError("Unpadded scoring currently supports causal models")
        self.batch_report = {"strategy": "equal_effective_input_length", "max_batch_size": self.batch_size,
                             "use_cache": False, "forward_batches": 0, "input_tokens": 0, "shapes": {}}

    @torch.inference_mode()
    def _model_call(self, inps, attn_mask=None, labels=None):
        shape = "x".join(map(str, inps.shape))
        self.batch_report["forward_batches"] += 1
        self.batch_report["input_tokens"] += inps.numel()
        self.batch_report["shapes"][shape] = self.batch_report["shapes"].get(shape, 0) + 1
        with patch.object(self.model.config, "use_cache", False):
            return super()._model_call(inps, attn_mask=attn_mask, labels=labels)

    def _loglikelihood_tokens(self, requests, disable_tqdm=False, override_bs=None):
        buckets = defaultdict(list)
        for index, request in enumerate(requests):
            length = min(len(request[1]) + len(request[2]) - 1, self.max_length)
            buckets[length].append((index, request))
        results = [None] * len(requests)
        completed = 0
        for length in sorted(buckets, reverse=True):
            entries = buckets[length]
            answers = super()._loglikelihood_tokens([request for _, request in entries],
                                                     disable_tqdm=True, override_bs=override_bs)
            for (index, _), answer in zip(entries, answers, strict=True):
                results[index] = answer
            completed += len(entries)
            if not disable_tqdm:
                print(f"SCORED {completed}/{len(requests)} length={length}", flush=True)
        return results
