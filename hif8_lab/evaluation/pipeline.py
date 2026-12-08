"""Pipeline scoring with the harness's original ordering and continuation cache."""
from collections import defaultdict

import torch
import torch.nn.functional as F
from lm_eval.models.utils import Collator

from hif8_lab.models.pipeline import GlmPipeline
from .batching import UnpaddedHFLM


class PipelineHFLM(UnpaddedHFLM):
    def __init__(self, *args, pipeline_mode, **kwargs):
        super().__init__(*args, **kwargs)
        if pipeline_mode not in {"serial", "threaded"} or self.batch_size == "auto":
            raise ValueError("Pipeline requires serial/threaded mode and a fixed batch limit")
        self.pipeline_mode = pipeline_mode
        self.pipeline = GlmPipeline(self.model)
        self.pipeline_report = {"mode": pipeline_mode, "split_layer": self.pipeline.split,
                                "devices": [str(self.pipeline.first), str(self.pipeline.last)],
                                "max_inflight_batches": 2 if pipeline_mode == "threaded" else 1,
                                "microbatch": "unchanged_harness_batch", "use_cache": False}

    def generate_until(self, requests, disable_tqdm=False):
        raise NotImplementedError("Pipeline evaluation currently supports loglikelihood scoring only")

    @torch.inference_mode()
    def _loglikelihood_tokens(self, requests, disable_tqdm=False, override_bs=None):
        buckets = defaultdict(list)
        for index, request in enumerate(requests):
            length = min(len(request[1]) + len(request[2]) - 1, self.max_length)
            buckets[length].append((index, request))
        jobs, groups = [], []
        for length in sorted(buckets, reverse=True):
            entries = buckets[length]
            collator = Collator(
                [request for _, request in entries],
                sort_fn=lambda r: (-len(r[1] + r[2]), tuple(r[1] + r[2])),
                group_by="contexts" if self.logits_cache else None,
                group_fn=lambda r: r[-2] + r[-1][:-1],
            )
            answers = []
            groups.append((entries, collator, answers))
            for chunk in collator.get_batched(n=self.batch_size):
                if any(not r[1] or not r[2] or len(r[2]) > self.max_length for r in chunk):
                    raise ValueError("Invalid context or continuation length")
                ids = torch.tensor([(r[1] + r[2])[-(self.max_length + 1):][:-1] for r in chunk], dtype=torch.long)
                jobs.append((ids, chunk, collator, answers))

        outputs = self.pipeline.batches((job[0] for job in jobs), self.pipeline_mode)
        completed = 0
        for (ids, chunk, collator, answers), raw in zip(jobs, outputs, strict=True):
            shape = "x".join(map(str, ids.shape))
            self.batch_report["forward_batches"] += 1
            self.batch_report["input_tokens"] += ids.numel()
            self.batch_report["shapes"][shape] = self.batch_report["shapes"].get(shape, 0) + 1
            multi_logits = F.log_softmax(raw, dim=-1, dtype=self.softmax_dtype)
            for (request_str, context, continuation), logits in zip(chunk, multi_logits, strict=True):
                logits = self._select_cont_toks(logits, contlen=len(continuation), inplen=ids.shape[1]).unsqueeze(0)
                greedy = logits.argmax(dim=-1)
                for key, cont, values in collator.get_cache(req_str=request_str, cxt_toks=context,
                                                           cont_toks=continuation, logits=logits):
                    targets = torch.tensor(cont, dtype=torch.long, device=values.device).unsqueeze(0)
                    exact = (greedy[:, -targets.shape[1]:] == targets).all()
                    selected = torch.gather(values, 2, targets.unsqueeze(-1)).squeeze(-1)
                    answer = (float(selected.sum()), bool(exact))
                    answers.append(answer)
                    if key is not None:
                        self.cache_hook.add_partial("loglikelihood", key, answer)
                    completed += 1
            if not disable_tqdm:
                print(f"SCORED {completed}/{len(requests)} pipeline={self.pipeline_mode} shape={shape}", flush=True)
        results = [None] * len(requests)
        for entries, collator, answers in groups:
            for (index, _), answer in zip(entries, collator.get_original(answers), strict=True):
                results[index] = answer
        return results
