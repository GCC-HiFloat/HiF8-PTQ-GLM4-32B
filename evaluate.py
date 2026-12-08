"""Score the frozen nine tasks with BF16 or the parameters from quantize.py."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time

os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TASK_QUEUE_ENABLE", "1")

import lm_eval
from lm_eval.models.huggingface import HFLM
from lm_eval.models.utils import Collator
import torch

from hif8_lab.evaluation.pipeline import PipelineHFLM
from hif8_lab.quantization.formats import hif8_backend
from wakv.benchmark import benchmark, paired_family, paired_interval, verify_family
from wakv.fast_reference import fast_reference
from wakv.model import CONFIGS, KV_LAYERS, MODELS, prepare_model, read, sync, write
from wakv.parameters import apply_weights, digest, load_parameters


class ScoringLM(PipelineHFLM):
    generate_until = HFLM.generate_until

    def __init__(self, model, tokenizer, runtime, **kwargs):
        super().__init__(pretrained=model, tokenizer=tokenizer, batch_size=8, max_length=2048, max_gen_toks=256,
                         device=str(model.get_input_embeddings().weight.device), logits_cache=True, **kwargs)
        self.runtime = runtime
        self.generation_batches = []
        self.batch_identity = hashlib.sha256()

    def _loglikelihood_tokens(self, requests, **kwargs):
        buckets = defaultdict(list)
        for request in requests:
            length = min(len(request[1]) + len(request[2]) - 1, self.max_length)
            buckets[length].append(request)
        jobs = 0
        for length in sorted(buckets, reverse=True):
            collator = Collator(buckets[length], sort_fn=lambda r: (-len(r[1] + r[2]), tuple(r[1] + r[2])),
                                group_by="contexts", group_fn=lambda r: r[-2] + r[-1][:-1])
            for job in collator.get_batched(n=self.batch_size):
                self.batch_identity.update(json.dumps([[r[1], r[2]] for r in job], separators=(",", ":")).encode())
                jobs += 1
        before = self.batch_report["forward_batches"]
        result = super()._loglikelihood_tokens(requests, **kwargs)
        assert self.batch_report["forward_batches"] - before == jobs
        self.batch_report["batch_hash"] = self.batch_identity.hexdigest()
        return result

    def _model_generate(self, context, max_length, stop, **kwargs):
        assert 0 < max_length-context.shape[1] <= 256
        return self.runtime.generate(self, HFLM._model_generate, context, max_length, stop, **kwargs)


@contextmanager
def inference(family, model, coverage, parameters, directory):
    rules = {int(i): pair for i, pair in parameters["kc"].items()} if parameters else None
    with hif8_backend("reference"):
        from wakv.glm32.bounded_runtime import BoundedRuntime
        runtime = BoundedRuntime(model, rules)
        if rules:
            with fast_reference():
                apply_weights(model, family, coverage, directory, parameters["weights"])
        with runtime:
            yield runtime


def score(model, tokenizer, runtime, model_family, family, entries, output, question_hashes, smoke):
    lm = ScoringLM(model, tokenizer, runtime, pipeline_mode="threaded")
    generate = family == "gsm8k"
    if generate:
        lm.batch_size_per_gpu = 16
    smoke_count = lm.batch_size_per_gpu if generate else 8
    samples = {e["task"]: list(range(smoke_count if smoke else e["count"])) for e, _ in entries}
    sync()
    start = time.monotonic()
    with runtime.execution(True, generation=generate) as kv:
        result = lm_eval.simple_evaluate(model=lm, tasks=[cfg for _, cfg in entries], num_fewshot=5 if generate else 0,
                                         samples=samples, bootstrap_iters=0, log_samples=True, apply_chat_template=False,
                                         random_seed=42, numpy_random_seed=42, torch_random_seed=42, fewshot_random_seed=42)
        sync()
    seconds = time.monotonic()-start
    rows = result.pop("samples")
    report = verify_family(family, entries, samples, rows, result["results"], None if smoke else question_hashes)
    batches = lm.generation_batches
    if generate:
        assert sum(b["shape"][0] for b in batches) == report["documents"]
        assert all(0 < b["steps"] <= 256 for b in batches)
        graph = runtime.decode.report
        report["graph"] = graph
        assert not graph["calls"].get("unwarmed_fallback", 0)
        batch_hash = digest([b["shape"] for b in batches])
    else:
        batch_hash = lm.batch_report["batch_hash"]
    if kv is not None:
        assert not kv["q_quantized"] and not kv["p_quantized"] and not kv.get("KDA_state_quantized", False)
        layers = len(KV_LAYERS[model_family])
        if generate:
            forwards = sum(b["steps"] for b in batches) + graph["warmup_forwards"]
            assert kv["cached_calls"] == [forwards]*layers and not any(kv["proxy_calls"])
        else:
            assert kv["proxy_calls"] == [lm.batch_report["forward_batches"]]*layers and not any(kv["cached_calls"])
    report.update(seconds=seconds, batch_sha256=batch_hash, batch=lm.batch_report, generation_batches=batches, kv=kv)
    write(output/f"{family}.samples.json", rows)
    write(output/f"{family}.results.json", result)
    print("FAMILY_COMPLETED", family, report["documents"], report["score"], seconds, flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("glm32",), default="glm32")
    parser.add_argument("--recipe", choices=("bf16", "wl", "wy"), required=True)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument("--parameters", type=Path, help="Output directory from quantize.py; omit for BF16")
    parser.add_argument("--baseline", type=Path, help="Optional reproduced BF16 evaluation to compute paired intervals")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this evaluation")
    parser.add_argument("--smoke", action="store_true", help="One small HellaSwag job set and one GSM8K batch; no full-result claim")
    args = parser.parse_args()
    family, recipe, output = args.model, args.recipe, args.output
    if (recipe != "bf16") != bool(args.parameters):
        parser.error("Select a supported recipe and supply PTQ parameters exactly when it is quantized")
    baseline = read(args.baseline/"summary.json") if args.baseline else None
    if baseline and (args.smoke or recipe == "bf16" or
                     (baseline["model"], baseline["recipe"], baseline["status"]) != (family, "bf16", "reproduced")):
        parser.error("Pair a full quantized run with a reproduced BF16 run of the same model")
    model_path = args.model_path or Path("models") / MODELS[family]
    begin = time.monotonic()
    torch.manual_seed(42)
    torch.npu.manual_seed_all(42)
    protocol, tasks = benchmark(args.data_root)
    expected = read(CONFIGS/"reference.json")[family][recipe]
    parameters = load_parameters(args.parameters, family, recipe) if args.parameters else None
    calibration = {"weight_scales_match": digest(parameters["weights"]) == expected["weights_sha256"],
                   "kc_rules_match": parameters["kc"] == expected["kc"]} if parameters else None
    output.mkdir(parents=True)
    summary = {"status": "running", "model": family, "recipe": recipe, "smoke": args.smoke,
               "calibration_reference": calibration, "families": {}}
    write(output/"summary.json", summary)
    try:
        model, tokenizer, coverage = prepare_model(family, model_path)
        with inference(family, model, coverage, parameters, args.parameters) as runtime:
            write(output/"coverage.json", coverage)
            for task in (("hellaswag", "gsm8k") if args.smoke else tasks):
                from wakv.glm32.bounded_runtime import reclaim
                reclaim()
                report = score(model, tokenizer, runtime, family, task, tasks[task], output,
                               protocol["question_sha256"], args.smoke)
                if not args.smoke:
                    assert report["documents"] == protocol["counts"][task]
                    assert report["batch_sha256"] == expected["batch_sha256"][task], f"Historical batching differs: {task}"
                    report["score_matches"] = math.isclose(report["score"], expected["metrics"][task], rel_tol=0, abs_tol=1e-12)
                    report["different_decisions"] = [name for name, value in report["decision_sha256"].items()
                                                     if value != expected["decision_sha256"][name]]
                    if baseline:
                        assert report["batch_sha256"] == baseline["families"][task]["batch_sha256"]
                        report["paired"] = paired_family(task, read(output/f"{task}.samples.json"),
                                                         read(args.baseline/f"{task}.samples.json"),
                                                         baseline["families"][task]["decision_sha256"])
                summary["families"][task] = report
                write(output/"summary.json", summary)
        if args.smoke:
            summary["status"] = "smoke_completed"
        else:
            reports = summary["families"].values()
            summary["documents"] = sum(r["documents"] for r in reports)
            assert summary["documents"] == 46908 and len(reports) == 9
            summary["macro"] = statistics.mean(r["score"] for r in reports)
            summary["historical_macro"] = expected["macro"]
            if baseline:
                summary["paired"] = paired_interval(summary["macro"]-baseline["macro"],
                                                   sum(r["paired"]["variance"] for r in reports)/81)
            matches = (calibration is None or all(calibration.values())) and all(
                r["score_matches"] and not r["different_decisions"] for r in reports)
            summary["status"] = "reproduced" if matches else "reference_mismatch"
    except Exception as error:
        summary.update(status="failed", error=f"{type(error).__name__}: {error}")
        write(output/"summary.json", summary)
        raise
    summary["process_seconds"] = time.monotonic() - begin
    write(output/"summary.json", summary)
    print(summary["status"], output / "summary.json", flush=True)
    if summary["status"] == "reference_mismatch":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
