"""Frozen full-split task configuration and official per-question verification."""
from collections import defaultdict
import json
import math
import statistics
from types import SimpleNamespace

from lm_eval.api.task import ConfigurableTask
from lm_eval.evaluator import handle_non_serializable, hash_string
from lm_eval.tasks import TaskManager
from lm_eval.tasks._yaml_loader import load_yaml

from .model import CONFIGS, read
from .parameters import digest


def benchmark(data_root):
    protocol = read(CONFIGS / "benchmark.json")
    families = defaultdict(list)
    manager = TaskManager()
    for entry in protocol["entries"]:
        cfg = load_yaml(manager.task_index[entry["task"]].yaml_path)
        dataset = data_root / entry["dataset"]
        if not dataset.is_dir():
            raise FileNotFoundError(dataset)
        cfg["dataset_path"] = str(dataset.resolve())
        if "dataset_name" in entry:
            cfg["dataset_name"] = entry["dataset_name"]
        cfg["num_fewshot"] = 5 if entry["benchmark"] == "gsm8k" else 0
        families[entry["benchmark"]].append((entry, cfg))
    assert {family: sum(e["count"] for e, _ in entries) for family, entries in families.items()} == protocol["counts"]
    assert sum(protocol["counts"].values()) == protocol["documents"] == 46908
    return protocol, families


def source_task(entry, cfg):
    task = ConfigurableTask(config=cfg)
    split = task.config.test_split if task.has_test_docs() else task.config.validation_split
    assert split == entry["split"] and len(task.eval_docs) == entry["count"], entry["task"]
    return task


def metric_for(family):
    if family == "gsm8k":
        return "exact_match", "strict-match"
    return ("acc" if family in ("mmlu", "winogrande", "boolq") else "acc_norm"), "none"


def verify_family(family, entries, samples, rows, stored, question_sha256=None):
    primary, selected_filter = metric_for(family)
    correct, total, decisions = 0, 0, {}
    assert set(rows) == set(samples)
    for entry, cfg in entries:
        name, ids = entry["task"], samples[entry["task"]]
        task = source_task(entry, cfg)
        by_filter = defaultdict(list)
        for row in rows[name]:
            by_filter[row["filter"]].append(row)
        assert set(by_filter) == {f.name for f in task._filters}, name
        for tag, group in by_filter.items():
            assert [r["doc_id"] for r in group] == ids, (name, tag)
            values = defaultdict(list)
            for row in group:
                doc = task.eval_docs[row["doc_id"]]
                assert row["doc"] == doc
                assert row["doc_hash"] == hash_string(json.dumps(doc, indent=2, default=handle_non_serializable, ensure_ascii=False))
                assert row["target_hash"] == hash_string(str(task.doc_to_target(doc)))
                assert row["prompt_hash"] == hash_string(row["arguments"][0][0])
                if family != "gsm8k":
                    assert all(math.isfinite(float(v[0])) for v in row["filtered_resps"])
                for key, value in task.process_results(doc, row["filtered_resps"]).items():
                    assert row[key] == value, (name, row["doc_id"], key)
                    values[key].append(float(value))
            for key, value in values.items():
                assert math.isclose(statistics.mean(value), stored[name][f"{key},{tag}"], rel_tol=0, abs_tol=1e-12)
        selected = by_filter[selected_filter]
        if family == "gsm8k":
            instances = [SimpleNamespace(resps=r["resps"][0], doc=task.eval_docs[r["doc_id"]], filtered_resps={}) for r in selected]
            for filt in task._filters:
                filt.apply(instances)
            for tag, group in by_filter.items():
                assert all(r["filtered_resps"] == [inst.filtered_resps[tag]] for r, inst in zip(group, instances, strict=True))
        if question_sha256 is not None:
            identity = [[r[k] for k in ("doc_id", "doc_hash", "prompt_hash", "target_hash")] for r in selected]
            assert digest(identity) == question_sha256[name], f"Question or prompt mismatch: {name}"
        vals = [int(r[primary]) for r in selected]
        assert all(v in (0, 1) for v in vals)
        correct += sum(vals)
        total += len(vals)
        decisions[name] = digest(vals)
    return {"score": correct / total, "correct": correct, "documents": total, "decision_sha256": decisions}


def paired_family(family, rows, baseline, baseline_decisions):
    primary, tag = metric_for(family)
    total = sum(r["filter"] == tag for group in rows.values() for r in group)
    assert set(rows) == set(baseline) == set(baseline_decisions)
    delta = variance = 0.0
    for name, group in rows.items():
        items = [r for r in group if r["filter"] == tag]
        base = [r for r in baseline[name] if r["filter"] == tag]
        assert digest([int(r[primary]) for r in base]) == baseline_decisions[name]
        differences = []
        keys = ("doc_id", "doc_hash", "prompt_hash", "target_hash", "arguments")
        for row, other in zip(items, base, strict=True):
            assert all(row[k] == other[k] for k in keys), (name, row["doc_id"])
            differences.append(row[primary] - other[primary])
        n = len(differences)
        weight = n / total
        delta += weight * statistics.mean(differences)
        variance += weight**2 * statistics.variance(differences) / n
    return paired_interval(delta, variance) | {"variance": variance}


def paired_interval(delta, variance):
    half = 1.96 * math.sqrt(variance)
    return {"delta_pp": 100 * delta, "ci95_pp": [100 * (delta-half), 100 * (delta+half)]}
