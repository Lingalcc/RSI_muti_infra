"""Portable correctness checks. Actual performance is measured only on accelerators."""

import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

from ibench.core.job import plan_job
from ibench.core.task_loader import discover_tasks
from ibench.kits import load_python_module

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "configs/jobs/infra10.toml"
KERNELS = ["masked_softmax", "swiglu", "row_int8", "partial_rope", "skinny_linear_gelu", "paged_kv_gather"]
SYSTEMS = ["ragged_prefill", "moe_top2", "multi_step_decode", "chunked_lm_head"]
IDS = ["kernel/" + k for k in KERNELS] + ["system/" + s for s in SYSTEMS]


class TaskContracts(unittest.TestCase):
    def test_mixed_vendor_plan(self):
        path = SUITE.with_name("infra10-check.toml")
        self.assertTrue(path.exists())
        plan = plan_job(path)
        self.assertEqual({rt.config.platform for rt in plan["runtimes"]}, {"nvidia", "metax", "ascend"})
        self.assertEqual({t.task_id for t in plan["tasks"]}, set(IDS))
        self.assertEqual(plan["job_config"]["total_trials"], 30)
        self.assertEqual(plan["job_config"]["agents"][0]["type"], "oracle")

    def test_plan_covers_all_ten_on_three_devices(self):
        found = discover_tasks(ROOT / "benchmarks", IDS)
        self.assertEqual({t.task_id for t in found}, set(IDS))
        for t in found:
            self.assertTrue({"nvidia", "metax", "ascend"} <= set(t.supported_platforms))
            self.assertTrue(t.requires_accelerator)
            self.assertTrue((t.solution_dir / "main.py").is_file())
        options = plan_job(SUITE)
        self.assertEqual({t.task_id for t in options["tasks"]}, set(IDS))
        self.assertEqual(options["job_config"]["total_trials"], 90)
        self.assertEqual(
            plan_job(SUITE, task=IDS[-1], target="a100", model="ds")["job_config"]["total_trials"], 1
        )


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch worker tests")
class TensorTrials(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        old = torch.get_num_threads()
        torch.set_num_threads(2)
        cls.addClassCleanup(torch.set_num_threads, old)

    def test_starter_and_solution_on_disjoint_cases(self):
        from ibench.kits.tensor_task import check_outputs
        import torch

        for task_id in IDS:
            with self.subTest(task=task_id):
                base = ROOT / "benchmarks" / task_id
                ref = load_python_module("ref", base / "baseline/reference.py")
                dev = load_python_module("dev", base / "eval/dev_eval.py")
                hidden = load_python_module("hidden", base / "eval/verify.py")
                self.assertFalse(set(dev.CASES) & set(hidden.CASES))
                self.assertGreaterEqual(len(hidden.CASES), 3)
                for name in ("workspace", "solution"):
                    candidate = load_python_module("entry", base / name / "main.py")
                    for shape in (dev.CASES[0], hidden.CASES[0]):
                        args = ref.inputs(shape, torch.Generator().manual_seed(32), "cpu")
                        check_outputs(candidate.run(*args), ref.run(*args))

    def test_rejects_incorrect_dtype_shape_nonfinite_or_incomplete_tuple(self):
        import torch
        from ibench.kits.tensor_task import check_outputs

        x = torch.ones(3, dtype=torch.float16)
        for bad in (x.float(), x[None], x * float("nan"), 2 * x, (x,), torch.zeros_like(x)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check_outputs(bad, x)
        with self.assertRaises(ValueError):
            check_outputs((x, x), (x, x, x))

    def test_mixed_workloads_use_geometric_speedup(self):
        from ibench.kits.tensor_task import aggregate

        rows = [
            {"baseline_latency_ms": 1, "candidate_latency_ms": 2},
            {"baseline_latency_ms": 80, "candidate_latency_ms": 10},
        ]
        result = aggregate(rows)
        self.assertAlmostEqual(result["speedup"], 2)
        self.assertAlmostEqual(result["candidate_latency_ms"], math.sqrt(20))

    def test_no_accelerator_no_grade(self):
        from ibench.kits.tensor_task import main
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "grade.json"
            with (
                patch.dict("os.environ", IBENCH_PLATFORM="cpu_mock"),
                patch("sys.argv", ["v", "--output", str(out), "--repeat", "1"]),
            ):
                self.assertEqual(main([(8, 8)], 2, verify=True), 1)
            grade = json.loads(out.read_text())
            self.assertFalse(grade["passed"])
            self.assertTrue(grade["environment_error"])

    def test_fresh_inputs_per_timed_call_and_mutation_guard(self):
        from types import SimpleNamespace
        import torch
        from ibench.kits.tensor_task import evaluate_case

        counter = []
        # Synchronous CPU tensors stand in for asynchronous device allocations.
        device = SimpleNamespace(
            synchronize=lambda: None,
            memory_allocated=lambda: 0,
            reset_peak_memory_stats=lambda: None,
            max_memory_allocated=lambda: 0,
        )
        ref = SimpleNamespace(
            inputs=lambda shape, g, d: (torch.rand(shape, generator=g),), run=lambda x: x * 2
        )

        def candidate(x):
            counter.append(x[0].item())
            return x * 2

        evaluate_case(ref, candidate, (10,), 117, "cpu", device, 1)
        self.assertGreaterEqual(len(counter), 4)
        self.assertEqual(len(set(counter)), len(counter))

        def mutate(x):
            output = x * 2
            x.zero_()
            return output

        with self.assertRaisesRegex(ValueError, "mutated"):
            evaluate_case(ref, mutate, (10,), 117, "cpu", device, 1)

    def test_memory_cap_fails_full_projection(self):
        import torch
        from ibench.kits.tensor_task import MemoryLimitExceeded, evaluate_case

        if not torch.cuda.is_available():
            self.skipTest("requires CUDA allocator")
        ref = load_python_module("lm", ROOT / "benchmarks/system/chunked_lm_head/baseline/reference.py")

        def unbounded(x, w, labels):
            return torch.nn.functional.cross_entropy((x @ w.T).float(), labels, reduction="none")

        with self.assertRaises(MemoryLimitExceeded):
            evaluate_case(ref, unbounded, (1024, 512, 32768), 234, "cuda", torch.cuda, 0)

    def test_padding_and_kv_are_exact(self):
        import torch

        for name in ("kernel/masked_softmax", "kernel/paged_kv_gather", "system/multi_step_decode"):
            base = ROOT / "benchmarks" / name
            ref = load_python_module("ref", base / "baseline/reference.py")
            shape = load_python_module("dev", base / "eval/dev_eval.py").CASES[0]
            args = ref.inputs(shape, torch.Generator().manual_seed(10), "cpu")
            result = ref.run(*args)
            ref.check_invariants(result, args)
            changed = result[1] if isinstance(result, tuple) else result
            changed[0].add_(0.001)
            with self.assertRaises(ValueError):
                ref.check_invariants(result, args)
