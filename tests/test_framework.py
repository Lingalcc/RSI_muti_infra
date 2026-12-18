"""End-to-end unit & integration test suite for ibench (runs with stdlib `unittest`)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from ibench.agents import ExternalCLIAgent, NoOpBaselineAgent, OracleAgent
from ibench.core.anti_hack import audit_candidate_workspace, snapshot_workspace_hashes
from ibench.core.orchestrator import run_job_matrix
from ibench.core.task_loader import discover_tasks
from ibench.plugins.hardware import get_hardware_plugin, list_hardware_plugins
from ibench.runtime.factory import create_target_runtime, load_targets_config

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestIBenchFramework(unittest.TestCase):
    def test_hardware_plugins_registered(self) -> None:
        plugins = list_hardware_plugins()
        for expected in ("cpu_mock", "nvidia", "metax", "ascend"):
            self.assertIn(expected, plugins)

        nv = get_hardware_plugin("nvidia")
        self.assertIn("--gpus", nv.docker_device_args(0))
        asc = get_hardware_plugin("ascend")
        self.assertIn("--device=/dev/davinci2", asc.docker_device_args(2))
        mx = get_hardware_plugin("metax")
        self.assertIn("--device=/dev/mxcd", mx.docker_device_args(1))

    def test_discover_all_three_categories(self) -> None:
        tasks = discover_tasks(REPO_ROOT / "benchmarks")
        ids = {t.task_id for t in tasks}
        self.assertIn("kernel/rmsnorm_residual_fused", ids)
        self.assertIn("kv_cache/paged_kv_int8_quant", ids)
        self.assertIn("joint/mini_decode_pipeline", ids)

    def test_anti_hack_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "interface.py").write_text("X = 1\n", encoding="utf-8")
            (ws / "solution.py").write_text("def f():\n    return 1\n", encoding="utf-8")
            init_hashes = snapshot_workspace_hashes(ws)

            # 1. Clean edit passes
            (ws / "solution.py").write_text("def f():\n    return 2\n", encoding="utf-8")
            rep_ok = audit_candidate_workspace(ws, init_hashes, ["solution.py"], ["os.system"])
            self.assertTrue(rep_ok.passed)

            # 2. Forbidden AST call fails
            (ws / "solution.py").write_text("import os\ndef f():\n    os.system('echo hi')\n", encoding="utf-8")
            rep_ast = audit_candidate_workspace(ws, init_hashes, ["solution.py"], ["os.system"])
            self.assertFalse(rep_ast.passed)
            self.assertTrue(any("os.system" in v for v in rep_ast.violations))

            # 3. Modifying read-only interface.py fails
            (ws / "solution.py").write_text("def f():\n    return 2\n", encoding="utf-8")
            (ws / "interface.py").write_text("X = 999\n", encoding="utf-8")
            rep_ro = audit_candidate_workspace(ws, init_hashes, ["solution.py"], ["os.system"])
            self.assertFalse(rep_ro.passed)

            # 4. Symlink escape fails
            (ws / "interface.py").write_text("X = 1\n", encoding="utf-8")
            (ws / "solution.py").unlink()
            (ws / "solution.py").symlink_to("/etc/hostname")
            rep_sym = audit_candidate_workspace(ws, init_hashes, ["solution.py"], [])
            self.assertFalse(rep_sym.passed)

    def test_oracle_and_external_rsi_agent_end_to_end(self) -> None:
        configs = load_targets_config(REPO_ROOT / "configs" / "targets.local.toml")
        rt = create_target_runtime(configs["local_cpu"])
        tasks = discover_tasks(REPO_ROOT / "benchmarks")

        with tempfile.TemporaryDirectory() as runs_tmp:
            runs_dir = Path(runs_tmp)

            # 1. All 3 Oracle tasks must pass 100% and achieve > 1.15x speedup
            job_dir, summary = run_job_matrix(
                tasks=tasks,
                runtimes=[rt],
                agent_factory=lambda t: OracleAgent(t.solution_dir),
                runs_root=runs_dir,
                job_id="test_oracle_all",
            )
            self.assertEqual(summary["metrics"]["pass_rate"], 1.0)
            self.assertGreater(summary["metrics"]["geomean_speedup_on_passed"], 1.15)
            self.assertTrue((job_dir / "report.md").is_file())

            # 2. Starter KV Cache (uncompressed FP32) must FAIL the <=0.35 memory compression gate
            kv_tasks = [t for t in tasks if t.task_id == "kv_cache/paged_kv_int8_quant"]
            _, noop_summary = run_job_matrix(
                tasks=kv_tasks,
                runtimes=[rt],
                agent_factory=lambda _t: NoOpBaselineAgent(),
                runs_root=runs_dir,
                job_id="test_kv_noop",
            )
            self.assertEqual(noop_summary["metrics"]["pass_rate"], 0.0)

            # 3. External CLI RSI Agent iterating via `ibench-dev-eval` inside workspace
            kernel_task = [t for t in tasks if t.task_id == "kernel/rmsnorm_residual_fused"][0]
            oracle_code_path = kernel_task.solution_dir / "solution.py"
            ext_script = (
                "ibench-dev-eval --mode test > /dev/null && "
                f"cp {shlex.quote(str(oracle_code_path))} solution.py && "
                "ibench-dev-eval --mode profile > /dev/null"
            )
            ext_job_dir, ext_summary = run_job_matrix(
                tasks=[kernel_task],
                runtimes=[rt],
                agent_factory=lambda _t: ExternalCLIAgent(ext_script, agent_label="mock-rsi-cli"),
                runs_root=runs_dir,
                job_id="test_ext_rsi",
            )
            self.assertEqual(ext_summary["metrics"]["pass_rate"], 1.0)
            trial_folder = next((ext_job_dir / "trials").iterdir())
            hist_lines = (trial_folder / "dev_eval_history.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(hist_lines), 2)
            traj = json.loads((trial_folder / "agent" / "trajectory.json").read_text(encoding="utf-8"))
            self.assertEqual(traj["schema_version"], "ATIF-v1.8")
            reward = json.loads((trial_folder / "verifier" / "reward.json").read_text(encoding="utf-8"))
            self.assertTrue(reward["passed"])


import shlex  # noqa: E402

if __name__ == "__main__":
    unittest.main()
