"""Exercise the public CLI, replacing only paid agent processes with local executables."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK = "kernel/rmsnorm_residual_fused"


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.targets = self.root / "targets.toml"
        self.targets.write_text('[targets.a]\nplatform="cpu_mock"\n[targets.b]\nplatform="cpu_mock"\n')
        self.job = self.root / "job.toml"
        self.job.write_text(f"""
[job]
targets_config = "targets.toml"
benchmarks_dir = "{ROOT}/benchmarks"
targets = ["a", "b"]
tasks = ["{TASK}"]
[models.ds]
opencode = "deepseek/test-model"
[models.qwen]
opencode = "alibaba/qwen-test"
[models.claude]
claude-code = "claude-test"
[models.gpt]
codex = "gpt-test"
[[agents]]
name = "oc"
type = "opencode"
models = ["ds", "qwen"]
[[agents]]
name = "cc"
type = "claude-code"
models = ["claude"]
[[agents]]
name = "cx"
type = "codex"
models = ["gpt"]
""")

    def cli(self, *args, code=0):
        env = dict(os.environ, PATH=f"{self.root}:{os.environ['PATH']}", PYTHONPATH=str(ROOT / "src"))
        res = subprocess.run(
            [sys.executable, "-m", "ibench", *args],
            text=True,
            capture_output=True,
            cwd=self.root,
            env=env,
            timeout=90,
        )
        self.assertEqual(res.returncode, code, res.stderr + res.stdout)
        return res.stdout

    def test_plan_with_filters(self):
        def plan(*args):
            return json.loads(self.cli("run", "-f", self.job, "--plan", *args))

        self.assertEqual(plan()["total_trials"], 8)
        subset = plan("--target", "a", "--agent", "oc", "--model", "ds", "--task", TASK)
        self.assertEqual(subset["total_trials"], 1)
        self.assertEqual(subset["agents"][0]["model"], "deepseek/test-model")
        self.assertFalse((self.root / "runs").exists())
        self.cli("run", "-f", self.job, "--plan", "--agent", "cx", "--model", "ds", code=2)

    def test_disallow_missing_or_duplicate_routes(self):
        original = self.job.read_text()
        for replacement in ('["claude"]', '["ds", "ds"]', "[]", '["unknown"]'):
            self.job.write_text(original.replace('["ds", "qwen"]', replacement))
            self.cli("run", "-f", self.job, "--plan", code=2)

    def test_agent_commands_and_grouping(self):
        for binary in ["opencode", "claude", "codex"]:
            script = self.root / binary
            script.write_text("""#!/usr/bin/env python3
import sys, json
from pathlib import Path
tool = Path(sys.argv[0]).name
model = sys.argv[sys.argv.index('--model')+1]
assert sys.argv.count('--model') == 1
assert Path('INSTRUCTION.md').is_file()
assert not Path('verify.py').exists()
if tool == 'opencode':
    assert sys.argv[1] == 'run' and sys.argv[sys.argv.index('--format')+1] == 'json'
    print(json.dumps(dict(type='text', part=dict(text=model))))
    print(json.dumps(dict(type='step_finish', part=dict(reason='stop', tokens=dict(input=5,output=3),cost=0.03))))
elif tool == 'claude':
    assert '-p' in sys.argv
    print(json.dumps(dict(type='result', result=model)))
else:
    assert sys.argv[1] == 'exec'
    print(json.dumps(dict(type='item.completed',item=dict(type='agent_message',text=model))))
    print(json.dumps(dict(type='turn.completed')))
""")
            script.chmod(0o755)
        self.cli("run", "-f", self.job, "--target", "a", "--runs-dir", self.root, "--job-id", "test")
        path = self.root / "test"
        report = json.loads((path / "result.json").read_text())
        groups = report["by_task_target_agent_model"]
        self.assertEqual(
            {(x["agent_name"], x["model"]) for x in groups},
            {
                ("oc", "deepseek/test-model"),
                ("oc", "alibaba/qwen-test"),
                ("cc", "claude-test"),
                ("cx", "gpt-test"),
            },
        )
        self.assertEqual(len(groups), 4)
        for row in report["trials"]:
            self.assertEqual(row["status"], "success")
            trace = json.loads((Path(row["trial_dir"]) / "agent/trajectory.json").read_text())
            self.assertIn(row["model"], [step["message"] for step in trace["steps"]])
            if row["agent_name"] == "oc":
                self.assertEqual(row["usage"]["total_prompt_tokens"], 5)
            self.assertIn(row["model"], (path / "report.md").read_text())
        self.assertTrue(all(g["median_latency_ms"] > 0 for g in groups))

    def test_verify_same_submission_twice_without_agent(self):
        args = [
            "verify",
            "--config",
            self.targets,
            "--targets",
            "a,b",
            "--task",
            TASK,
            "--submission",
            ROOT / "benchmarks" / TASK / "workspace",
            "--runs-dir",
            self.root,
        ]
        self.cli(*args, "--job-id", "check")
        report = json.loads((self.root / "check/result.json").read_text())
        rows = report["trials"]
        self.assertEqual([r["target_id"] for r in rows], ["a", "b"])
        self.assertEqual(len({r["submission_hash"] for r in rows}), 1)
        self.assertTrue(all(r["status"] == "success" and r["dev_eval_count"] == 0 for r in rows))
        broken = self.root / "broken"
        broken.mkdir()
        (broken / "interface.py").write_text("changed = True")
        args[args.index("--submission") + 1] = broken
        self.cli(*args, "--job-id", "bad", code=1)
        bad = json.loads((self.root / "bad/result.json").read_text())
        self.assertEqual(bad["trials"][0]["status"], "invalid_submission")

    def test_standalone_agent_selects_model(self):
        tool = self.root / "opencode"
        tool.write_text("""#!/bin/sh
test "$IBENCH_MODEL" = "deepseek/test-model" || exit 1
echo '{"type":"step_finish","part":{"reason":"stop"}}'
""")
        tool.chmod(0o755)
        self.cli(
            "run",
            "--agent",
            "opencode",
            "--model",
            "deepseek/test-model",
            "--task",
            TASK,
            "--target",
            "a",
            "--config",
            self.targets,
            "--runs-dir",
            self.root,
            "--job-id",
            "direct",
        )
        job = json.loads((self.root / "direct/config.json").read_text())
        self.assertEqual(job["agents"][0]["model"], "deepseek/test-model")

    def test_accelerators_cannot_be_scored_as_cpu(self):
        from ibench.agents import NoOpBaselineAgent
        from ibench.core.models import TargetConfig
        from ibench.core.orchestrator import run_single_trial
        from ibench.core.task_loader import load_task_manifest
        from ibench.runtime.factory import create_target_runtime

        for platform in ("ascend", "metax"):
            target = create_target_runtime(TargetConfig(target_id=platform, platform=platform))
            task = load_task_manifest(ROOT / "benchmarks" / TASK)
            result = run_single_trial(
                task,
                target,
                NoOpBaselineAgent(),
                self.root,
                cached_hw_info={"ok": True, "hardware": {"accelerator_available": False}},
            )
            self.assertEqual(result.status, "environment_error")
            self.assertEqual(result.dev_eval_count, 0)

    def test_failed_opencode_stream_not_graded(self):
        tool = self.root / "opencode"
        tool.write_text("""#!/bin/sh
echo '{"type":"step_finish","part":{"reason":"tool-calls"}}'
echo '{"type":"error","error":{"message":"provider unavailable"}}'
""")
        tool.chmod(0o755)
        self.cli(
            "run",
            "-f",
            self.job,
            "--target",
            "a",
            "--model",
            "ds",
            "--runs-dir",
            self.root,
            "--job-id",
            "fail",
            code=1,
        )
        cell = json.loads((self.root / "fail/result.json").read_text())["by_task_target_agent_model"][0]
        self.assertEqual(cell["scored_trials"], 0)
        self.assertIsNone(cell["pass_rate_scored"])

    def test_prevent_ambiguous_trial_directory(self):
        self.job.write_text(self.job.read_text() + '\n[[agents]]\nname="oc__ds"\ntype="noop"\n')
        self.cli("run", "-f", self.job, "--plan", code=2)

    def test_task_does_not_fall_back_to_cpu_on_missing_accelerator(self):
        from unittest.mock import patch

        from ibench.kits import detect_active_backend, load_python_module

        ref = load_python_module("ref", ROOT / "benchmarks" / TASK / "baseline/reference.py")
        for platform in ("ascend", "metax"):
            with patch.dict(os.environ, IBENCH_PLATFORM=platform), patch.dict(sys.modules, torch=None):
                with self.assertRaises((RuntimeError, ImportError)):
                    ref.generate_workload(2, 4, 1)
                with self.assertRaises((RuntimeError, ImportError)):
                    detect_active_backend()
