import json
import shlex
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from ibench.agents import ExternalCLIAgent, OpenAICompatRSIAgent
from ibench.core.job import plan_job
from ibench.core.orchestrator import run_job_matrix, run_single_trial
from ibench.kits.device_check import validate_device

ROOT = Path(__file__).resolve().parents[1]


class TestJobs(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.options = plan_job(ROOT / "configs/jobs/smoke.toml")
        self.task = self.options["tasks"][0]
        self.cpu = self.options["runtimes"][0]

    def test_plan_offline(self):
        plan = plan_job(ROOT / "configs/jobs/nvidia.toml")
        self.assertEqual(plan["job_config"]["total_trials"], 36)
        self.assertEqual([r.config.expected_gpu for r in plan["runtimes"]], ["RTX 4090", "A100", "A800"])

    def test_matrix(self):
        self.options.update(attempts=2)
        path, summary = run_job_matrix(**self.options, runs_root=self.root, job_id="smoke")
        self.assertEqual(json.loads((path / "config.json").read_text())["total_trials"], 4)
        self.assertEqual(len(summary["by_target_agent"]), 2)
        self.assertEqual(len(list(path.glob("trials/*/agent/trajectory.json"))), 4)
        self.assertEqual(len(list(path.glob("trials/*/candidates/0001/solution.py"))), 4)
        self.assertEqual(len({r["trial_id"] for r in summary["trials"]}), 4)
        with self.assertRaises(FileExistsError):
            run_job_matrix(**self.options, runs_root=self.root, job_id="smoke")

    def test_device_validation(self):
        info = {"accelerator_available": True, "device_name": "NVIDIA A100-SXM4-80GB"}
        validate_device(info, "A100")
        for gpu in ("A800", "RTX 4090"):
            with self.assertRaises(RuntimeError):
                validate_device(info, gpu)
        with self.assertRaises(RuntimeError):
            validate_device(dict(info, accelerator_available=False))
        with self.assertRaises(RuntimeError):
            validate_device(dict(info, device_name="NVIDIA GeForce RTX 4090 Laptop GPU"), "RTX 4090")
        agent = ExternalCLIAgent("exit 0")
        rt = plan_job(ROOT / "configs/jobs/nvidia.toml")["runtimes"][0]
        with patch.object(agent, "run") as run:
            result = run_single_trial(
                self.task, rt, agent, self.root, cached_hw_info={"ok": True, "hardware": {}}
            )
            run.assert_not_called()
        self.assertEqual(result.status, "environment_error")

    def test_failed_dev_environment_not_scored(self):
        agent = ExternalCLIAgent("exit 0")
        history = [{"status": "ERROR", "diagnostics": ["CUDA unavailable"]}]
        with patch("ibench.core.trajectory.TrajectoryRecorder.load_dev_eval_history", return_value=history):
            result = run_single_trial(self.task, self.cpu, agent, self.root)
        self.assertEqual(result.status, "environment_error")
        self.assertFalse(result.reward_packet.passed)
        raw = json.loads((Path(result.trial_dir) / "verifier/reward.json").read_text())
        self.assertTrue(raw["passed"])

    def test_agent_failure(self):
        for i, (cmd, status) in enumerate([("exit 7", "agent_error"), ("sleep 5", "agent_timeout")]):
            res = run_single_trial(
                replace(self.task, agent_timeout_sec=0.4), self.cpu, ExternalCLIAgent(cmd), self.root, i
            )
            self.assertFalse(res.reward_packet.passed)
            self.assertEqual(res.status, status)
            self.assertFalse((Path(res.trial_dir) / "_session_state.json").exists())

    def test_builtin_summary_and_usage(self):
        agent = OpenAICompatRSIAgent("mock", max_turns=1)
        data = {
            "choices": [
                {
                    "message": {
                        "content": "Measurement\n```file:solution.py\n"
                        + (self.task.workspace_dir / "solution.py").read_text()
                        + "```",
                        "reasoning_summary": "Short summary",
                    }
                }
            ],
            "usage": {"prompt_tokens": 19, "completion_tokens": 7},
        }
        with patch.object(agent, "_call_chat_api", return_value=data):
            res = run_single_trial(self.task, self.cpu, agent, self.root)
        self.assertEqual(res.status, "success")
        self.assertEqual(res.usage["total_completion_tokens"], 7)
        traj = json.loads((Path(res.trial_dir) / "agent/trajectory.json").read_text())
        self.assertEqual(traj["steps"][2]["reasoning_content"], "Short summary")
        self.assertEqual(traj["steps"][3]["tool_calls"][0]["function_name"], "dev_eval")

    def test_streams(self):
        codex = [
            {"type": "item.completed", "item": {"type": "reasoning", "text": "Summary"}},
            {
                "type": "item.completed",
                "item": {
                    "type": "command_execution",
                    "command": "ls",
                    "id": "command1",
                    "aggregated_output": "solution.py",
                },
            },
            {"type": "turn.completed", "usage": {"input_tokens": 8, "output_tokens": 2}},
        ]
        claude = [
            {
                "type": "assistant",
                "message": {
                    "content": [
                        {"type": "tool_use", "id": "abc", "name": "Read", "input": {"path": "solution.py"}}
                    ]
                },
            },
            {
                "type": "user",
                "message": {
                    "content": [{"type": "tool_result", "tool_use_id": "abc", "content": "solution.py"}]
                },
            },
            {"type": "result", "usage": {"input_tokens": 8, "output_tokens": 2}, "total_cost_usd": 0.01},
        ]
        for fmt, events in [("codex", codex), ("claude", claude)]:
            lines = "\n".join(map(json.dumps, events))
            agent = ExternalCLIAgent("echo " + shlex.quote(lines), fmt, fmt)
            res = run_single_trial(self.task, self.cpu, agent, self.root)
            self.assertEqual(res.status, "success")
            trace = json.loads((Path(res.trial_dir) / "agent/trajectory.json").read_text())
            self.assertEqual(trace["final_metrics"]["total_prompt_tokens"], 8)
            self.assertEqual(trace["extra"]["reasoning_summary_available"], fmt == "codex")
            step = next(s for s in trace["steps"] if "tool_calls" in s)
            self.assertEqual(step["observation"]["results"][0]["content"], "solution.py")
            self.assertEqual(
                step["observation"]["results"][0]["source_call_id"], step["tool_calls"][0]["tool_call_id"]
            )
