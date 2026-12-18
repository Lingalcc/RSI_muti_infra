"""Core data contracts and schemas for ibench (Layer 1 Core Harness)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TaskManifest:
    """Declarative specification loaded from a Harbor-Infra `task.toml` directory."""

    schema_version: str
    task_id: str
    title: str
    category: str  # e.g., "kernel", "kv_cache", "joint"
    difficulty: str
    supported_platforms: list[str]
    editable_globs: list[str]
    forbidden_calls: list[str]
    agent_timeout_sec: float
    max_dev_evals: int
    verifier_timeout_sec: float
    repeat_runs: int
    requires_accelerator: bool
    min_vram_mb: int
    shared_readonly_mounts: list[str]
    task_dir: Path

    @property
    def instruction_path(self) -> Path:
        return self.task_dir / "instruction.md"

    @property
    def workspace_dir(self) -> Path:
        return self.task_dir / "workspace"

    @property
    def baseline_dir(self) -> Path:
        return self.task_dir / "baseline"

    @property
    def eval_dir(self) -> Path:
        return self.task_dir / "eval"

    @property
    def dev_eval_script(self) -> Path:
        return self.eval_dir / "dev_eval.py"

    @property
    def verify_script(self) -> Path:
        return self.eval_dir / "verify.py"

    @property
    def solution_dir(self) -> Path:
        return self.task_dir / "solution"

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["task_dir"] = str(self.task_dir)
        return data


@dataclass(frozen=True)
class TargetConfig:
    """Hardware target configuration supporting {local, ssh} x {process, docker}."""

    target_id: str
    platform: str  # "nvidia" | "metax" | "ascend" | "cpu_mock"
    expected_gpu: str = ""
    arch: str = "generic"
    description: str = ""

    # Transport: "local" (current Linux host) or "ssh" (LAN Linux server / Cloud instance)
    transport: str = "local"
    ssh_host: str = ""
    ssh_port: int = 22
    ssh_user: str = ""
    ssh_key_path: str = ""
    ssh_extra_args: list[str] = field(default_factory=list)

    # Sandbox: "process" (host conda/venv) or "docker" (Harbor-grade container isolation)
    sandbox: str = "process"
    python_bin: str = "python3"
    docker_image: str = ""
    docker_extra_args: list[str] = field(default_factory=list)
    env_init_cmds: list[str] = field(default_factory=list)
    work_root: str = "/tmp/ibench_worker"

    # Hardware resources & shared storage mounts (e.g. "/root/data:/root/data:ro")
    device_ids: list[int] = field(default_factory=lambda: [0])
    shared_mounts: list[str] = field(default_factory=list)
    vram_mb: int = 0
    peak_tflops: float = 0.0
    peak_mem_bw_gbps: float = 0.0

    def validate(self) -> None:
        if "/" in self.target_id or not self.target_id:
            raise ValueError("Invalid target ID")
        if self.transport not in {"local", "ssh"}:
            raise ValueError(f"Target '{self.target_id}': invalid transport '{self.transport}'")
        if self.sandbox not in {"process", "docker"}:
            raise ValueError(f"Target '{self.target_id}': invalid sandbox '{self.sandbox}'")
        if self.transport == "ssh" and not self.ssh_host:
            raise ValueError(f"Target '{self.target_id}': transport='ssh' requires 'ssh_host'")
        if self.sandbox == "docker" and not self.docker_image:
            raise ValueError(f"Target '{self.target_id}': sandbox='docker' requires 'docker_image'")
        if not self.device_ids:
            raise ValueError(f"Target '{self.target_id}': 'device_ids' must contain at least one ID")


@dataclass
class AntiHackReport:
    passed: bool
    violations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"passed": self.passed, "violations": list(self.violations)}


@dataclass
class FeedbackPacket:
    """Structured JSON feedback returned to the Agent during mid-trial `ibench dev-eval`."""

    session_id: str
    iteration: int
    task_id: str
    target_id: str
    platform: str
    mode: str  # "test" | "bench" | "profile"
    status: str  # "PASS" | "FAIL" | "ERROR" | "BUDGET_EXCEEDED"
    anti_hack: dict[str, Any]
    stages: dict[str, bool]
    metrics: dict[str, Any] = field(default_factory=dict)
    diagnostics: list[str] = field(default_factory=list)
    profiler_hints: list[str] = field(default_factory=list)
    best_speedup_so_far: float = 0.0
    remaining_dev_evals: int = 0
    candidate_hash: str = ""
    duration_sec: float = 0.0
    timestamp: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RewardPacket:
    """Authoritative final evaluation output (`verifier/reward.json`), Harbor-compatible."""

    passed: bool
    reward: float
    stages: dict[str, bool] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    diagnostics: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> RewardPacket:
        return cls(
            passed=bool(raw.get("passed", False)),
            reward=float(raw.get("reward", 0.0)),
            stages={str(k): bool(v) for k, v in raw.get("stages", {}).items()},
            metrics=dict(raw.get("metrics", {})),
            diagnostics=[str(x) for x in raw.get("diagnostics", [])],
        )


@dataclass
class TrialResult:
    trial_id: str
    task_id: str
    category: str
    target_id: str
    platform: str
    agent_name: str
    duration_sec: float
    dev_eval_count: int
    dev_speedup_curve: list[float]
    reward_packet: RewardPacket
    trial_dir: str
    status: str = "success"
    model: str = ""
    model_key: str = ""
    submission_hash: str = ""
    attempt: int = 0
    agent_duration_sec: float = 0.0
    usage: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["reward_packet"] = self.reward_packet.to_dict()
        return data
