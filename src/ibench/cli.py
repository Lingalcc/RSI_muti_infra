"""Unified CLI entrypoint (`ibench` / `python3 -m ibench`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ibench.agents import OracleAgent
from ibench.core.evaluator import execute_dev_eval_from_session
from ibench.core.job import agent_info, build_agent, plan_job
from ibench.core.orchestrator import run_job_matrix
from ibench.core.submission import Submission
from ibench.core.task_loader import discover_tasks
from ibench.plugins.hardware import list_hardware_plugins
from ibench.runtime.factory import create_target_runtime, load_targets_config


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _cmd_targets(args: argparse.Namespace) -> int:
    configs = load_targets_config(Path(args.config))
    print(f"Registered Hardware Plugins: {', '.join(list_hardware_plugins())}\n")
    print(f"{'TARGET ID':<22} {'PLATFORM':<10} {'TRANSPORT':<10} {'SANDBOX':<10} {'DEVICES':<10} DESCRIPTION")
    print("-" * 90)
    for tid, cfg in configs.items():
        devs = ",".join(str(d) for d in cfg.device_ids)
        print(
            f"{tid:<22} {cfg.platform:<10} {cfg.transport:<10} {cfg.sandbox:<10} {devs:<10} {cfg.description}"
        )
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    configs = load_targets_config(Path(args.config))
    selected = [args.target] if args.target else list(configs.keys())
    all_ok = True
    for tid in selected:
        if tid not in configs:
            print(f"[ERROR] Unknown target '{tid}' in {args.config}", file=sys.stderr)
            return 1
        rt = create_target_runtime(configs[tid])
        info = rt.probe_hardware()
        status = "OK" if info.get("ok") else "FAIL"
        if not info.get("ok"):
            all_ok = False
        print(f"=== Target `{tid}` [{status}] ===")
        print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0 if all_ok else 1


def _cmd_tasks_list(args: argparse.Namespace) -> int:
    patterns = [args.filter] if args.filter else None
    tasks = discover_tasks(Path(args.benchmarks_dir), patterns)
    print(f"{'TASK ID':<36} {'CATEGORY':<12} {'DIFFICULTY':<10} {'BUDGET':<8} PLATFORMS")
    print("-" * 95)
    for t in tasks:
        plats = ",".join(t.supported_platforms)
        print(f"{t.task_id:<36} {t.category:<12} {t.difficulty:<10} {t.max_dev_evals:<8} {plats}")
    print(f"\nTotal tasks: {len(tasks)}")
    return 0


def _cmd_tasks_check(args: argparse.Namespace) -> int:
    """Harbor-style `tasks check`: runs Oracle solution on each task to verify task & harness integrity."""
    configs = load_targets_config(Path(args.config))
    if args.target not in configs:
        print(f"[ERROR] Target '{args.target}' not found in {args.config}", file=sys.stderr)
        return 1
    rt = create_target_runtime(configs[args.target])
    patterns = [args.filter] if args.filter else None
    tasks = discover_tasks(Path(args.benchmarks_dir), patterns)
    if not tasks:
        print("No matching tasks found.", file=sys.stderr)
        return 1

    job_dir, summary = run_job_matrix(
        tasks=tasks,
        runtimes=[rt],
        agent_factory=lambda task: OracleAgent(task.solution_dir),
        runs_root=Path(args.runs_dir),
        job_id=args.job_id,
    )
    print(f"Oracle check completed -> {job_dir / 'report.md'}\n")
    print((job_dir / "report.md").read_text(encoding="utf-8"))
    return 0 if summary["metrics"]["pass_rate"] == 1.0 else 1


def _cmd_run(args: argparse.Namespace) -> int:
    if args.job:
        if (
            any((args.agent_cmd, args.agent_name, args.api_base, args.benchmarks_dir))
            or args.max_turns is not None
        ):
            raise ValueError("Set agent options and benchmarks_dir in the job TOML when using --job")
        options = plan_job(
            Path(args.job),
            args.config,
            target=args.targets,
            task=args.tasks,
            agent=args.agent,
            model=args.model,
        )
        print(json.dumps(options["job_config"], indent=2))
        if args.plan:
            return 0
        job_dir, report = run_job_matrix(**options, runs_root=Path(args.runs_dir), job_id=args.job_id)
        print(job_dir / "report.md")
        return _job_exit(report)
    if args.plan:
        raise ValueError("--plan requires --job")
    args.targets = args.targets or "local_cpu"
    args.benchmarks_dir = args.benchmarks_dir or _default_repo_root() / "benchmarks"
    args.agent = args.agent or "oracle"
    spec = {"type": args.agent, "name": args.agent_name or args.agent}
    if args.model:
        if args.agent in {"oracle", "noop"}:
            raise ValueError("Select a model-backed agent when using --model")
        spec["model"] = args.model
    if args.agent == "external":
        spec.update(command=args.agent_cmd, name=args.agent_name or "external-cli")
    if args.agent == "llm-rsi":
        spec.setdefault("model", "gpt-4o")
        spec.update(api_base=args.api_base, max_turns=5 if args.max_turns is None else args.max_turns)
        spec["name"] = args.agent_name or f"llm-rsi:{spec['model']}"
    configs = load_targets_config(
        Path(args.config) if args.config else _default_repo_root() / "configs/targets.local.toml"
    )
    target_ids = [x.strip() for x in args.targets.split(",") if x.strip()]
    runtimes = []
    if not target_ids or len(set(target_ids)) != len(target_ids):
        raise ValueError("Select distinct targets")
    for tid in target_ids:
        if tid not in configs:
            print(f"[ERROR] Target '{tid}' not found in {args.config}", file=sys.stderr)
            return 1
        runtimes.append(create_target_runtime(configs[tid]))

    patterns = [x.strip() for x in args.tasks.split(",") if x.strip()] if args.tasks else None
    tasks = discover_tasks(Path(args.benchmarks_dir), patterns)
    if not tasks:
        print("[ERROR] No tasks matched filter.", file=sys.stderr)
        return 1

    build_agent(spec, tasks[0])
    job_dir, summary = run_job_matrix(
        tasks=tasks,
        runtimes=runtimes,
        agent_factory=lambda t: build_agent(spec, t),
        job_config={"agents": [agent_info(spec)]},
        runs_root=Path(args.runs_dir),
        job_id=args.job_id,
    )
    print(f"Job finished! Artifacts written to: {job_dir}")
    print(f"Summary JSON : {job_dir / 'job_summary.json'}")
    print(f"Markdown Rept: {job_dir / 'report.md'}\n")
    print((job_dir / "report.md").read_text(encoding="utf-8"))
    return _job_exit(summary)


def _cmd_verify(args):
    import shutil
    import tempfile

    tasks = [t for t in discover_tasks(Path(args.benchmarks_dir)) if t.task_id == args.task]
    if len(tasks) != 1:
        raise ValueError(f"Expected exactly one task named {args.task}")
    source = Path(args.submission).resolve()
    if not source.is_dir() or any(
        (source / f).is_symlink() or (source / f).exists()
        for f in ("INSTRUCTION.md", "HARDWARE_CONTEXT.json")
    ):
        raise ValueError("Supply a complete submission/ directory without harness metadata")
    targets = load_targets_config(Path(args.config))
    ids = [i.strip() for i in args.targets.split(",")]
    if len(ids) != len(set(ids)):
        raise ValueError("Select distinct targets")
    runtimes = [create_target_runtime(targets[i]) for i in ids]
    for rt in runtimes:
        if rt.config.platform not in tasks[0].supported_platforms:
            raise ValueError(f"{args.task} cannot run on {rt.config.target_id}")
    with tempfile.TemporaryDirectory() as temp:
        frozen = Path(temp) / "submission"
        shutil.copytree(source, frozen, symlinks=True)
        path, summary = run_job_matrix(
            tasks,
            runtimes,
            lambda _: Submission(frozen),
            Path(args.runs_dir),
            args.job_id,
            job_config=dict(mode="verify", tasks=[args.task], targets=ids),
        )
    print(path / "report.md")
    return int(any(t["status"] != "success" for t in summary["trials"]))


def _job_exit(summary):
    errors = {"environment_error", "agent_error", "agent_timeout", "verifier_error"}
    return int(any(t["status"] in errors for t in summary["trials"]))


def _cmd_dev_eval(args: argparse.Namespace) -> int:
    pkt = execute_dev_eval_from_session(Path(args.session_file), mode=args.mode)
    print(json.dumps(pkt.to_dict(), indent=2, ensure_ascii=False))
    return 0 if pkt.status == "PASS" else 1


def build_parser() -> argparse.ArgumentParser:
    root = _default_repo_root()
    default_cfg = root / "configs" / "targets.local.toml"
    default_bench = root / "benchmarks"
    default_runs = root / "runs"

    parser = argparse.ArgumentParser(
        prog="ibench",
        description="Harbor-inspired Multi-Hardware AI Infra Agent Benchmark & RSI Framework",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_targets = sub.add_parser("targets", help="List configured hardware targets and plugins")
    p_targets.add_argument("--config", default=str(default_cfg), help="Path to targets.toml")
    p_targets.set_defaults(func=_cmd_targets)

    p_doc = sub.add_parser("doctor", help="Probe connectivity, sandbox isolation, and hardware specs")
    p_doc.add_argument("--config", default=str(default_cfg), help="Path to targets.toml")
    p_doc.add_argument("--target", default="", help="Specific target ID (default: check all)")
    p_doc.set_defaults(func=_cmd_doctor)

    p_tasks = sub.add_parser("tasks", help="List or self-check Harbor-Infra benchmark tasks")
    tasks_sub = p_tasks.add_subparsers(dest="tasks_cmd", required=True)

    p_tlist = tasks_sub.add_parser("list", help="List discovered benchmark tasks")
    p_tlist.add_argument("--benchmarks-dir", default=str(default_bench))
    p_tlist.add_argument("--filter", default="", help="Glob filter on task ID or category (e.g. 'kernel/*')")
    p_tlist.set_defaults(func=_cmd_tasks_list)

    p_tchk = tasks_sub.add_parser("check", help="Run Oracle solutions to validate task & verifier integrity")
    p_tchk.add_argument("--config", default=str(default_cfg))
    p_tchk.add_argument("--target", default="local_cpu", help="Target ID to run Oracle check on")
    p_tchk.add_argument("--benchmarks-dir", default=str(default_bench))
    p_tchk.add_argument("--runs-dir", default=str(default_runs))
    p_tchk.add_argument("--filter", default="", help="Glob filter on task ID or category")
    p_tchk.add_argument("--job-id", default="", help="Optional custom job folder name")
    p_tchk.set_defaults(func=_cmd_tasks_check)

    p_run = sub.add_parser("run", help="Run an Agent evaluation matrix across tasks and hardware targets")
    p_run.add_argument("-f", "--job", help="Harbor-style matrix TOML")
    p_run.add_argument("--plan", action="store_true", help="Print job matrix without executing it")
    p_run.add_argument("--config", help="Override target TOML")
    p_run.add_argument("--benchmarks-dir")
    p_run.add_argument("--runs-dir", default=str(default_runs))
    p_run.add_argument("--tasks", "--task", help="Comma-separated task globs (e.g. 'kernel/*,kv_cache/*')")
    p_run.add_argument("--targets", "--target", help="Comma-separated target IDs")
    p_run.add_argument(
        "--agent",
        help="Named agent filter with -f, otherwise opencode, codex, claude-code, oracle, noop, external or llm-rsi",
    )
    p_run.add_argument("--agent-cmd", default="", help="Shell command for --agent external")
    p_run.add_argument("--agent-name", default="", help="Custom display label for external agent")
    p_run.add_argument("--model", help="Model alias filter with -f, otherwise a model ID")
    p_run.add_argument("--max-turns", type=int, help="Max RSI self-improvement turns")
    p_run.add_argument("--api-base", default="", help="Optional OpenAI-compatible base URL")
    p_run.add_argument("--job-id", default="", help="Optional custom job ID")
    p_run.set_defaults(func=_cmd_run)

    verify = sub.add_parser("verify", help="Re-score one complete submission on one or more targets")
    verify.add_argument("--task", required=True)
    verify.add_argument("--submission", required=True)
    verify.add_argument("--targets", "--target", required=True)
    verify.add_argument("--config", default=str(default_cfg))
    verify.add_argument("--benchmarks-dir", default=str(default_bench))
    verify.add_argument("--runs-dir", default=str(default_runs))
    verify.add_argument("--job-id", default="")
    verify.set_defaults(func=_cmd_verify)

    p_dev = sub.add_parser(
        "dev-eval", help="Internal mid-trial evaluation bridge used inside Agent workspace"
    )
    p_dev.add_argument("--session-file", required=True)
    p_dev.add_argument("--mode", choices=["test", "bench", "profile"], default="bench")
    p_dev.set_defaults(func=_cmd_dev_eval)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, FileNotFoundError, FileExistsError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
