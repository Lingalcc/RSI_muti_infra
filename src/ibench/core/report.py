"""Aggregate matched comparisons without pooling models or tasks."""

import math
import statistics

from ibench.core.artifacts import write_json


def _metrics(results):
    n = len(results)
    passed = [r.reward_packet for r in results if r.reward_packet.passed]
    speeds = [p.metrics["speedup"] for p in passed if p.metrics.get("speedup", 0) > 0]
    latencies = [p.metrics["candidate_latency_ms"] for p in passed if "candidate_latency_ms" in p.metrics]
    valid = [
        r
        for r in results
        if r.status not in {"agent_error", "agent_timeout", "environment_error", "verifier_error"}
    ]
    return {
        "trials": n,
        "scored_trials": len(valid),
        "pass_rate_scored": len(passed) / len(valid) if valid else None,
        "median_latency_ms": statistics.median(latencies) if latencies else None,
        "environment_errors": sum(r.status == "environment_error" for r in results),
        "agent_errors": sum(r.status in {"agent_error", "agent_timeout"} for r in results),
        "compile_rate": sum(r.reward_packet.stages.get("compile_passed", False) for r in results) / n,
        "pass_rate": len(passed) / n,
        **{f"fast_{x}_rate": sum(sp >= x for sp in speeds) / n for x in [1.0, 1.2, 1.5]},
        "geomean_speedup_on_passed": math.exp(sum(map(math.log, speeds)) / len(speeds)) if speeds else None,
        "dev_evals": sum(r.dev_eval_count for r in results),
        "usage": {
            k: sum(r.usage[k] for r in results) if all(k in r.usage for r in results) else None
            for k in ("total_prompt_tokens", "total_completion_tokens", "total_cost_usd")
        },
        "agent_seconds": round(sum(r.agent_duration_sec for r in results), 3),
    }


def summarize_job(job_id, job_dir, results):
    groups = {}
    for r in results:
        groups.setdefault((r.target_id, r.agent_name), []).append(r)
    grouped = [
        dict(target_id=target, agent_name=agent, **_metrics(rows)) for (target, agent), rows in groups.items()
    ]
    cells = {}
    for r in results:
        cells.setdefault((r.task_id, r.target_id, r.agent_name, r.model_key, r.model), []).append(r)
    comparisons = [
        dict(
            task_id=task,
            target_id=target,
            platform=rows[0].platform,
            agent_name=agent,
            model_key=key,
            model=model,
            **_metrics(rows),
        )
        for (task, target, agent, key, model), rows in sorted(cells.items())
    ]
    summary = dict(
        by_task_target_agent_model=comparisons,
        job_id=job_id,
        total_trials=len(results),
        metrics=_metrics(results),
        by_target_agent=grouped,
        trials=[r.to_dict() for r in results],
    )
    for filename in ("job_summary.json", "result.json"):
        write_json(job_dir / filename, summary)
    lines = [
        f"# {job_id}",
        "",
        "## Task × Agent × Model × Target",
        "",
        "| Task | Agent | Model | Target | Scored / Total | Pass (scored) | Speedup (passed) | Median ms (passed) |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for g in comparisons:
        speed = g["geomean_speedup_on_passed"]
        label = f"{speed:.3f}×" if speed else "—"
        latency = g["median_latency_ms"]
        ms = f"{latency:.5f}" if latency is not None else "—"
        rate = g["pass_rate_scored"]
        success = f"{rate:.1%}" if rate is not None else "—"
        lines.append(
            f"| {g['task_id']} | {g['agent_name']} | {g['model'] or '—'} | {g['target_id']} | "
            f"{g['scored_trials']} / {g['trials']} | {success} | {label} | {ms} |"
        )
    lines += [
        "",
        "## Trials",
        "",
        "| Trial | Status | Speedup | Evals | Agent seconds | Trajectory |",
        "|---|---|---:|---:|---:|---|",
    ]
    for r in results:
        speed = r.reward_packet.metrics.get("speedup") if r.reward_packet.passed else None
        speed = f"{speed:.3f}×" if speed else None
        lines.append(
            f"| [{r.trial_id}](trials/{r.trial_id}/result.json) | {r.status} | {speed or '—'} | "
            f"{r.dev_eval_count} | {r.agent_duration_sec} | [ATIF](trials/{r.trial_id}/agent/trajectory.json) |"
        )
    (job_dir / "report.md").write_text("\n".join(lines) + "\n")
    return summary
