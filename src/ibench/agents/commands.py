"""Non-interactive CLI adapters. Provider credentials stay in the CLI's own configuration."""

import shlex

_PROMPT = (
    "Read INSTRUCTION.md and HARDWARE_CONTEXT.json. Optimize the editable files. "
    "Use ibench-dev-eval --mode bench for measurements "
    "(fallback path ./.ibench_requests/ibench-dev-eval). Briefly summarize the result."
)

# The shell expands the quoted variable as one argument, even for provider-specific model IDs.
CLI_COMMANDS = {
    "opencode": ("opencode", 'opencode run --model "$IBENCH_MODEL" --format json'),
    "codex": (
        "codex",
        'codex exec --model "$IBENCH_MODEL" --json --ephemeral '
        "--skip-git-repo-check --sandbox workspace-write",
    ),
    "claude-code": (
        "claude",
        'claude --model "$IBENCH_MODEL" --no-session-persistence '
        "--output-format stream-json --verbose --permission-mode acceptEdits "
        """--allowedTools 'Read' 'Edit' 'Write' 'Bash(ibench-dev-eval:*)' -p""",
    ),
}


def cli_command(kind: str, model: str) -> tuple[str, str]:
    if not isinstance(model, str) or not model.strip() or model.startswith("-"):
        raise ValueError(f"{kind} requires an explicit model ID")
    if kind == "opencode" and ("/" not in model or not all(model.split("/", 1))):
        raise ValueError("OpenCode expects provider/model")
    fmt, command = CLI_COMMANDS[kind]
    return fmt, f"{command} {shlex.quote(_PROMPT)}"
