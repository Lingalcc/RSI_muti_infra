"""Agent adapters registry and factory."""

from ibench.agents.base import AgentTrialContext, BaseAgent
from ibench.agents.external_cli import ExternalCLIAgent
from ibench.agents.llm_rsi import OpenAICompatRSIAgent
from ibench.agents.oracle import NoOpBaselineAgent, OracleAgent

__all__ = [
    "AgentTrialContext",
    "BaseAgent",
    "ExternalCLIAgent",
    "NoOpBaselineAgent",
    "OpenAICompatRSIAgent",
    "OracleAgent",
]
