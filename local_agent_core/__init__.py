"""
local_agent_core — Standalone agentic framework for local LLMs via Ollama
Optimised for Qwen3-8B but compatible with any OpenAI-compatible endpoint.
Built from Claude Code's architectural patterns.

Quick start:
    from local_agent_core import AgentSession, GuardTripped

    agent = AgentSession(system_prompt="You are a helpful assistant.")

    @agent.tool(
        name="calculator",
        description="Evaluate a math expression",
        parameters={
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"]
        }
    )
    def calculator(expression: str) -> str:
        return str(eval(expression))

    response = agent.chat("What is 42 * 7?")
    print(response)  # "The result of 42 * 7 is 294."
"""
from .agent import AgentSession
from .guards import LoopGuards, GuardTripped
from .loop import run_loop
from .ollama_client import OllamaClient
from .session_store import Session, InMemorySessionStore, DiskSessionStore
from .task import TaskState, TaskStatus, is_terminal
from .tool_registry import ToolDef, ToolRegistry
from .tool_result import ToolResult, execute_tool, repair_message_history

__all__ = [
    "AgentSession",
    "LoopGuards",
    "GuardTripped",
    "run_loop",
    "OllamaClient",
    "Session",
    "InMemorySessionStore",
    "DiskSessionStore",
    "TaskState",
    "TaskStatus",
    "is_terminal",
    "ToolDef",
    "ToolRegistry",
    "ToolResult",
    "execute_tool",
    "repair_message_history",
]
