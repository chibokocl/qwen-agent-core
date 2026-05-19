"""
tool_registry.py — Tool definitions and registry
Mirrors Claude Code's Tool.ts: ToolDef contract + findToolByName().
"""
from dataclasses import dataclass, field
from typing import Any, Callable, Optional
import json


@dataclass
class ToolDef:
    """
    A registered tool. Mirrors Claude Code's buildTool() / ToolDef.

    - name:        Must match exactly what the model will emit in tool_calls
    - description: What the model sees when deciding whether to call this tool
    - parameters:  JSON Schema object (OpenAI function calling format)
    - handler:     Python callable that executes the tool; receives parsed kwargs
    - requires_confirmation: If True, loop will pause and ask before executing
                             (not yet wired — implement hook in loop.py if needed)
    """
    name: str
    description: str
    parameters: dict
    handler: Callable[..., Any]
    requires_confirmation: bool = False

    def to_openai_schema(self) -> dict:
        """Serialize to OpenAI tools[] format for the API call."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            }
        }


class ToolRegistry:
    """
    Central registry for all tools available to the agent.
    Thread-safe for read; register all tools before starting the loop.
    """

    def __init__(self):
        self._tools: dict[str, ToolDef] = {}

    def register(self, tool: ToolDef) -> "ToolRegistry":
        """Register a tool. Returns self for chaining."""
        self._tools[tool.name] = tool
        return self

    def register_fn(
        self,
        name: str,
        description: str,
        parameters: dict,
        requires_confirmation: bool = False,
    ):
        """Decorator to register a function as a tool."""
        def decorator(fn: Callable) -> Callable:
            self.register(ToolDef(
                name=name,
                description=description,
                parameters=parameters,
                handler=fn,
                requires_confirmation=requires_confirmation,
            ))
            return fn
        return decorator

    def find(self, name: str) -> Optional[ToolDef]:
        """Mirrors findToolByName() in Tool.ts."""
        return self._tools.get(name)

    def all_schemas(self) -> list[dict]:
        """Return all tools serialized for the API tools[] parameter."""
        return [t.to_openai_schema() for t in self._tools.values()]

    def __len__(self) -> int:
        return len(self._tools)

    def __repr__(self) -> str:
        return f"ToolRegistry({list(self._tools.keys())})"
