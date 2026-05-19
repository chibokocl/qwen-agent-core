"""
agent.py — AgentSession: the public-facing API
Mirrors Claude Code's QueryEngine class — one per conversation.

This is what your Flask routes instantiate and call.
"""
import logging
from typing import Optional

from .guards import LoopGuards, GuardTripped
from .loop import run_loop
from .ollama_client import OllamaClient, DEFAULT_MODEL, OLLAMA_BASE_URL
from .session_store import Session, InMemorySessionStore, DiskSessionStore
from .tool_registry import ToolRegistry, ToolDef

logger = logging.getLogger("local_agent.agent")


class AgentSession:
    """
    One AgentSession = one conversation with a Qwen3-8B agent.
    Owns: tool registry, loop guards, ollama client, session state.

    Designed for direct use in Flask:
        agent = AgentSession(system_prompt="You are a supply chain assistant.")
        response = agent.chat("What is the stock level for amoxicillin?")
        response2 = agent.chat("Compare that to last month.")  # history preserved
    """

    def __init__(
        self,
        system_prompt: str = "",
        model: str = DEFAULT_MODEL,
        base_url: str = OLLAMA_BASE_URL,
        max_turns: int = 20,
        max_tokens_budget: int = 32_000,
        max_tokens_per_response: int = 4096,
        temperature: float = 0.0,
        session_id: Optional[str] = None,
        store=None,
    ):
        self.client   = OllamaClient(base_url=base_url, model=model)
        self.registry = ToolRegistry()
        self.guards   = LoopGuards(
            max_turns=max_turns,
            max_tokens=max_tokens_budget,
        )
        self._max_tokens_per_response = max_tokens_per_response
        self._temperature = temperature

        # Session storage
        self._store = store or InMemorySessionStore()
        self.session: Session = self._store.get_or_create(
            session_id, system_prompt=system_prompt
        )

    # ------------------------------------------------------------------
    # Tool registration (fluent API)
    # ------------------------------------------------------------------

    def tool(
        self,
        name: str,
        description: str,
        parameters: dict,
        requires_confirmation: bool = False,
    ):
        """
        Decorator to register a tool on this agent.

        @agent.tool(
            name="get_stock_level",
            description="Fetch current stock level for a facility and item",
            parameters={
                "type": "object",
                "properties": {
                    "facility_code": {"type": "string"},
                    "item_code": {"type": "string"},
                },
                "required": ["facility_code", "item_code"]
            }
        )
        def get_stock_level(facility_code: str, item_code: str) -> str:
            return f"Stock level: 240 units"
        """
        return self.registry.register_fn(
            name=name,
            description=description,
            parameters=parameters,
            requires_confirmation=requires_confirmation,
        )

    def register_tool(self, tool_def: ToolDef) -> "AgentSession":
        """Register a pre-built ToolDef. Returns self for chaining."""
        self.registry.register(tool_def)
        return self

    # ------------------------------------------------------------------
    # Chat
    # ------------------------------------------------------------------

    def chat(self, user_message: str) -> str:
        """
        Send a message and get a response. History is preserved automatically.
        Raises GuardTripped if any loop guard fires — catch this in Flask and
        return a 200 with the guard reason rather than a 500.
        """
        logger.info(
            f"[agent:{self.session.id[:8]}] User: {user_message[:80]}..."
            if len(user_message) > 80 else
            f"[agent:{self.session.id[:8]}] User: {user_message}"
        )

        response = run_loop(
            session=self.session,
            user_message=user_message,
            registry=self.registry,
            client=self.client,
            guards=self.guards,
            temperature=self._temperature,
            max_tokens=self._max_tokens_per_response,
        )

        # Persist if using disk store
        if isinstance(self._store, DiskSessionStore):
            self._store.save(self.session)

        logger.info(f"[agent:{self.session.id[:8]}] Response: {response[:80]}...")
        return response

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def session_id(self) -> str:
        return self.session.id

    def guard_summary(self) -> dict:
        """Returns current loop guard state — useful for health checks."""
        return self.guards.summary()

    def history(self) -> list[dict]:
        """Returns the full raw message history."""
        return list(self.session.mutable_messages)

    def reset_guards(self):
        """Reset loop guards without clearing message history."""
        self.guards = LoopGuards(
            max_turns=self.guards.turns.max_turns,
            max_tokens=self.guards.budget.max_tokens,
        )

    def close(self):
        self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
