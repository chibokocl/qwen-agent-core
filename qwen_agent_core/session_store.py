"""
session_store.py — Session state and history persistence
Mirrors Claude Code's QueryEngine.mutableMessages pattern:
hold full history in memory per session, persist async to disk/Redis.

Core insight from Claude Code: NEVER reconstruct history from DB per turn.
Hold it in an object keyed by session_id. This enables multi-turn
coherent conversations without re-fetching.
"""
import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .tool_result import repair_message_history


@dataclass
class Session:
    """
    One session = one conversation thread.
    Mirrors QueryEngine's instance variables.

    mutable_messages holds the FULL raw history including tool calls/results.
    build_api_messages() strips reasoning artifacts before sending to model.
    """
    id: str                         = field(default_factory=lambda: uuid.uuid4().hex)
    system_prompt: str              = ""
    mutable_messages: list          = field(default_factory=list)
    created_at: float               = field(default_factory=time.time)
    updated_at: float               = field(default_factory=time.time)
    metadata: dict                  = field(default_factory=dict)

    def add_user_message(self, content: str):
        """Append a user turn."""
        self.mutable_messages.append({"role": "user", "content": content})
        self.updated_at = time.time()

    def add_assistant_message(self, msg: dict):
        """
        Append a (pre-stripped) assistant message.
        The caller (loop.py) should have already stripped `reasoning`.
        """
        self.mutable_messages.append(msg)
        self.updated_at = time.time()

    def add_tool_result(self, tool_result_msg: dict):
        """Append a tool result (role=tool)."""
        self.mutable_messages.append(tool_result_msg)
        self.updated_at = time.time()

    def build_api_messages(self) -> list[dict]:
        """
        Build the messages list to send to the API.
        Prepends system prompt if set.
        Repairs any orphaned tool calls (from interrupted sessions).
        Mirrors normalizeMessagesForAPI() in Claude Code.
        """
        repaired = repair_message_history(self.mutable_messages)
        if self.system_prompt:
            return [{"role": "system", "content": self.system_prompt}] + repaired
        return repaired

    def last_assistant_content(self) -> str:
        """Return the last assistant text response, if any."""
        for msg in reversed(self.mutable_messages):
            if msg.get("role") == "assistant":
                return msg.get("content") or ""
        return ""

    def turn_count(self) -> int:
        """Number of assistant turns in this session."""
        return sum(1 for m in self.mutable_messages if m.get("role") == "assistant")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "system_prompt": self.system_prompt,
            "messages": self.mutable_messages,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Session":
        s = cls(
            id=data["id"],
            system_prompt=data.get("system_prompt", ""),
            mutable_messages=data.get("messages", []),
            created_at=data.get("created_at", time.time()),
            updated_at=data.get("updated_at", time.time()),
            metadata=data.get("metadata", {}),
        )
        return s


class InMemorySessionStore:
    """
    In-memory session store. Fast, zero-dependency.
    Use this for development and single-process Flask deployments.
    Replace with DiskSessionStore or RedisSessionStore for production.
    """

    def __init__(self):
        self._sessions: dict[str, Session] = {}

    def create(self, system_prompt: str = "", metadata: dict = None) -> Session:
        s = Session(system_prompt=system_prompt, metadata=metadata or {})
        self._sessions[s.id] = s
        return s

    def get(self, session_id: str) -> Optional[Session]:
        return self._sessions.get(session_id)

    def get_or_create(self, session_id: Optional[str], system_prompt: str = "") -> Session:
        if session_id and session_id in self._sessions:
            return self._sessions[session_id]
        return self.create(system_prompt=system_prompt)

    def delete(self, session_id: str):
        self._sessions.pop(session_id, None)

    def list_ids(self) -> list[str]:
        return list(self._sessions.keys())

    def __len__(self) -> int:
        return len(self._sessions)


class DiskSessionStore:
    """
    File-based session store. Persists sessions as JSON files.
    Good for single-server Flask deployments that need restart-survival.
    For multi-worker production, implement RedisSessionStore instead.
    """

    def __init__(self, storage_dir: str = "/tmp/qwen_agent_sessions"):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, Session] = {}  # in-memory cache layer

    def _path(self, session_id: str) -> Path:
        return self.storage_dir / f"{session_id}.json"

    def create(self, system_prompt: str = "", metadata: dict = None) -> Session:
        s = Session(system_prompt=system_prompt, metadata=metadata or {})
        self._cache[s.id] = s
        self._flush(s)
        return s

    def get(self, session_id: str) -> Optional[Session]:
        if session_id in self._cache:
            return self._cache[session_id]
        path = self._path(session_id)
        if path.exists():
            data = json.loads(path.read_text())
            s = Session.from_dict(data)
            self._cache[session_id] = s
            return s
        return None

    def get_or_create(self, session_id: Optional[str], system_prompt: str = "") -> Session:
        if session_id:
            existing = self.get(session_id)
            if existing:
                return existing
        return self.create(system_prompt=system_prompt)

    def save(self, session: Session):
        self._cache[session.id] = session
        self._flush(session)

    def _flush(self, session: Session):
        self._path(session.id).write_text(
            json.dumps(session.to_dict(), ensure_ascii=False, indent=2)
        )

    def delete(self, session_id: str):
        self._cache.pop(session_id, None)
        path = self._path(session_id)
        if path.exists():
            path.unlink()
