"""
task.py — Task state machine
Mirrors Claude Code's Task.ts: explicit statuses with a terminal guard.
"""
from enum import Enum
from dataclasses import dataclass, field
from typing import Optional
import time
import uuid


class TaskStatus(str, Enum):
    PENDING   = "pending"
    RUNNING   = "running"
    COMPLETED = "completed"
    FAILED    = "failed"
    KILLED    = "killed"


def is_terminal(status: TaskStatus) -> bool:
    """
    True when a task will not transition further.
    Guards against injecting messages into dead loops.
    Mirrors: isTerminalTaskStatus() in Task.ts
    """
    return status in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.KILLED)


@dataclass
class TaskState:
    id: str                    = field(default_factory=lambda: f"t_{uuid.uuid4().hex[:8]}")
    status: TaskStatus         = TaskStatus.PENDING
    description: str           = ""
    start_time: float          = field(default_factory=time.time)
    end_time: Optional[float]  = None
    turn_count: int            = 0
    tool_call_count: int       = 0
    last_tool_names: list      = field(default_factory=list)

    def mark_running(self):
        self.status = TaskStatus.RUNNING

    def mark_completed(self):
        self.status = TaskStatus.COMPLETED
        self.end_time = time.time()

    def mark_failed(self, reason: str = ""):
        self.status = TaskStatus.FAILED
        self.end_time = time.time()
        if reason:
            self.description = f"{self.description} | FAILED: {reason}"

    def mark_killed(self):
        self.status = TaskStatus.KILLED
        self.end_time = time.time()

    @property
    def elapsed_seconds(self) -> float:
        end = self.end_time or time.time()
        return end - self.start_time

    def is_terminal(self) -> bool:
        return is_terminal(self.status)
