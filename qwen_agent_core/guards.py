"""
guards.py — Loop termination guards
Mirrors Claude Code's maxTurns, maxBudgetUsd, and taskBudget in QueryEngine.ts.

Three independent loop-breakers — any one can fire:
  1. MaxTurnsGuard     — hard ceiling on turns (prevents infinite loops)
  2. BudgetGuard       — token budget ceiling
  3. RepetitionGuard   — detects model calling the same tool repeatedly
"""
from dataclasses import dataclass, field
from typing import Optional
from collections import Counter


class GuardTripped(Exception):
    """Raised when a guard fires. Carries a human-readable reason."""
    def __init__(self, guard_name: str, reason: str):
        self.guard_name = guard_name
        self.reason = reason
        super().__init__(f"[{guard_name}] {reason}")


@dataclass
class MaxTurnsGuard:
    """
    Hard ceiling on how many turns (model calls) the loop may make.
    Default: 20 — generous for Qwen3:8b tasks, prevents runaway loops.
    Set lower (5-8) for simple Q&A agents, higher (50+) for deep coding tasks.
    """
    max_turns: int = 20
    _turns: int = field(default=0, init=False)

    def tick(self):
        """Call once per model response. Raises GuardTripped if limit hit."""
        self._turns += 1
        if self._turns >= self.max_turns:
            raise GuardTripped(
                "MaxTurns",
                f"Reached {self._turns}/{self.max_turns} turns. Stopping to prevent infinite loop."
            )

    @property
    def turns_used(self) -> int:
        return self._turns

    @property
    def turns_remaining(self) -> int:
        return max(0, self.max_turns - self._turns)


@dataclass
class BudgetGuard:
    """
    Token budget ceiling across the entire session.
    Mirrors Claude Code's maxBudgetUsd + taskBudget logic.
    Tracks cumulative tokens from Ollama's usage field.
    """
    max_tokens: int = 32_000   # conservative for 8b model
    _used_prompt: int = field(default=0, init=False)
    _used_completion: int = field(default=0, init=False)

    def update(self, usage: dict):
        """
        Feed the usage dict from Ollama's response:
        {"prompt_tokens": N, "completion_tokens": N, "total_tokens": N}
        """
        self._used_prompt     += usage.get("prompt_tokens", 0)
        self._used_completion += usage.get("completion_tokens", 0)
        total = self._used_prompt + self._used_completion
        if total >= self.max_tokens:
            raise GuardTripped(
                "Budget",
                f"Token budget exhausted: {total}/{self.max_tokens} tokens used."
            )

    @property
    def total_used(self) -> int:
        return self._used_prompt + self._used_completion

    @property
    def remaining(self) -> int:
        return max(0, self.max_tokens - self.total_used)


@dataclass
class RepetitionGuard:
    """
    Detects when the model is stuck calling the same tool with the same
    arguments repeatedly — a common failure mode for smaller models.

    Mirrors the spirit of Claude Code's loop detection in the query loop.
    Fires if the same (tool_name, arguments) pair appears >= threshold times
    within the last window_size tool calls.
    """
    threshold: int = 3       # same call this many times = stuck
    window_size: int = 10    # look back this many tool calls
    _history: list = field(default_factory=list, init=False)

    def record(self, tool_name: str, arguments: str):
        """Record a tool call. Raises GuardTripped if repetition detected."""
        key = f"{tool_name}::{arguments}"
        self._history.append(key)
        window = self._history[-self.window_size:]
        counts = Counter(window)
        most_common, count = counts.most_common(1)[0]
        if count >= self.threshold:
            tool, args = most_common.split("::", 1)
            raise GuardTripped(
                "Repetition",
                f"Tool '{tool}' called {count} times with same args in last "
                f"{len(window)} calls. Model appears stuck."
            )

    @property
    def call_count(self) -> int:
        return len(self._history)


@dataclass
class LoopGuards:
    """
    Composite guard — holds all three guards and exposes a single interface.
    Instantiate one per AgentSession.
    """
    max_turns: int = 20
    max_tokens: int = 32_000
    repetition_threshold: int = 3

    def __post_init__(self):
        self.turns   = MaxTurnsGuard(max_turns=self.max_turns)
        self.budget  = BudgetGuard(max_tokens=self.max_tokens)
        self.repeats = RepetitionGuard(threshold=self.repetition_threshold)

    def on_model_response(self, response: dict):
        """
        Call after every model response.
        Ticks turn counter and updates token budget.
        """
        self.turns.tick()
        usage = response.get("usage") or {}
        if usage:
            self.budget.update(usage)

    def on_tool_call(self, tool_name: str, arguments: str):
        """Call before executing each tool call."""
        self.repeats.record(tool_name, arguments)

    def summary(self) -> dict:
        return {
            "turns_used": self.turns.turns_used,
            "turns_remaining": self.turns.turns_remaining,
            "tokens_used": self.budget.total_used,
            "tokens_remaining": self.budget.remaining,
            "tool_calls_total": self.repeats.call_count,
        }
