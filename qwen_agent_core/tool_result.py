"""
tool_result.py — Tool result handling and orphan injection
Mirrors Claude Code's yieldMissingToolResultBlocks() in query.ts.

The core rule (borrowed directly from Claude Code):
  Every tool_use block in assistant history MUST have a matching
  tool_result in user history — even on failure, timeout, or crash.
  Violating this corrupts the message history and causes Qwen3 to loop.
"""
from dataclasses import dataclass
from typing import Any, Optional
import json
import traceback


@dataclass
class ToolResult:
    """
    Structured result from a tool execution.
    is_error=True tells the model the tool failed and it should handle it.
    """
    tool_use_id: str
    content: str
    is_error: bool = False

    def to_message_block(self) -> dict:
        """Serialize as an OpenAI tool message."""
        return {
            "role": "tool",
            "tool_call_id": self.tool_use_id,
            "content": self.content,
        }


def execute_tool(tool_def, tool_call: dict) -> ToolResult:
    """
    Safely execute a tool and always return a ToolResult — never raises.
    Mirrors Claude Code's pattern of wrapping every tool execution in
    error capture so the loop always has a result to inject.

    tool_call format (from Qwen3 via Ollama):
    {
        "id": "call_kigvn9kg",
        "type": "function",
        "function": {
            "name": "calculator",
            "arguments": "{\"expression\": \"42 * 7\"}"
        }
    }
    """
    call_id = tool_call.get("id", "unknown")
    fn_block = tool_call.get("function", {})
    raw_args = fn_block.get("arguments", "{}")

    # Parse arguments — Qwen3 always sends them as a JSON string
    try:
        if isinstance(raw_args, str):
            kwargs = json.loads(raw_args)
        else:
            kwargs = raw_args  # already dict (some models do this)
    except json.JSONDecodeError as e:
        return ToolResult(
            tool_use_id=call_id,
            content=f"Failed to parse tool arguments: {e}\nRaw: {raw_args}",
            is_error=True,
        )

    # Execute the handler
    try:
        result = tool_def.handler(**kwargs)
        # Coerce result to string — models expect text content
        if not isinstance(result, str):
            result = json.dumps(result, ensure_ascii=False, default=str)
        return ToolResult(tool_use_id=call_id, content=result, is_error=False)
    except Exception as e:
        return ToolResult(
            tool_use_id=call_id,
            content=f"Tool '{tool_def.name}' raised an error: {type(e).__name__}: {e}",
            is_error=True,
        )


def inject_orphaned_tool_results(
    assistant_message: dict,
    error_text: str = "Tool execution was interrupted. Please continue without this result.",
) -> list[dict]:
    """
    For every tool_use in an assistant message that never got a result,
    synthesize an error tool_result message.

    Mirrors yieldMissingToolResultBlocks() in Claude Code's query.ts.
    Called when: loop is killed mid-turn, tool crashes before injecting result,
    or we're restoring a broken session from storage.
    """
    tool_calls = assistant_message.get("tool_calls") or []
    injected = []
    for tc in tool_calls:
        call_id = tc.get("id", "unknown")
        injected.append({
            "role": "tool",
            "tool_call_id": call_id,
            "content": error_text,
        })
    return injected


def has_unmatched_tool_calls(messages: list[dict]) -> bool:
    """
    Scan message history and return True if any assistant tool_call
    is missing its corresponding tool result.
    Used by session_store to detect corrupted history on load.
    """
    pending_ids: set[str] = set()
    for msg in messages:
        role = msg.get("role")
        if role == "assistant":
            for tc in (msg.get("tool_calls") or []):
                pending_ids.add(tc.get("id", ""))
        elif role == "tool":
            pending_ids.discard(msg.get("tool_call_id", ""))
    return len(pending_ids) > 0


def repair_message_history(messages: list[dict]) -> list[dict]:
    """
    Scan history and inject synthetic error results for any orphaned tool calls.
    Safe to call on startup — idempotent if history is already clean.
    """
    repaired = []
    for i, msg in enumerate(messages):
        repaired.append(msg)
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            call_ids = {tc.get("id") for tc in msg["tool_calls"]}
            covered = set()
            for future_msg in messages[i+1:]:
                if future_msg.get("role") == "tool":
                    covered.add(future_msg.get("tool_call_id"))
            missing = call_ids - covered
            for call_id in missing:
                repaired.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": "Result unavailable (session was interrupted).",
                })
    return repaired
