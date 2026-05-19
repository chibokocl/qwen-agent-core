"""
loop.py — The agentic query loop
The heart of the framework. Mirrors Claude Code's queryLoop() in query.ts.

Loop contract:
  1. Call model with current message history + tools
  2. On finish_reason='tool_calls': execute each tool, inject results, goto 1
  3. On finish_reason='stop': return final assistant message
  4. On any GuardTripped: surface clean error, mark session terminal
  5. On any exception: inject orphan results, re-raise with context
"""
import logging
from typing import Optional

from .guards import LoopGuards, GuardTripped
from .ollama_client import OllamaClient
from .session_store import Session
from .tool_registry import ToolRegistry
from .tool_result import execute_tool, inject_orphaned_tool_results

logger = logging.getLogger("local_agent.loop")


def run_loop(
    session: Session,
    user_message: str,
    registry: ToolRegistry,
    client: OllamaClient,
    guards: Optional[LoopGuards] = None,
    temperature: float = 0.0,
    max_tokens: int = 4096,
) -> str:
    """
    Run a single user turn through the full agentic loop.
    Mutates session.mutable_messages in-place (same pattern as QueryEngine).
    Returns the final assistant text response.

    Args:
        session:      The Session object holding conversation history.
        user_message: The new user input for this turn.
        registry:     All tools available to the model.
        client:       Ollama client instance.
        guards:       Loop guards (created with defaults if not provided).
        temperature:  0.0 = deterministic (recommended for tool calling).
        max_tokens:   Per-response token limit.

    Returns:
        Final assistant response string.

    Raises:
        GuardTripped: If any loop guard fires (surface this to the user).
        Exception:    On unrecoverable errors (history is repaired before raise).
    """
    if guards is None:
        guards = LoopGuards()

    # Step 1: Add user message to history
    session.add_user_message(user_message)

    tools_schema = registry.all_schemas() if len(registry) > 0 else None
    final_response = ""

    # --- THE LOOP ---
    while True:
        api_messages = session.build_api_messages()

        logger.debug(
            f"[loop] Turn {guards.turns.turns_used + 1} | "
            f"Messages: {len(api_messages)} | "
            f"Tools: {len(registry)}"
        )

        # Step 2: Call the model
        try:
            response = client.chat(
                messages=api_messages,
                tools=tools_schema,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as e:
            logger.error(f"[loop] Model call failed: {e}")
            _repair_last_assistant(session)
            raise

        # Step 3: Tick guards (turn counter + token budget)
        try:
            guards.on_model_response(response)
        except GuardTripped as g:
            logger.warning(f"[loop] Guard tripped: {g}")
            _repair_last_assistant(session)
            raise

        # Step 4: Extract clean assistant message (reasoning stripped)
        assistant_msg = client.extract_message(response)
        finish_reason = client.finish_reason(response)

        logger.debug(f"[loop] finish_reason={finish_reason}")

        # Always add assistant message to history BEFORE executing tools
        session.add_assistant_message(assistant_msg)

        # Step 5: Check finish reason
        if finish_reason == "stop":
            final_response = assistant_msg.get("content") or ""
            logger.debug(f"[loop] Done. Response length: {len(final_response)} chars")
            break

        if finish_reason == "tool_calls":
            tool_calls = assistant_msg.get("tool_calls") or []

            if not tool_calls:
                logger.warning("[loop] finish_reason=tool_calls but no tool_calls in message")
                final_response = assistant_msg.get("content") or ""
                break

            # Step 6: Execute each tool call
            for tc in tool_calls:
                fn_name = tc.get("function", {}).get("name", "unknown")
                fn_args = tc.get("function", {}).get("arguments", "{}")

                try:
                    guards.on_tool_call(fn_name, fn_args)
                except GuardTripped as g:
                    logger.warning(f"[loop] Repetition guard: {g}")
                    error_msgs = inject_orphaned_tool_results(
                        assistant_msg,
                        error_text=f"Loop terminated: {g.reason}",
                    )
                    for em in error_msgs:
                        session.add_tool_result(em)
                    raise

                tool_def = registry.find(fn_name)
                if tool_def is None:
                    logger.warning(f"[loop] Unknown tool: '{fn_name}'")
                    session.add_tool_result({
                        "role": "tool",
                        "tool_call_id": tc.get("id", "unknown"),
                        "content": f"Error: Tool '{fn_name}' is not registered.",
                    })
                    continue

                logger.debug(f"[loop] Executing tool: {fn_name}({fn_args})")
                result = execute_tool(tool_def, tc)
                session.add_tool_result(result.to_message_block())

                if result.is_error:
                    logger.warning(f"[loop] Tool '{fn_name}' returned error: {result.content}")

            continue

        # Unexpected finish_reason — treat as stop
        logger.warning(f"[loop] Unexpected finish_reason: {finish_reason}")
        final_response = assistant_msg.get("content") or ""
        break

    return final_response


def _repair_last_assistant(session: Session):
    """
    If the last message in history is an assistant message with tool_calls
    that have no matching results yet, inject synthetic error results.
    Called on exception/guard-trip to keep history consistent.
    """
    messages = session.mutable_messages
    if not messages:
        return
    last = messages[-1]
    if last.get("role") == "assistant" and last.get("tool_calls"):
        call_ids = {tc.get("id") for tc in last["tool_calls"]}
        for call_id in call_ids:
            session.add_tool_result({
                "role": "tool",
                "tool_call_id": call_id,
                "content": "Tool execution was interrupted.",
            })
