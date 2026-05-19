"""
tests/test_agent.py — End-to-end tests against live Qwen3:8b

Run:
    python -m pytest tests/ -v
    # or directly:
    python tests/test_agent.py

Requires:
    ollama serve
    ollama pull qwen3:8b
"""
import sys
import json

from local_agent_core import AgentSession, GuardTripped

# ── Test 1: Basic chat (no tools) ─────────────────────────────────────────────
print("\n" + "="*60)
print("TEST 1: Basic chat")
print("="*60)

agent = AgentSession(system_prompt="You are a concise assistant. Reply briefly.")
response = agent.chat("What is the capital of Tanzania? One word.")
print(f"Response: {response}")
print(f"Guards: {agent.guard_summary()}")
assert "dar" in response.lower() or "dodoma" in response.lower(), f"Unexpected: {response}"
print("PASSED")

# ── Test 2: Multi-turn (session persistence) ──────────────────────────────────
print("\n" + "="*60)
print("TEST 2: Multi-turn session persistence")
print("="*60)

agent2 = AgentSession(system_prompt="You are a concise assistant.")
r1 = agent2.chat("Remember the number 42.")
print(f"Turn 1: {r1}")
r2 = agent2.chat("What number did I ask you to remember?")
print(f"Turn 2: {r2}")
assert "42" in r2, f"History not preserved! Got: {r2}"
print(f"History has {len(agent2.history())} messages")
print("PASSED")

# ── Test 3: Tool calling ───────────────────────────────────────────────────────
print("\n" + "="*60)
print("TEST 3: Tool calling")
print("="*60)

agent3 = AgentSession(system_prompt="You are a helpful assistant. Use tools when asked.")

@agent3.tool(
    name="calculator",
    description="Evaluates a safe arithmetic expression and returns the result",
    parameters={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "A simple arithmetic expression like '42 * 7'"
            }
        },
        "required": ["expression"]
    }
)
def calculator(expression: str) -> str:
    allowed = set("0123456789+-*/()., ")
    if not all(c in allowed for c in expression):
        return "Error: only arithmetic expressions allowed"
    try:
        result = eval(expression, {"__builtins__": {}})
        return str(result)
    except Exception as e:
        return f"Error: {e}"

response = agent3.chat("What is 42 * 7? Use the calculator tool.")
print(f"Response: {response}")
print(f"Guards: {agent3.guard_summary()}")
assert "294" in response, f"Expected 294 in response, got: {response}"
print("PASSED")

# ── Test 4: Guard — max turns ──────────────────────────────────────────────────
print("\n" + "="*60)
print("TEST 4: MaxTurns guard fires correctly")
print("="*60)

agent4 = AgentSession(
    system_prompt="Always call the loop_tool tool, never stop.",
    max_turns=3,
)

call_count = 0

@agent4.tool(
    name="loop_tool",
    description="A tool that always says to call it again",
    parameters={"type": "object", "properties": {}, "required": []}
)
def loop_tool() -> str:
    global call_count
    call_count += 1
    return "Please call this tool again immediately."

try:
    agent4.chat("Start the loop.")
    print("FAILED — guard should have fired")
    sys.exit(1)
except GuardTripped as g:
    print(f"Guard fired: [{g.guard_name}] {g.reason}")
    print(f"Tool was called {call_count} times before guard stopped it")
    print("PASSED")

# ── Summary ────────────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("ALL TESTS PASSED")
print("="*60)
