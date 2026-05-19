# Changelog

All notable changes to this project will be documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).
This project uses [Semantic Versioning](https://semver.org/).

---

## [0.1.0] — 2026-05-19

### Added
- `AgentSession` — high-level API for single-agent conversations
- `LoopGuards` — composite guard with `MaxTurnsGuard`, `BudgetGuard`, `RepetitionGuard`
- `GuardTripped` exception with `guard_name` and `reason` attributes
- `OllamaClient` — OpenAI-compatible Ollama wrapper with Qwen3 reasoning field stripping
- `Session`, `InMemorySessionStore`, `DiskSessionStore` — conversation history persistence
- `ToolDef`, `ToolRegistry` — tool definition and registration with decorator support
- `ToolResult`, `execute_tool()` — safe tool execution, never raises
- `repair_message_history()`, `inject_orphaned_tool_results()` — orphan injection for crash recovery
- `TaskState`, `TaskStatus`, `is_terminal()` — task lifecycle state machine
- End-to-end test suite covering basic chat, multi-turn persistence, tool calling, and guard firing

### Architecture
- Loop contract mirrors Claude Code's `queryLoop()` in `query.ts`
- Session pattern mirrors `QueryEngine.mutableMessages`
- Tool execution mirrors `yieldMissingToolResultBlocks()`
- Tested against Qwen3:8b (5.2 GB) via Ollama `localhost:11434`
