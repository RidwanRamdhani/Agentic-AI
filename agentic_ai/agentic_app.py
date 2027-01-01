"""Version C: Agentic AI (LangGraph) - Task Scheduling Assistant.

The LLM decides which tool to call inside an Observe -> Decide -> Act loop.
LangGraph only provides the loop, the routing, and the safety limits; the
constraints (unknown id, non-Pending task, task does not fit) are enforced
by the environment.

Run from the project root:

    python cli.py                    # interaktif: tanya sisa waktu lalu task
    python cli.py contoh_tasks.json  # input task dari file JSON
    python -m agentic_ai.agentic_app # jalankan skenario 9.1 dan 9.2

Environment variables (can also be placed in ``agentic_ai/.env`` or ``.env``):

    LLM_BASE_URL     default: https://openrouter.ai/api/v1
    LLM_MODEL        default: google/gemma-4-26b-a4b-it:free
    LLM_API_KEY      required for OpenRouter; for local Ollama any value
                     (e.g. "ollama") works.
    LLM_MAX_TOKENS   default: 800
    LLM_TEMPERATURE  default: 0.2
    LLM_TOP_P        default: 0.95
    LLM_TIMEOUT_S    default: 60
    LLM_SEED         optional; does not guarantee determinism
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, TypedDict

# Allow both "python -m agentic_ai.agentic_app" (from the project root) and
# "python agentic_ai/agentic_app.py" (from anywhere).
_ROOT_DIR = Path(__file__).resolve().parent.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - dotenv is optional

    def load_dotenv(*args: Any, **kwargs: Any) -> bool:
        return False


from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool, tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from openai import APIConnectionError, APIStatusError, APITimeoutError, RateLimitError

from environment import PENDING, Task, TaskEnvironment

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a task scheduling agent. Your goal is to process every "
    "pending task. You receive the current state. Task status is "
    "Pending, Scheduled, or Postponed; act only on Pending tasks. "
    "Choose exactly one action by calling one tool. Consider "
    "priority, deadline and remaining time. Do not split tasks. "
    "Postpone tasks that do not fit. Give a short reason for the "
    "action."
)

MAX_STEPS = 10
RECURSION_LIMIT = 40
TEMPERATURE = 0.2
DEFAULT_TOP_P = 0.95
DEFAULT_MAX_TOKENS = 800
DEFAULT_TIMEOUT_S = 60.0

DEFAULT_LLM_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_LLM_MODEL = "google/gemma-4-26b-a4b-it:free"

# "Retry maksimal 3 kali": one initial attempt plus up to 3 retries.
MAX_API_RETRIES = 3
RETRY_BACKOFF_BASE_SEC = 1.0  # waits 1s, 2s, 4s

PROJECT_ROOT = _ROOT_DIR

logger = logging.getLogger(__name__)


class LLMAPIError(RuntimeError):
    """Raised when the LLM API still fails after all retries."""


class ConfigError(RuntimeError):
    """Invalid or missing LLM configuration."""


class AgentState(TypedDict):
    snapshot: dict[str, Any]
    last_result: str
    tool_call: dict[str, Any] | None
    step: int
    history: list[dict[str, Any]]


# ---------------------------------------------------------------------------
# Configuration helpers
# ---------------------------------------------------------------------------
def _is_local_base_url(base_url: str) -> bool:
    lowered = base_url.lower()
    return any(host in lowered for host in ("localhost", "127.0.0.1", "0.0.0.0", "::1"))


def _load_env_files() -> None:
    """Load ``agentic_ai/.env`` and project-root ``.env`` (existing env wins)."""
    load_dotenv(Path(__file__).resolve().parent / ".env")
    load_dotenv(PROJECT_ROOT / ".env")


def _env_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc


def _env_float(env: Mapping[str, str], name: str, default: float) -> float:
    raw = (env.get(name) or "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc


@dataclass(frozen=True)
class Config:
    base_url: str = DEFAULT_LLM_BASE_URL
    model: str = DEFAULT_LLM_MODEL
    api_key: str = field(default="", repr=False)
    temperature: float = TEMPERATURE
    top_p: float = DEFAULT_TOP_P
    max_tokens: int = DEFAULT_MAX_TOKENS
    timeout_s: float = DEFAULT_TIMEOUT_S
    seed: int | None = None

    def __post_init__(self) -> None:
        if not self.base_url.strip():
            raise ConfigError("LLM_BASE_URL must not be empty")
        if not self.model.strip():
            raise ConfigError("LLM_MODEL must not be empty")
        if not 0.0 <= self.temperature <= 2.0:
            raise ConfigError("temperature must be between 0.0 and 2.0")
        if not 0.0 < self.top_p <= 1.0:
            raise ConfigError("top_p must be between 0.0 and 1.0")
        if self.max_tokens <= 0:
            raise ConfigError("max_tokens must be positive")
        if self.timeout_s <= 0:
            raise ConfigError("timeout_s must be positive")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Config":
        env = os.environ if env is None else env

        base_url = (env.get("LLM_BASE_URL") or DEFAULT_LLM_BASE_URL).strip()
        model = (env.get("LLM_MODEL") or DEFAULT_LLM_MODEL).strip()
        api_key = (env.get("LLM_API_KEY") or "").strip()

        if not api_key:
            if _is_local_base_url(base_url):
                # Ollama ignores the key, but the OpenAI client requires a value.
                api_key = "ollama"
            else:
                raise ConfigError(
                    "LLM_API_KEY belum di-set. Isi environment variable LLM_API_KEY "
                    "(atau arahkan LLM_BASE_URL ke Ollama lokal)."
                )

        seed_raw = (env.get("LLM_SEED") or "").strip()
        try:
            seed = int(seed_raw) if seed_raw else None
        except ValueError as exc:
            raise ConfigError(
                f"LLM_SEED must be an integer, got {seed_raw!r}"
            ) from exc

        return cls(
            base_url=base_url,
            model=model,
            api_key=api_key,
            temperature=_env_float(env, "LLM_TEMPERATURE", TEMPERATURE),
            top_p=_env_float(env, "LLM_TOP_P", DEFAULT_TOP_P),
            max_tokens=_env_int(env, "LLM_MAX_TOKENS", DEFAULT_MAX_TOKENS),
            timeout_s=_env_float(env, "LLM_TIMEOUT_S", DEFAULT_TIMEOUT_S),
            seed=seed,
        )


# ---------------------------------------------------------------------------
# LLM setup
# ---------------------------------------------------------------------------
def build_llm(config: Config | None = None) -> ChatOpenAI:
    """Create the OpenAI-compatible chat client from configuration."""
    if config is None:
        _load_env_files()
        config = Config.from_env()

    kwargs: dict[str, Any] = {
        "model": config.model,
        "base_url": config.base_url,
        "api_key": config.api_key,
        "temperature": config.temperature,
        "top_p": config.top_p,
        "max_tokens": config.max_tokens,
        "timeout": config.timeout_s,
        # Retries are handled explicitly below with exponential backoff.
        "max_retries": 0,
    }
    if config.seed is not None:
        kwargs["seed"] = config.seed
    return ChatOpenAI(**kwargs)


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, (RateLimitError, APIConnectionError, APITimeoutError)):
        return True
    if isinstance(exc, APIStatusError):
        status = getattr(exc, "status_code", None)
        if status in (408, 409, 429):
            return True
        return isinstance(status, int) and status >= 500
    return False


def invoke_with_retry(runnable: Any, messages: list[Any]) -> Any:
    """Invoke the LLM, retrying transient API errors with exponential backoff."""
    for attempt in range(MAX_API_RETRIES + 1):
        try:
            return runnable.invoke(messages)
        except Exception as exc:  # noqa: BLE001 - classified by _is_retryable
            if not _is_retryable(exc):
                raise
            if attempt >= MAX_API_RETRIES:
                raise LLMAPIError(
                    f"LLM API gagal setelah {attempt + 1} percobaan: {exc}"
                ) from exc
            delay = RETRY_BACKOFF_BASE_SEC * (2**attempt)
            logger.warning(
                "LLM API error (%s). Retry %d/%d dalam %.1f detik...",
                type(exc).__name__,
                attempt + 1,
                MAX_API_RETRIES,
                delay,
            )
            time.sleep(delay)

    raise AssertionError("unreachable")  # pragma: no cover


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
def build_tools(env: TaskEnvironment) -> list[BaseTool]:
    """Build the two tools the LLM may choose from."""

    @tool
    def schedule_task(task_id: str) -> str:
        """Schedule a Pending task if it fits in the remaining time.

        The task is scheduled whole. If its duration exceeds the remaining
        time, the request is rejected and the task is not split.
        """
        return env.schedule_task(task_id)

    @tool
    def postpone_task(task_id: str) -> str:
        """Postpone a Pending task.

        Use this for a Pending task that cannot be scheduled now because it
        does not fit in the remaining time.
        """
        return env.postpone_task(task_id)

    return [schedule_task, postpone_task]


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------
def _has_pending(snapshot: dict[str, Any]) -> bool:
    return any(task.get("status") == PENDING for task in snapshot.get("tasks", []))


def _response_text(response: Any) -> str:
    """Extract plain text (the LLM's short reason, if any) from a response."""
    content = getattr(response, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
        return "\n".join(parts).strip()
    return str(content).strip() if content else ""


def build_graph(
    env: TaskEnvironment,
    llm: Any | None = None,
    max_steps: int = MAX_STEPS,
) -> Any:
    """Compile the Observe -> Decide -> Act graph for the given environment.

    ``llm`` may be injected (useful for tests); by default ``build_llm()`` is
    used. The model is bound to the two environment tools.
    """
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps <= 0:
        raise ValueError(f"max_steps harus > 0: {max_steps!r}")
    tools = build_tools(env)
    tools_by_name = {t.name: t for t in tools}
    base_llm = llm if llm is not None else build_llm()
    llm_with_tools = base_llm.bind_tools(tools)

    def observe(state: AgentState) -> dict[str, Any]:
        return {"snapshot": env.get_task_state()}

    def decide(state: AgentState) -> dict[str, Any]:
        last_result = state.get("last_result") or "No previous action (first decision)."
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    "Current state:\n"
                    + json.dumps(state.get("snapshot", {}), ensure_ascii=False, indent=2)
                    + "\n\nResult of the previous action:\n"
                    + last_result
                    + "\n\nChoose exactly one tool call."
                )
            ),
        ]

        response = invoke_with_retry(llm_with_tools, messages)
        reason = _response_text(response)
        tool_calls = getattr(response, "tool_calls", None) or []

        if not tool_calls:
            logger.warning(
                "LLM tidak memanggil tool. Respons teks: %s", reason or "(kosong)"
            )
            return {"tool_call": {"name": None, "args": {}, "reason": reason}}

        if len(tool_calls) > 1:
            logger.warning(
                "LLM mengirim %d tool call; hanya yang pertama dijalankan.",
                len(tool_calls),
            )

        selected = tool_calls[0]
        args = selected.get("args") or {}
        if not isinstance(args, dict):
            args = {}
        return {
            "tool_call": {
                "name": selected.get("name"),
                "args": args,
                "reason": reason,
            }
        }

    def act(state: AgentState) -> dict[str, Any]:
        step = int(state.get("step", 0)) + 1
        tool_call = state.get("tool_call") or {}
        name = tool_call.get("name")
        args = tool_call.get("args") or {}
        reason = tool_call.get("reason") or ""

        if not name:
            result = (
                "ERROR: No tool call was made. Choose exactly one tool: "
                "schedule_task(task_id) or postpone_task(task_id)."
            )
        elif name not in tools_by_name:
            result = f"ERROR: Unknown tool {name!r}."
        else:
            try:
                result = tools_by_name[name].invoke(args)
                if not isinstance(result, str):
                    result = json.dumps(result, ensure_ascii=False)
            except Exception as exc:  # invalid/missing arguments, etc.
                result = f"ERROR: Tool {name!r} failed: {exc}"

        # Refresh the snapshot after the action so the routing edge and the
        # next observe cycle see the updated environment.
        snapshot = env.get_task_state()
        entry = {
            "step": step,
            "reason": reason,
            "tool": name,
            "args": args,
            "result": result,
            "remaining_min": snapshot["remaining_min"],
        }
        history = [*state.get("history", []), entry]
        logger.info(
            "[step %d] reason=%s | tool=%s | args=%s | result=%s | remaining_min=%s",
            step,
            reason or "(tidak ada)",
            name or "(tidak ada)",
            json.dumps(args, ensure_ascii=False),
            result,
            snapshot["remaining_min"],
        )
        return {
            "last_result": result,
            "snapshot": snapshot,
            "step": step,
            "history": history,
        }

    def after_observe(state: AgentState) -> str:
        return "decide" if _has_pending(state.get("snapshot", {})) else "end"

    def after_act(state: AgentState) -> str:
        if int(state.get("step", 0)) >= max_steps:
            return "end"
        return "observe" if _has_pending(state.get("snapshot", {})) else "end"

    builder = StateGraph(AgentState)
    builder.add_node("observe", observe)
    builder.add_node("decide", decide)
    builder.add_node("act", act)
    builder.add_edge(START, "observe")
    builder.add_conditional_edges(
        "observe", after_observe, {"decide": "decide", "end": END}
    )
    builder.add_edge("decide", "act")
    builder.add_conditional_edges(
        "act", after_act, {"observe": "observe", "end": END}
    )
    return builder.compile()


# ---------------------------------------------------------------------------
# Execution helpers
# ---------------------------------------------------------------------------
def initial_state() -> AgentState:
    return {
        "snapshot": {},
        "last_result": "",
        "tool_call": None,
        "step": 0,
        "history": [],
    }


def execute_graph(
    graph: Any,
    on_state: Callable[[AgentState], None] | None = None,
    recursion_limit: int = RECURSION_LIMIT,
) -> dict[str, Any]:
    """Run the graph from the initial state.

    ``on_state`` is called with every state emitted by ``stream``; the test
    script uses it to inject task D after the first cycle (scenario 9.2).
    """
    state = initial_state()
    final_state: AgentState = state
    try:
        for current in graph.stream(
            state,
            config={"recursion_limit": recursion_limit},
            stream_mode="values",
        ):
            final_state = current
            if on_state is not None:
                on_state(current)
        return {"ok": True, "state": final_state}
    except LLMAPIError as exc:
        logger.error("Dihentikan karena error API: %s", exc)
        return {"ok": False, "state": final_state, "error": str(exc)}


def _log_outcome(env: TaskEnvironment, result: dict[str, Any]) -> None:
    logger.info("Schedule akhir : %s", env.schedule)
    logger.info("Sisa waktu     : %d menit", env.remaining_min)
    logger.info(
        "Status task    : %s",
        ", ".join(f"{task.id}={task.status}" for task in env.tasks),
    )
    if not result.get("ok"):
        logger.info("Run berhenti karena error: %s", result.get("error", "tidak diketahui"))


# ---------------------------------------------------------------------------
# Test scenarios (bagian 9)
# ---------------------------------------------------------------------------
def scenario_9_1(llm: Any | None = None) -> TaskEnvironment:
    """Skenario 9.1: Dasar (180 menit)."""
    logger.info("")
    logger.info("=== Skenario 9.1: Dasar (180 menit) ===")
    env = TaskEnvironment(remaining_min=180)
    env.add_task(Task("A", "Task A", "High", 1, 120))
    env.add_task(Task("B", "Task B", "Medium", 3, 60))
    env.add_task(Task("C", "Task C", "Low", 7, 30))

    graph = build_graph(env, llm=llm)
    result = execute_graph(graph)
    _log_outcome(env, result)
    return env


def scenario_9_2(llm: Any | None = None) -> TaskEnvironment:
    """Skenario 9.2: Perubahan environment (task D masuk setelah siklus 1)."""
    logger.info("")
    logger.info("=== Skenario 9.2: Perubahan environment ===")
    env = TaskEnvironment(remaining_min=180)
    env.add_task(Task("A", "Task A", "High", 1, 120))
    env.add_task(Task("B", "Task B", "Medium", 3, 60))
    env.add_task(Task("C", "Task C", "Low", 7, 30))

    graph = build_graph(env, llm=llm)
    injected = {"done": False}

    def inject_after_first_cycle(current: AgentState) -> None:
        if not injected["done"] and int(current.get("step", 0)) >= 1:
            # Test script (not the LLM) injects D once the first cycle is done,
            # i.e. after act has run. The next observe will see D.
            env.add_task(Task("D", "Task D", "High", 1, 60))
            injected["done"] = True
            logger.info(
                "Test script : task D (High, 1 hari, 60 menit) ditambahkan "
                "setelah siklus pertama."
            )

    result = execute_graph(graph, on_state=inject_after_first_cycle)
    if not injected["done"]:
        logger.warning("Task D tidak sempat diinjeksi (run berhenti sebelum step 1).")
    _log_outcome(env, result)
    return env


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    _load_env_files()
    try:
        llm = build_llm()
    except Exception as exc:  # missing API key, invalid config, etc.
        logger.error("Gagal menyiapkan LLM: %s", exc)
        raise SystemExit(1) from exc

    scenario_9_1(llm)
    scenario_9_2(llm)


if __name__ == "__main__":
    main()
