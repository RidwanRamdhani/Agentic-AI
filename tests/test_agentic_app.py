from __future__ import annotations

from typing import Any

import pytest

from agentic_ai import agentic_app as app
from environment import PENDING, POSTPONED, SCHEDULED, Task, TaskEnvironment


class FakeResponse:
    def __init__(
        self,
        name: str | None = None,
        args: dict[str, Any] | None = None,
        content: str = "",
    ) -> None:
        self.content = content
        self.tool_calls = (
            []
            if name is None
            else [{"name": name, "args": args or {}, "id": "call-1"}]
        )


class ScriptedLLM:
    def __init__(self, responses: list[FakeResponse]) -> None:
        self.responses = list(responses)
        self.calls: list[list[Any]] = []
        self.bound_tools: list[Any] = []

    def bind_tools(self, tools: list[Any]) -> "ScriptedLLM":
        self.bound_tools = list(tools)
        return self

    def invoke(self, messages: list[Any]) -> FakeResponse:
        self.calls.append(messages)
        if not self.responses:
            raise AssertionError("ScriptedLLM ran out of responses")
        return self.responses.pop(0)


def make_task(
    task_id: str,
    *,
    priority: str = "Medium",
    due_in_days: int = 3,
    duration_min: int = 30,
) -> Task:
    return Task(
        id=task_id,
        name=f"Task {task_id}",
        priority=priority,
        due_in_days=due_in_days,
        duration_min=duration_min,
    )


def base_env() -> TaskEnvironment:
    return TaskEnvironment(
        remaining_min=180,
        tasks=[
            make_task("A", priority="High", due_in_days=1, duration_min=120),
            make_task("B", priority="Medium", due_in_days=3, duration_min=60),
            make_task("C", priority="Low", due_in_days=7, duration_min=30),
        ],
    )


# ------------------------------------------------------------------ scenario
def test_scenario_9_1_basic() -> None:
    llm = ScriptedLLM(
        [
            FakeResponse("schedule_task", {"task_id": "A"}, "A first"),
            FakeResponse("schedule_task", {"task_id": "B"}, "B fits"),
            FakeResponse("postpone_task", {"task_id": "C"}, "C does not fit"),
        ]
    )
    env = app.scenario_9_1(llm)

    assert env.schedule == ["A", "B"]
    assert env.remaining_min == 0
    assert [task.status for task in env.tasks] == [
        SCHEDULED,
        SCHEDULED,
        POSTPONED,
    ]
    assert [tool.name for tool in llm.bound_tools] == [
        "schedule_task",
        "postpone_task",
    ]
    # First decision sees the initial snapshot; later ones see the updated one.
    assert '"remaining_min": 180' in llm.calls[0][1].content
    assert '"remaining_min": 60' in llm.calls[1][1].content


def test_scenario_9_2_injects_task_d_after_first_cycle() -> None:
    llm = ScriptedLLM(
        [
            FakeResponse("schedule_task", {"task_id": "A"}),
            FakeResponse("schedule_task", {"task_id": "D"}),
            FakeResponse("postpone_task", {"task_id": "B"}),
            FakeResponse("postpone_task", {"task_id": "C"}),
        ]
    )
    env = app.scenario_9_2(llm)

    assert env.schedule == ["A", "D"]
    assert env.remaining_min == 0
    assert [task.id for task in env.tasks] == ["A", "B", "C", "D"]
    assert [task.status for task in env.tasks] == [
        SCHEDULED,
        POSTPONED,
        POSTPONED,
        SCHEDULED,
    ]
    # Task D appears in the second request sent to the LLM.
    assert '"id": "D"' in llm.calls[1][1].content


def test_graph_records_history_and_handles_no_tool_call() -> None:
    env = TaskEnvironment(tasks=[make_task("A", duration_min=30)])
    llm = ScriptedLLM(
        [
            FakeResponse(content="I forgot to call a tool"),
            FakeResponse("schedule_task", {"task_id": "A"}),
        ]
    )
    graph = app.build_graph(env, llm=llm)
    result = app.execute_graph(graph)

    assert result["ok"] is True
    history = result["state"]["history"]
    assert len(history) == 2
    assert history[0]["tool"] is None
    assert "No tool call" in history[0]["result"]
    assert history[1]["tool"] == "schedule_task"
    assert env.schedule == ["A"]


def test_graph_handles_unknown_tool_and_bad_arguments() -> None:
    env = TaskEnvironment(tasks=[make_task("A", duration_min=30)])
    llm = ScriptedLLM(
        [
            FakeResponse("finish"),
            FakeResponse("schedule_task", {}),
            FakeResponse("schedule_task", {"task_id": "A"}),
        ]
    )
    graph = app.build_graph(env, llm=llm)
    result = app.execute_graph(graph)

    history = result["state"]["history"]
    assert "Unknown tool" in history[0]["result"]
    assert "failed" in history[1]["result"]
    assert env.schedule == ["A"]


def test_graph_stops_at_max_steps() -> None:
    env = TaskEnvironment(
        tasks=[
            make_task("A", duration_min=30),
            make_task("B", duration_min=30),
        ]
    )
    llm = ScriptedLLM(
        [
            FakeResponse("schedule_task", {"task_id": "A"}),
            FakeResponse("schedule_task", {"task_id": "B"}),
        ]
    )
    graph = app.build_graph(env, llm=llm, max_steps=1)
    result = app.execute_graph(graph)

    assert result["ok"] is True
    assert env.schedule == ["A"]
    assert len(result["state"]["history"]) == 1
    assert env.tasks[1].status == PENDING


def test_build_graph_rejects_non_positive_max_steps() -> None:
    with pytest.raises(ValueError):
        app.build_graph(TaskEnvironment(), llm=ScriptedLLM([]), max_steps=0)


def test_environment_rejection_is_sent_back_to_llm() -> None:
    env = TaskEnvironment(remaining_min=60, tasks=[make_task("A", duration_min=90)])
    llm = ScriptedLLM(
        [
            FakeResponse("schedule_task", {"task_id": "A"}),
            FakeResponse("postpone_task", {"task_id": "A"}),
        ]
    )
    result = app.execute_graph(app.build_graph(env, llm=llm))

    history = result["state"]["history"]
    assert "does not fit" in history[0]["result"]
    assert env.schedule == []
    assert env.tasks[0].status == POSTPONED


# -------------------------------------------------------------------- retry
class FlakyRunnable:
    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.calls = 0

    def invoke(self, messages: list[Any]) -> str:
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError("temporary")
        return "ok"


def test_invoke_with_retry_retries_transient_errors(monkeypatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(app, "_is_retryable", lambda exc: True)
    monkeypatch.setattr(app.time, "sleep", sleeps.append)
    runnable = FlakyRunnable(failures=2)

    assert app.invoke_with_retry(runnable, []) == "ok"
    assert runnable.calls == 3
    assert sleeps == [1.0, 2.0]


def test_invoke_with_retry_gives_up_after_max_retries(monkeypatch) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(app, "_is_retryable", lambda exc: True)
    monkeypatch.setattr(app.time, "sleep", sleeps.append)
    runnable = FlakyRunnable(failures=10)

    with pytest.raises(app.LLMAPIError, match="4 percobaan"):
        app.invoke_with_retry(runnable, [])
    assert runnable.calls == app.MAX_API_RETRIES + 1
    assert len(sleeps) == app.MAX_API_RETRIES


def test_invoke_with_retry_does_not_retry_non_retryable(monkeypatch) -> None:
    monkeypatch.setattr(app, "_is_retryable", lambda exc: False)
    runnable = FlakyRunnable(failures=1)

    with pytest.raises(RuntimeError, match="temporary"):
        app.invoke_with_retry(runnable, [])
    assert runnable.calls == 1


def test_is_retryable_classification() -> None:
    assert app._is_retryable(ValueError("bad")) is False


# ------------------------------------------------------------------- config
def test_config_from_env_uses_defaults() -> None:
    config = app.Config.from_env({"LLM_API_KEY": "secret"})

    assert config.base_url == "https://openrouter.ai/api/v1"
    assert config.model == "google/gemma-4-26b-a4b-it:free"
    assert config.api_key == "secret"
    assert config.temperature == 0.2
    assert config.top_p == 0.95
    assert config.max_tokens == 800
    assert config.timeout_s == 60.0
    assert config.seed is None


def test_config_from_env_allows_local_without_key() -> None:
    config = app.Config.from_env(
        {"LLM_BASE_URL": "http://localhost:11434/v1", "LLM_MODEL": "qwen3:8b"}
    )

    assert config.api_key == "ollama"


def test_config_from_env_requires_key_for_remote() -> None:
    with pytest.raises(app.ConfigError, match="LLM_API_KEY"):
        app.Config.from_env({})


def test_config_from_env_reads_overrides() -> None:
    config = app.Config.from_env(
        {
            "LLM_API_KEY": "secret",
            "LLM_BASE_URL": "http://127.0.0.1:1234/v1",
            "LLM_MODEL": "local-model",
            "LLM_TEMPERATURE": "0.0",
            "LLM_TOP_P": "0.9",
            "LLM_MAX_TOKENS": "2000",
            "LLM_TIMEOUT_S": "30",
            "LLM_SEED": "7",
        }
    )

    assert config.base_url == "http://127.0.0.1:1234/v1"
    assert config.model == "local-model"
    assert config.temperature == 0.0
    assert config.top_p == 0.9
    assert config.max_tokens == 2000
    assert config.timeout_s == 30.0
    assert config.seed == 7


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("LLM_MAX_TOKENS", "many"),
        ("LLM_TEMPERATURE", "hot"),
        ("LLM_SEED", "abc"),
    ],
)
def test_config_from_env_rejects_invalid_values(name: str, value: str) -> None:
    with pytest.raises(app.ConfigError, match=name):
        app.Config.from_env({"LLM_API_KEY": "secret", name: value})


def test_config_repr_does_not_leak_api_key() -> None:
    config = app.Config(api_key="super-secret")

    assert "super-secret" not in repr(config)


def test_build_llm_passes_config(monkeypatch) -> None:
    captured: dict[str, Any] = {}

    def fake_chat_openai(**kwargs: Any) -> str:
        captured.update(kwargs)
        return "fake-llm"

    monkeypatch.setattr(app, "ChatOpenAI", fake_chat_openai)
    config = app.Config(api_key="secret", model="m", base_url="u", seed=3)

    assert app.build_llm(config) == "fake-llm"
    assert captured["model"] == "m"
    assert captured["base_url"] == "u"
    assert captured["api_key"] == "secret"
    assert captured["temperature"] == 0.2
    assert captured["top_p"] == 0.95
    assert captured["max_tokens"] == 800
    assert captured["timeout"] == 60.0
    assert captured["seed"] == 3
    assert captured["max_retries"] == 0


def test_main_reports_config_error(monkeypatch, caplog) -> None:
    monkeypatch.setattr(app, "_load_env_files", lambda: None)
    monkeypatch.setattr(
        app,
        "build_llm",
        lambda *args, **kwargs: (_ for _ in ()).throw(app.ConfigError("missing key")),
    )

    with pytest.raises(SystemExit) as excinfo:
        app.main()

    assert excinfo.value.code == 1
    assert "Gagal menyiapkan LLM" in caplog.text
