from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import cli
from agentic_ai import agentic_app as app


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

    def bind_tools(self, tools: list[Any]) -> "ScriptedLLM":
        return self

    def invoke(self, messages: list[Any]) -> FakeResponse:
        self.calls.append(messages)
        if not self.responses:
            raise AssertionError("ScriptedLLM ran out of responses")
        return self.responses.pop(0)


def make_json(path: Path, payload: Any) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_load_json_list_uses_default_remaining(tmp_path: Path) -> None:
    path = make_json(
        tmp_path / "tasks.json",
        [
            {
                "id": "A",
                "priority": "High",
                "due_in_days": 1,
                "duration_min": 30,
            }
        ],
    )

    remaining, tasks = cli.load_input(path)

    assert remaining == 180
    assert len(tasks) == 1
    assert tasks[0].name == "A"
    assert tasks[0].priority == "High"
    assert tasks[0].status == "Pending"


def test_load_json_object_with_remaining_and_status(tmp_path: Path) -> None:
    path = make_json(
        tmp_path / "tasks.json",
        {
            "remaining_min": 60,
            "tasks": [
                {
                    "id": "A",
                    "name": "Laporan mingguan",
                    "priority": "High",
                    "due_in_days": 1,
                    "duration_min": 120,
                    "status": "Scheduled",
                }
            ],
        },
    )

    remaining, tasks = cli.load_input(path)

    assert remaining == 60
    assert tasks[0].name == "Laporan mingguan"
    assert tasks[0].status == "Scheduled"


def test_load_json_missing_field(tmp_path: Path) -> None:
    path = make_json(
        tmp_path / "tasks.json",
        [{"id": "A", "priority": "High", "due_in_days": 1}],
    )

    with pytest.raises(ValueError, match="duration_min"):
        cli.load_input(path)


def test_load_json_bad_priority(tmp_path: Path) -> None:
    path = make_json(
        tmp_path / "tasks.json",
        [
            {
                "id": "A",
                "priority": "Urgent",
                "due_in_days": 1,
                "duration_min": 30,
            }
        ],
    )

    with pytest.raises(ValueError, match="priority"):
        cli.load_input(path)


def test_load_json_duplicate_id(tmp_path: Path) -> None:
    path = make_json(
        tmp_path / "tasks.json",
        [
            {"id": "A", "priority": "High", "due_in_days": 1, "duration_min": 30},
            {"id": "A", "priority": "Low", "due_in_days": 2, "duration_min": 20},
        ],
    )

    with pytest.raises(ValueError, match="duplikat"):
        cli.load_input(path)


def _patch_llm(monkeypatch: pytest.MonkeyPatch, llm: Any) -> None:
    monkeypatch.setattr(cli, "_load_env_files", lambda: None)
    monkeypatch.setattr(
        cli.Config,
        "from_env",
        classmethod(lambda cls: app.Config(api_key="test-key")),
    )
    monkeypatch.setattr(cli, "build_llm", lambda config: llm)


def test_cli_runs_json_file(monkeypatch, tmp_path: Path, capsys) -> None:
    path = make_json(
        tmp_path / "tasks.json",
        [
            {
                "id": "A",
                "name": "Task A",
                "priority": "High",
                "due_in_days": 1,
                "duration_min": 120,
            },
            {
                "id": "B",
                "name": "Task B",
                "priority": "Medium",
                "due_in_days": 3,
                "duration_min": 60,
            },
            {
                "id": "C",
                "name": "Task C",
                "priority": "Low",
                "due_in_days": 7,
                "duration_min": 30,
            },
        ],
    )
    llm = ScriptedLLM(
        [
            FakeResponse("schedule_task", {"task_id": "A"}),
            FakeResponse("schedule_task", {"task_id": "B"}),
            FakeResponse("postpone_task", {"task_id": "C"}),
        ]
    )
    _patch_llm(monkeypatch, llm)

    exit_code = cli.main([str(path)])

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "Sisa waktu awal: 180 menit" in out
    assert "Jadwal akhir" in out
    assert "Task A" in out
    assert "Task B" in out
    assert "Ditunda (tidak masuk jadwal)" in out
    assert "Sisa waktu: 0 menit" in out
    assert "A=Scheduled" in out
    assert "C=Postponed" in out


def test_cli_remaining_override_and_max_steps(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    path = make_json(
        tmp_path / "tasks.json",
        {
            "remaining_min": 180,
            "tasks": [
                {
                    "id": "A",
                    "priority": "High",
                    "due_in_days": 1,
                    "duration_min": 30,
                },
                {
                    "id": "B",
                    "priority": "Medium",
                    "due_in_days": 3,
                    "duration_min": 30,
                },
            ],
        },
    )
    llm = ScriptedLLM(
        [
            FakeResponse("schedule_task", {"task_id": "A"}),
            FakeResponse("schedule_task", {"task_id": "B"}),
        ]
    )
    _patch_llm(monkeypatch, llm)

    exit_code = cli.main([str(path), "--remaining", "90", "--max-steps", "1"])

    out = capsys.readouterr().out
    assert exit_code == 0
    assert "Sisa waktu awal: 90 menit" in out
    assert "Sisa waktu: 60 menit" in out
    assert "Masih Pending" in out
    assert "B=Pending" in out
    assert len(llm.calls) == 1


def test_cli_bad_json_returns_error(monkeypatch, tmp_path: Path, capsys) -> None:
    path = tmp_path / "tasks.json"
    path.write_text("{not valid json", encoding="utf-8")
    _patch_llm(monkeypatch, ScriptedLLM([]))

    assert cli.main([str(path)]) == 2
    assert "Gagal membaca input" in capsys.readouterr().out


def test_cli_without_tasks_returns_error(monkeypatch, capsys) -> None:
    monkeypatch.setattr(cli, "read_interactive", lambda *args, **kwargs: (180, []))
    _patch_llm(monkeypatch, ScriptedLLM([]))

    assert cli.main([]) == 2
    assert "Tidak ada task" in capsys.readouterr().out


def test_cli_missing_api_key_returns_error(monkeypatch, tmp_path: Path, capsys) -> None:
    path = make_json(
        tmp_path / "tasks.json",
        [
            {
                "id": "A",
                "priority": "High",
                "due_in_days": 1,
                "duration_min": 30,
            }
        ],
    )
    monkeypatch.setattr(cli, "_load_env_files", lambda: None)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")

    assert cli.main([str(path)]) == 2
    assert "Configuration error" in capsys.readouterr().out


def test_cli_rejects_invalid_max_steps(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    path = make_json(
        tmp_path / "tasks.json",
        [
            {
                "id": "A",
                "priority": "High",
                "due_in_days": 1,
                "duration_min": 30,
            }
        ],
    )
    _patch_llm(monkeypatch, ScriptedLLM([FakeResponse("schedule_task", {"task_id": "A"})]))

    assert cli.main([str(path), "--max-steps", "0"]) == 2
    assert "Argumen tidak valid" in capsys.readouterr().out


def _fake_input(monkeypatch, answers: list[str]) -> list[str]:
    prompts: list[str] = []
    queue = iter(answers)

    def fake_input(prompt: str = "") -> str:
        prompts.append(prompt)
        return next(queue)

    monkeypatch.setattr("builtins.input", fake_input)
    return prompts


def test_read_interactive_prompts_remaining_first(monkeypatch, capsys) -> None:
    prompts = _fake_input(
        monkeypatch,
        ["240", "A", "Task A", "High", "1", "30", ""],
    )

    remaining, tasks = cli.read_interactive()

    assert remaining == 240
    assert "sisa waktu awal" in prompts[0].lower()
    assert [task.id for task in tasks] == ["A"]
    assert tasks[0].name == "Task A"
    assert tasks[0].priority == "High"
    assert "task A ditambahkan" in capsys.readouterr().out


def test_read_interactive_remaining_empty_uses_default(monkeypatch) -> None:
    _fake_input(monkeypatch, ["", ""])

    remaining, tasks = cli.read_interactive()

    assert remaining == 180
    assert tasks == []


def test_read_interactive_invalid_remaining_then_valid(monkeypatch, capsys) -> None:
    _fake_input(monkeypatch, ["abc", "-5", "300", ""])

    remaining, tasks = cli.read_interactive()

    assert remaining == 300
    assert tasks == []
    out = capsys.readouterr().out
    assert "masukkan angka bulat" in out
    assert "tidak boleh negatif" in out


def test_cli_interactive_uses_default_remaining(monkeypatch, capsys) -> None:
    _fake_input(monkeypatch, ["", "A", "Task A", "High", "1", "30", ""])
    llm = ScriptedLLM([FakeResponse("schedule_task", {"task_id": "A"})])
    _patch_llm(monkeypatch, llm)

    assert cli.main([]) == 0
    out = capsys.readouterr().out
    assert "Sisa waktu awal: 180 menit" in out
    assert "Sisa waktu: 150 menit" in out
