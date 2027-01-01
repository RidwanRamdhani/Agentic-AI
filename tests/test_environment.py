from __future__ import annotations

import pytest

from environment import (
    PENDING,
    POSTPONED,
    SCHEDULED,
    Task,
    TaskEnvironment,
)


def make_task(
    task_id: str = "A",
    *,
    priority: str = "Medium",
    due_in_days: int = 3,
    duration_min: int = 30,
    status: str = PENDING,
) -> Task:
    return Task(
        id=task_id,
        name=f"Task {task_id}",
        priority=priority,
        due_in_days=due_in_days,
        duration_min=duration_min,
        status=status,
    )


# --------------------------------------------------------------------- happy
def test_schedule_task_success() -> None:
    env = TaskEnvironment(remaining_min=180, tasks=[make_task("A", duration_min=120)])
    result = env.schedule_task("A")

    assert result.startswith("OK:")
    assert env.remaining_min == 60
    assert env.schedule == ["A"]
    assert env.tasks[0].status == SCHEDULED


def test_schedule_task_exactly_fits() -> None:
    env = TaskEnvironment(remaining_min=120)
    env.add_task(make_task("A", duration_min=120))

    assert env.schedule_task("A").startswith("OK:")
    assert env.remaining_min == 0


def test_postpone_task_does_not_consume_time() -> None:
    env = TaskEnvironment(remaining_min=180)
    env.add_task(make_task("A", duration_min=120))

    result = env.postpone_task("A")

    assert result.startswith("OK:")
    assert env.remaining_min == 180
    assert env.schedule == []
    assert env.tasks[0].status == POSTPONED


def test_add_task_accepts_dict() -> None:
    env = TaskEnvironment()
    task = env.add_task(
        {
            "id": "A",
            "name": "Task A",
            "priority": "High",
            "due_in_days": 1,
            "duration_min": 30,
        }
    )

    assert isinstance(task, Task)
    assert task.status == PENDING
    assert env.get_task_state()["tasks"][0]["id"] == "A"


# ---------------------------------------------------------------- rejections
def test_schedule_over_remaining_is_rejected_without_mutation() -> None:
    env = TaskEnvironment(remaining_min=60)
    env.add_task(make_task("A", duration_min=61))
    before = env.get_task_state()

    result = env.schedule_task("A")

    assert result.startswith("ERROR:")
    assert "does not fit" in result
    assert env.get_task_state() == before


def test_schedule_unknown_id() -> None:
    env = TaskEnvironment(tasks=[make_task("A")])

    result = env.schedule_task("Z")

    assert result.startswith("ERROR:")
    assert "not found" in result
    assert env.get_task_state()["remaining_min"] == 180


def test_schedule_non_pending_task() -> None:
    env = TaskEnvironment(tasks=[make_task("A", duration_min=30)])
    env.schedule_task("A")

    result = env.schedule_task("A")

    assert result.startswith("ERROR:")
    assert "not Pending" in result
    assert env.schedule == ["A"]


def test_postpone_non_pending_task() -> None:
    env = TaskEnvironment(tasks=[make_task("A")])
    env.postpone_task("A")

    result = env.postpone_task("A")

    assert result.startswith("ERROR:")
    assert "not Pending" in result
    assert env.tasks[0].status == POSTPONED


def test_add_duplicate_id() -> None:
    env = TaskEnvironment(tasks=[make_task("A")])

    with pytest.raises(ValueError, match="already exists"):
        env.add_task(make_task("A"))


# ---------------------------------------------------------------- validation
@pytest.mark.parametrize(
    "kwargs",
    [
        {"id": ""},
        {"name": "   "},
        {"priority": "Urgent"},
        {"due_in_days": -1},
        {"duration_min": 0},
        {"duration_min": -5},
        {"status": "Bogus"},
    ],
)
def test_invalid_task_fields_raise_value_error(kwargs: dict) -> None:
    values = {
        "id": "A",
        "name": "Task A",
        "priority": "Medium",
        "due_in_days": 3,
        "duration_min": 30,
        "status": PENDING,
    }
    values.update(kwargs)
    with pytest.raises(ValueError):
        Task(**values)


def test_negative_remaining_rejected() -> None:
    with pytest.raises(ValueError):
        TaskEnvironment(remaining_min=-1)


# ------------------------------------------------------------------ snapshot
def test_get_task_state_returns_independent_copy() -> None:
    env = TaskEnvironment(tasks=[make_task("A")])
    snapshot = env.get_task_state()

    snapshot["tasks"][0]["status"] = SCHEDULED
    snapshot["schedule"].append("A")
    env.schedule_task("A")

    fresh = env.get_task_state()
    assert fresh["tasks"][0]["status"] == SCHEDULED
    assert fresh["schedule"] == ["A"]
    assert fresh is not snapshot
