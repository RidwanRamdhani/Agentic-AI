"""Task scheduling environment for Version C (Agentic AI).

The environment is the single source of truth for task state. The LLM may
only change it through the tools exposed by the agent:

    schedule_task(task_id)
    postpone_task(task_id)

Every constraint is enforced here, not in the prompt: an unknown task id,
a task that is not Pending, or a task that does not fit in the remaining
time is rejected and the state is left unchanged. Tasks are never split.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable

PENDING = "Pending"
SCHEDULED = "Scheduled"
POSTPONED = "Postponed"

PRIORITIES = ("High", "Medium", "Low")
STATUSES = (PENDING, SCHEDULED, POSTPONED)
INITIAL_REMAINING_MIN = 180


@dataclass
class Task:
    """A single task in the scheduling environment."""

    id: str
    name: str
    priority: str
    due_in_days: int
    duration_min: int
    status: str = PENDING

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("id tidak boleh kosong")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name tidak boleh kosong")
        if self.priority not in PRIORITIES:
            raise ValueError(
                f"priority tidak valid: {self.priority!r}; "
                f"pilih salah satu dari {PRIORITIES}"
            )
        if (
            isinstance(self.due_in_days, bool)
            or not isinstance(self.due_in_days, int)
            or self.due_in_days < 0
        ):
            raise ValueError(
                f"due_in_days tidak boleh negatif: {self.due_in_days!r}"
            )
        if (
            isinstance(self.duration_min, bool)
            or not isinstance(self.duration_min, int)
            or self.duration_min <= 0
        ):
            raise ValueError(f"duration_min harus > 0: {self.duration_min!r}")
        if self.status not in STATUSES:
            raise ValueError(
                f"status tidak valid: {self.status!r}; "
                f"pilih salah satu dari {STATUSES}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TaskEnvironment:
    """Holds tasks, the schedule, and the remaining available time."""

    def __init__(
        self,
        remaining_min: int = INITIAL_REMAINING_MIN,
        tasks: Iterable[Task] | None = None,
    ) -> None:
        if (
            isinstance(remaining_min, bool)
            or not isinstance(remaining_min, int)
            or remaining_min < 0
        ):
            raise ValueError(
                f"remaining_min tidak boleh negatif: {remaining_min!r}"
            )
        self.remaining_min = remaining_min
        self.tasks: list[Task] = []
        self.schedule: list[str] = []
        for task in tasks or []:
            self.add_task(task)

    # ------------------------------------------------------------------
    # State access
    # ------------------------------------------------------------------
    def add_task(self, task: Task | dict[str, Any]) -> Task:
        """Add a task to the environment.

        Used by the initial setup and by the Version C test script to inject
        a new task while the agent is running (scenario 9.2). The LLM cannot
        call this method.
        """
        if isinstance(task, dict):
            task = Task(**task)
        if self._find(task.id) is not None:
            raise ValueError(f"Task id {task.id!r} already exists.")
        self.tasks.append(task)
        return task

    def get_task_state(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of the environment."""
        return {
            "remaining_min": self.remaining_min,
            "tasks": [task.to_dict() for task in self.tasks],
            "schedule": list(self.schedule),
        }

    # ------------------------------------------------------------------
    # Tools callable by the LLM (through the graph's act node)
    # ------------------------------------------------------------------
    def schedule_task(self, task_id: str) -> str:
        """Schedule a Pending task if it fits in the remaining time.

        The task is scheduled whole: either its full duration is deducted
        from remaining_min, or the action is rejected.
        """
        task, error = self._get_pending_task(task_id)
        if error is not None:
            return error

        if task.duration_min > self.remaining_min:
            return (
                f"ERROR: Task {task.id!r} ({task.duration_min} min) does not fit "
                f"in remaining time ({self.remaining_min} min). "
                "Task is not split and was not scheduled."
            )

        self.remaining_min -= task.duration_min
        task.status = SCHEDULED
        self.schedule.append(task.id)
        return (
            f"OK: Task {task.id!r} scheduled ({task.duration_min} min). "
            f"Remaining time: {self.remaining_min} min."
        )

    def postpone_task(self, task_id: str) -> str:
        """Postpone a Pending task."""
        task, error = self._get_pending_task(task_id)
        if error is not None:
            return error

        task.status = POSTPONED
        return f"OK: Task {task.id!r} postponed."

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _find(self, task_id: str) -> Task | None:
        for task in self.tasks:
            if task.id == task_id:
                return task
        return None

    def _get_pending_task(self, task_id: str) -> tuple[Task | None, str | None]:
        task = self._find(task_id)
        if task is None:
            return None, f"ERROR: Task id {task_id!r} not found."
        if task.status != PENDING:
            return None, (
                f"ERROR: Task {task_id!r} is {task.status}, not Pending. "
                "Only Pending tasks can be changed."
            )
        return task, None
