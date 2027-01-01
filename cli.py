"""Command-line runner for the agentic AI scheduler (Version C).

Usage:
    python cli.py                    # interaktif: tanya sisa waktu lalu task
    python cli.py contoh_tasks.json  # input task dari file JSON
    python cli.py tasks.json --remaining 240
    python cli.py tasks.json --max-steps 20
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Sequence

from agentic_ai.agentic_app import (
    MAX_STEPS,
    Config,
    ConfigError,
    _load_env_files,
    build_graph,
    build_llm,
    execute_graph,
)
from environment import (
    INITIAL_REMAINING_MIN,
    PENDING,
    POSTPONED,
    PRIORITIES,
    STATUSES,
    Task,
    TaskEnvironment,
)


def _parse_priority(value: Any) -> str:
    text = str(value).strip().capitalize()
    if text not in PRIORITIES:
        raise ValueError(f"priority harus salah satu dari {PRIORITIES}")
    return text


def _parse_status(value: Any) -> str:
    text = str(value).strip().capitalize()
    if text not in STATUSES:
        raise ValueError(f"status harus salah satu dari {STATUSES}")
    return text


def task_from_mapping(data: dict[str, Any]) -> Task:
    """Build a validated Task from one JSON object."""
    if not isinstance(data, dict):
        raise ValueError(
            f"setiap task harus berupa object, bukan {type(data).__name__}"
        )
    try:
        task_id = str(data["id"])
        return Task(
            id=task_id,
            name=str(data.get("name") or task_id),
            priority=_parse_priority(data.get("priority", "Medium")),
            due_in_days=int(data["due_in_days"]),
            duration_min=int(data["duration_min"]),
            status=_parse_status(data.get("status", PENDING)),
        )
    except KeyError as exc:
        raise ValueError(f"field wajib tidak ada: {exc.args[0]}") from exc
    except (TypeError, ValueError) as exc:
        raise ValueError(str(exc)) from exc


def _check_unique_ids(tasks: Sequence[Task]) -> None:
    seen: set[str] = set()
    for task in tasks:
        if task.id in seen:
            raise ValueError(f"id task duplikat: {task.id!r}")
        seen.add(task.id)


def load_input(path: str | Path) -> tuple[int, list[Task]]:
    """Load ``(remaining_min, tasks)`` from a JSON file.

    Accepted shapes::

        [{"id": "A", ...}, ...]

        {"remaining_min": 180, "tasks": [{"id": "A", ...}, ...]}
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))

    if isinstance(raw, list):
        tasks = [task_from_mapping(item) for item in raw]
        _check_unique_ids(tasks)
        return INITIAL_REMAINING_MIN, tasks
    if not isinstance(raw, dict):
        raise ValueError(
            "JSON harus berupa list task atau object "
            '{"remaining_min": ..., "tasks": [...]}'
        )

    remaining = int(raw.get("remaining_min", INITIAL_REMAINING_MIN))
    items = raw.get("tasks")
    if not isinstance(items, list):
        raise ValueError("field 'tasks' harus berupa list")
    tasks = [task_from_mapping(item) for item in items]
    _check_unique_ids(tasks)
    return remaining, tasks


def prompt_remaining_min(
    default_remaining: int = INITIAL_REMAINING_MIN,
    input_fn: Callable[[str], str] | None = None,
    print_fn: Callable[..., None] | None = None,
) -> int:
    """Prompt for the initial available time in minutes.

    Empty input keeps ``default_remaining``; invalid input re-prompts.
    """
    input_fn = input_fn or input
    print_fn = print_fn or print
    while True:
        try:
            raw = input_fn(
                f"Sisa waktu awal dalam menit ({default_remaining}): "
            ).strip()
        except EOFError:
            return default_remaining
        if not raw:
            return default_remaining
        try:
            remaining = int(raw)
        except ValueError:
            print_fn(f"  ! masukkan angka bulat >= 0, bukan {raw!r}\n")
            continue
        if remaining < 0:
            print_fn("  ! sisa waktu awal tidak boleh negatif\n")
            continue
        return remaining


def read_interactive(
    default_remaining: int = INITIAL_REMAINING_MIN,
    input_fn: Callable[[str], str] | None = None,
    print_fn: Callable[..., None] | None = None,
) -> tuple[int, list[Task]]:
    """Prompt for the available time first, then tasks until an empty id."""
    input_fn = input_fn or input
    print_fn = print_fn or print
    remaining = prompt_remaining_min(default_remaining, input_fn, print_fn)
    print_fn()
    print_fn("Masukkan task satu per satu. ID kosong = selesai.\n")
    tasks: list[Task] = []

    while True:
        try:
            task_id = input_fn("ID task (kosong=selesai): ").strip()
        except EOFError:
            break
        if not task_id:
            break
        if any(task.id == task_id for task in tasks):
            print_fn(f"  ! id {task_id!r} sudah dipakai\n")
            continue

        try:
            name = input_fn("Nama task: ").strip() or task_id
            priority_raw = (
                input_fn("Priority [High/Medium/Low] (Medium): ").strip()
                or "Medium"
            )
            priority = _parse_priority(priority_raw)
            due_raw = input_fn("Due in days (0): ").strip() or "0"
            duration_raw = input_fn("Duration (minutes): ").strip()
            if not duration_raw:
                raise ValueError("duration wajib diisi")
            task = Task(
                id=task_id,
                name=name,
                priority=priority,
                due_in_days=int(due_raw),
                duration_min=int(duration_raw),
            )
        except EOFError:
            break
        except (ValueError, TypeError) as exc:
            print_fn(f"  ! input tidak valid: {exc}\n")
            continue

        tasks.append(task)
        print_fn(f"  + task {task.id} ditambahkan\n")

    return remaining, tasks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Jalankan agentic AI scheduler Version C (LangGraph + tools).",
    )
    parser.add_argument(
        "json_file",
        nargs="?",
        help="file JSON berisi task; jika kosong, mode interaktif",
    )
    parser.add_argument(
        "--remaining",
        type=int,
        default=None,
        help=(
            "sisa waktu awal dalam menit; di mode interaktif menjadi nilai "
            f"default prompt (default: {INITIAL_REMAINING_MIN})"
        ),
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help=f"batas keputusan LLM (default: {MAX_STEPS})",
    )
    return parser


def print_trace(history: Sequence[dict[str, Any]]) -> None:
    print(
        f"{'step':>4}  {'tool':<14}  {'args':<24}  "
        f"{'remaining':>9}  result"
    )
    for entry in history:
        args = json.dumps(entry.get("args") or {}, ensure_ascii=False)
        print(
            f"{int(entry.get('step', 0)):>4}  "
            f"{entry.get('tool') or '-':<14}  "
            f"{args:<24}  "
            f"{int(entry.get('remaining_min', 0)):>9}  "
            f"{entry.get('result', '')}"
        )


def print_final_schedule(state: dict[str, Any]) -> None:
    """Print the resulting schedule in execution order."""
    tasks = state.get("tasks", [])
    by_id = {task["id"]: task for task in tasks}
    schedule = state.get("schedule", [])

    print("\n=== Jadwal akhir ===")
    if not schedule:
        print("(tidak ada task yang dijadwalkan)")
    else:
        header = (
            f"{'#':>2}  {'id':<8}  {'nama':<24}  {'priority':<8}  "
            f"{'durasi':>6}  {'mulai':>6}  {'selesai':>7}"
        )
        print(header)
        print("-" * len(header))
        elapsed = 0
        for index, task_id in enumerate(schedule, start=1):
            item = by_id[task_id]
            start = elapsed
            elapsed += item["duration_min"]
            name = (
                item["name"]
                if len(item["name"]) <= 24
                else item["name"][:21] + "..."
            )
            print(
                f"{index:>2}  {item['id']:<8}  {name:<24}  "
                f"{item['priority']:<8}  {item['duration_min']:>6}  "
                f"{start:>6}  {elapsed:>7}"
            )
        print("(mulai/selesai dalam menit, dihitung dari awal jadwal)")

    postponed = [item for item in tasks if item["status"] == POSTPONED]
    if postponed:
        print("\nDitunda (tidak masuk jadwal):")
        for item in postponed:
            print(
                f"  - {item['id']} ({item['name']}) - "
                f"{item['duration_min']} menit, due {item['due_in_days']} hari"
            )

    pending = [item for item in tasks if item["status"] == PENDING]
    if pending:
        print("\nMasih Pending:")
        for item in pending:
            print(
                f"  - {item['id']} ({item['name']}) - "
                f"{item['duration_min']} menit, due {item['due_in_days']} hari"
            )

    print(f"\nSisa waktu: {state.get('remaining_min', 0)} menit")
    statuses = ", ".join(
        f"{task['id']}={task['status']}" for task in tasks
    )
    print(f"Status task: {statuses}" if statuses else "Status task: -")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        if args.json_file:
            remaining, tasks = load_input(args.json_file)
            if args.remaining is not None:
                remaining = args.remaining
        else:
            default_remaining = (
                args.remaining
                if args.remaining is not None
                else INITIAL_REMAINING_MIN
            )
            remaining, tasks = read_interactive(default_remaining)
        if remaining < 0:
            raise ValueError("sisa waktu awal tidak boleh negatif")
        env = TaskEnvironment(remaining_min=remaining)
        for task in tasks:
            env.add_task(task)
    except (OSError, ValueError, TypeError) as exc:
        print(f"Gagal membaca input: {exc}")
        return 2

    if not tasks:
        print("Tidak ada task. Masukkan minimal satu task.")
        return 2

    _load_env_files()
    try:
        config = Config.from_env()
        llm = build_llm(config)
    except (ConfigError, RuntimeError) as exc:
        print(f"Configuration error: {exc}")
        return 2

    max_steps = args.max_steps if args.max_steps is not None else MAX_STEPS
    try:
        graph = build_graph(env, llm=llm, max_steps=max_steps)
    except ValueError as exc:
        print(f"Argumen tidak valid: {exc}")
        return 2

    result = execute_graph(
        graph,
        recursion_limit=max(40, 3 * max_steps + 10),
    )
    state = result["state"]

    print(f"\nSisa waktu awal: {remaining} menit")
    print("=== Hasil ===")
    print_trace(state.get("history", []))
    print_final_schedule(env.get_task_state())

    if not result.get("ok"):
        print(f"ERROR: {result.get('error', 'unknown error')}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
