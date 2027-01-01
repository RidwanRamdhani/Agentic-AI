# Version C — Agentic AI (LangGraph): Task Scheduling Assistant

Agent **dengan LLM sebagai pengambil keputusan** di dalam loop
`Observe → Decide → Act`. LLM memilih satu tool call per langkah
(`schedule_task` atau `postpone_task`); environment yang memvalidasi dan
mengeksekusi aksi. LangGraph hanya mengatur loop, routing, dan batas langkah.

## Arsitektur

```text
START → observe → decide (LLM) → act ──(ada Pending)──→ observe
                  │
                  └──(tidak ada Pending)──→ END
                                       │
                                       └──(step = max_steps)──→ END
```

| Komponen | File | Tanggung jawab |
|---|---|---|
| Environment | `environment.py` | state task, sisa waktu, jadwal, validasi tool, snapshot |
| Graph + LLM | `agentic_ai/agentic_app.py` | `observe`/`decide`/`act`, tools, retry API, skenario |
| Konfigurasi | `agentic_ai/agentic_app.py` | `Config`, pembacaan `.env`, parameter model |
| CLI | `cli.py` | input task interaktif atau dari JSON |
| Demo | `main.py` | menjalankan skenario 9.1 dan 9.2 |
| Test | `tests/` | unit + graph + CLI tanpa network |
| Dokumentasi lengkap | `agentic_ai/README.md` | kontrak tools, skenario, kegagalan, detail desain |

`TaskEnvironment` di-inject lewat closure, **tidak** disimpan di graph state.
Graph state hanya berisi `snapshot`, `last_result`, `tool_call`, `step`, dan
`history`.

## Komponen utama

- **Observe** — mengambil snapshot environment (`get_task_state()`); jika tidak
  ada task `Pending`, graph langsung selesai.
- **Decide** — mengirim system prompt, snapshot, dan hasil aksi sebelumnya ke
  LLM; LLM memilih tepat satu tool call. Jika LLM tidak memanggil tool atau
  mengirim lebih dari satu tool call, hanya yang pertama dipakai / dicatat
  sebagai error.
- **Act** — menjalankan tool pada environment, mencatat hasil (termasuk pesan
  error), memperbarui snapshot dan `step`.

Tools yang tersedia untuk LLM:

| Tool | Efek | Ditolak jika |
|---|---|---|
| `schedule_task(task_id)` | menandai task `Scheduled`, mengurangi `remaining_min` | id tidak ada, task bukan `Pending`, durasi > sisa waktu |
| `postpone_task(task_id)` | menandai task `Postponed` | id tidak ada, task bukan `Pending` |

Task tidak pernah dipecah: seluruh durasi dipotong atau aksi ditolak. Jadwal
akhir selalu diambil dari environment, bukan dari teks LLM.

## Instalasi

Prasyarat: Python 3.10+; dikembangkan dan diuji dengan Python 3.12,
`langgraph==1.3.0`, dan `langchain-openai`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Alternatif dengan `pyproject.toml`:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

Jika PowerShell menolak aktivasi venv, gunakan executable-nya langsung seperti
contoh di bawah, atau jalankan:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## Konfigurasi

Salin template lalu isi API key:

```powershell
Copy-Item agentic_ai\.env.example agentic_ai\.env
```

```dotenv
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_MODEL=google/gemma-4-26b-a4b-it:free
LLM_API_KEY=isi-api-key-di-sini
```

Program membaca `.env` di `agentic_ai/` (diprioritaskan) dan di root proyek.
Environment variable yang sudah di-set tetap menang.

| Variable | Default | Catatan |
|---|---|---|
| `LLM_BASE_URL` | `https://openrouter.ai/api/v1` | Endpoint kompatibel OpenAI |
| `LLM_MODEL` | `google/gemma-4-26b-a4b-it:free` | Samakan dengan Version B saat membandingkan |
| `LLM_API_KEY` | — | Wajib untuk OpenRouter; untuk Ollama lokal boleh nilai apa pun |
| `LLM_MAX_TOKENS` | `800` | Naikkan untuk model reasoning; samakan dengan B |
| `LLM_TEMPERATURE` | `0.2` | Samakan dengan B |
| `LLM_TOP_P` | `0.95` | Samakan dengan B |
| `LLM_TIMEOUT_S` | `60` | Timeout per attempt |
| `LLM_SEED` | kosong | Opsional; tidak menjamin deterministik |

Contoh untuk Ollama lokal (tanpa vendor, untuk sanity check):

```dotenv
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=qwen3:8b
LLM_API_KEY=ollama
```

Hasil OpenRouter dan Ollama **jangan dicampur** dalam satu tabel perbandingan.
Model harus mendukung tool calling. Catatan privasi: model free dapat menyimpan
prompt untuk logging atau pelatihan; gunakan data task sintetis.

## Cara menjalankan

### 1. Input dari file JSON

```powershell
.\.venv\Scripts\python.exe cli.py contoh_tasks.json
.\.venv\Scripts\python.exe cli.py tasks.json --remaining 240
.\.venv\Scripts\python.exe cli.py tasks.json --max-steps 20
```

Bentuk file yang diterima:

```json
{
  "remaining_min": 180,
  "tasks": [
    {
      "id": "A",
      "name": "Laporan mingguan",
      "priority": "High",
      "due_in_days": 1,
      "duration_min": 120
    },
    {
      "id": "B",
      "name": "Review kode",
      "priority": "Medium",
      "due_in_days": 3,
      "duration_min": 60
    }
  ]
}
```

File juga boleh hanya berisi list task; `remaining_min` otomatis 180:

```json
[
  {
    "id": "A",
    "priority": "High",
    "due_in_days": 1,
    "duration_min": 120
  }
]
```

Field yang dikenali:

| Field | Wajib | Arti |
|---|---|---|
| `id` | ya | id unik task, dipakai di trace |
| `name` | tidak | nama task; default = `id` |
| `priority` | tidak | `High`, `Medium`, atau `Low`; default `Medium` |
| `due_in_days` | ya | tenggat dalam hari, `>= 0` |
| `duration_min` | ya | durasi dalam menit, `> 0` |
| `status` | tidak | `Pending`, `Scheduled`, atau `Postponed`; default `Pending` |

`remaining_min` adalah sisa waktu untuk task `Pending`. Jika memasukkan task
berstatus `Scheduled` dari JSON, sesuaikan `remaining_min` secara manual.

Contoh siap pakai ada di `contoh_tasks.json`:

```powershell
.\.venv\Scripts\python.exe cli.py contoh_tasks.json
```

### 2. Mode interaktif

```powershell
.\.venv\Scripts\python.exe cli.py
```

CLI menanyakan **sisa waktu awal** dulu (Enter = default 180 menit; input tidak
valid ditanya ulang), lalu satu task per satu:

```text
Sisa waktu awal dalam menit (180): 240

Masukkan task satu per satu. ID kosong = selesai.

ID task (kosong=selesai): A
Nama task: Laporan mingguan
Priority [High/Medium/Low] (Medium): High
Due in days (0): 1
Duration (minutes): 120
  + task A ditambahkan

ID task (kosong=selesai):
```

Flag `--remaining` di mode interaktif hanya mengubah angka default di prompt.

Setelah input selesai, agent langsung berjalan dan menampilkan trace aksi,
jadwal akhir, task yang ditunda, sisa waktu, dan status setiap task.

### 3. Skenario demo 9.1 dan 9.2

```powershell
.\.venv\Scripts\python.exe -m agentic_ai.agentic_app
# atau
.\.venv\Scripts\python.exe main.py
```

Program menjalankan dua skenario bawaan:

- **9.1 Dasar (180 menit)** — A `High` 1 hari 120 menit, B `Medium` 3 hari
  60 menit, C `Low` 7 hari 30 menit.
- **9.2 Perubahan environment** — setelah siklus pertama, test script
  menambahkan task D (`High`, 1 hari, 60 menit) lewat `env.add_task()`.

Karena keputusan diambil LLM, urutan aktual bisa berbeda; catat apa adanya.

### 4. Dari kode Python

```python
from agentic_ai.agentic_app import build_graph, build_llm, execute_graph
from environment import Task, TaskEnvironment

env = TaskEnvironment(
    remaining_min=180,
    tasks=[
        Task("A", "Laporan mingguan", "High", 1, 120),
        Task("B", "Review kode", "Medium", 3, 60),
        Task("C", "Rapikan dokumentasi", "Low", 7, 30),
    ],
)

graph = build_graph(env, llm=build_llm())
result = execute_graph(graph)
print(env.get_task_state())
```

Untuk test tanpa network, inject objek LLM palsu ke `build_graph(env, llm=...)`.

## Skenario dan ekspektasi

### 9.1 Dasar (180 menit)

| Task | Priority | Due | Durasi | Status yang diharapkan |
|---|---|---|---|---|
| A | High | 1 hari | 120 | Scheduled |
| B | Medium | 3 hari | 60 | Scheduled |
| C | Low | 7 hari | 30 | Postponed |

### 9.2 Setelah D masuk

| Task | Priority | Due | Durasi | Status yang diharapkan |
|---|---|---|---|---|
| A | High | 1 hari | 120 | Scheduled |
| D | High | 1 hari | 60 | Scheduled |
| B | Medium | 3 hari | 60 | Postponed |
| C | Low | 7 hari | 30 | Postponed |

Mekanisme injeksi: test script memanggil `env.add_task(Task("D", ...))`
setelah siklus pertama selesai (`execute_graph` dengan callback `on_state`).
Task D terbaca oleh node `observe` pada siklus berikutnya.

## Batas loop dan penanganan kegagalan

| Kondisi | Penanganan |
|---|---|
| Task tidak muat dijadwalkan | Ditolak, pesan error dikirim ke LLM, state tidak berubah |
| Id task tidak ada | Ditolak, pesan error dikirim ke LLM |
| Task bukan `Pending` | Ditolak, pesan error dikirim ke LLM |
| LLM tidak memanggil tool | Dicatat sebagai error di `act`, loop berlanjut |
| LLM mengirim > 1 tool call | Hanya tool call pertama yang dijalankan |
| Berputar terus | Berhenti di `MAX_STEPS` (default 10; bisa diubah lewat `--max-steps`) |
| Rate limit / error API sementara | Retry dengan exponential backoff maksimal 3 retry (1s, 2s, 4s), lalu berhenti |
| Error API non-retryable | Langsung berhenti dengan pesan error |

`recursion_limit` LangGraph di-set eksplisit (default 40; di CLI dihitung dari
`max_steps`), karena default LangGraph (25) tidak cukup untuk 10 siklus × 3 node.

Yang **tidak** ditangani: keputusan yang valid tetapi buruk, misalnya
menjadwalkan task `Low` sebelum `High` atau menunda task yang masih muat.
Semua batasan hard constraint ditegakkan environment, bukan prompt.

## Log yang dicatat

Setiap langkah `act` dicatat ke logger dan ke `history` di graph state:

- nomor langkah (`step`),
- alasan singkat dari LLM (jika ada),
- tool yang dipilih dan argumennya,
- hasil tool (sukses atau pesan error),
- sisa waktu setelah aksi.

CLI menampilkan `history` sebagai tabel trace, lalu jadwal akhir, task yang
ditunda, dan status setiap task.

## Menjalankan test

Test tidak memanggil API asli.

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Cakupan test:

- environment: schedule/postpone, task pas, task tidak muat tanpa mutasi,
  id tidak ada, task non-Pending, duplikat, validasi field, snapshot copy;
- graph: skenario 9.1 dan 9.2 dengan LLM palsu, tidak memanggil tool, tool
  tidak dikenal, argumen salah, batas `max_steps`, penolakan environment
  dikirim balik ke LLM;
- retry: retry error transient, berhenti setelah batas, tidak retry error
  non-retryable;
- konfigurasi: default, override env, fallback Ollama lokal, error validasi;
- CLI: input JSON valid/tidak valid, duplikat, mode interaktif, `--remaining`,
  `--max-steps`, config error, dan task kosong.

## Batasan

- Kualitas keputusan tetap bergantung pada LLM; prompt tidak berisi rumus skor
  agar keputusan berasal dari penalaran LLM.
- Task `Scheduled` tidak bisa dibatalkan (tidak ada preemption).
- `Postponed` bersifat terminal; tidak ada retry.
- Tidak ada multi-resource dan tidak bergantung pada waktu dinding.
- `add_task` tidak boleh dipanggil di tengah siklus kecuali lewat test harness
  `execute_graph(..., on_state=...)` yang sudah disepakati.
- Hasil Ollama harus dipisahkan dari hasil OpenRouter.

## Struktur proyek

```text
Agentic AI/
  README.md              # dokumen ini
  cli.py                 # input task interaktif atau dari JSON
  main.py                # demo skenario 9.1 dan 9.2
  environment.py         # Task, TaskEnvironment, validasi aksi
  contoh_tasks.json
  requirements.txt
  pyproject.toml
  .gitignore
  agentic_ai/
    __init__.py
    agentic_app.py       # Config, graph, tools, retry, skenario
    README.md            # detail kontrak, skenario, dan kegagalan
    .env.example
  tests/
    test_environment.py
    test_agentic_app.py
    test_cli.py
  docs/
    desain_C_agentic_ai.txt
```

## Dokumen terkait

- `agentic_ai/README.md` — detail graph, kontrak tool, skenario, dan
  penanganan kegagalan.
- `docs/desain_C_agentic_ai.txt` — dokumen desain awal Version C.
