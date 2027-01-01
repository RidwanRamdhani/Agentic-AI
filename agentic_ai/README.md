# Version C — Agentic AI (LangGraph) Reference

Dokumen ini melengkapi `README.md` di root proyek: kontrak graph, tools,
state, prompt, skenario, dan penanganan kegagalan untuk Version C.

## 1. Ringkasan

LLM menjadi pengambil keputusan dalam loop `Observe → Decide → Act` yang
dibangun sebagai graph LangGraph. LLM hanya boleh mengubah environment lewat
dua tools: `schedule_task(task_id)` dan `postpone_task(task_id)`. Semua
constraint ditegakkan di `TaskEnvironment`, bukan di prompt.

Alur:

```text
START → observe → decide (LLM) → act ──(ada Pending)──→ observe
                  │
                  └──(tidak ada Pending)──→ END
                                       │
                                       └──(step = max_steps)──→ END
```

## 2. Environment (`environment.py`)

- `Task`: `id`, `name`, `priority` (`High`/`Medium`/`Low`), `due_in_days >= 0`,
  `duration_min > 0`, `status` (`Pending`/`Scheduled`/`Postponed`).
- `TaskEnvironment`: `remaining_min` (default 180), `tasks`, `schedule`.
- `add_task(task)` — dipakai setup awal dan test script untuk injeksi task
  (skenario 9.2). LLM tidak punya akses ke method ini.
- `get_task_state()` — snapshot JSON-serializable (dict baru setiap panggilan).
- `schedule_task(task_id)` / `postpone_task(task_id)` — mengembalikan string
  `OK: ...` atau `ERROR: ...`; saat error, state tidak berubah.
- Task tidak pernah dipecah; jika durasi melebihi sisa waktu, aksi ditolak.

## 3. Graph state

`AgentState`:

| Field | Isi |
|---|---|
| `snapshot` | snapshot environment terakhir |
| `last_result` | hasil tool / pesan error dari aksi sebelumnya |
| `tool_call` | `{name, args, reason}` pilihan LLM pada langkah ini |
| `step` | jumlah keputusan LLM yang sudah dieksekusi (bertambah di `act`) |
| `history` | daftar entri `{step, reason, tool, args, result, remaining_min}` |

`TaskEnvironment` di-inject lewat closure dan tidak pernah masuk graph state.

## 4. Node

- **observe** — `snapshot = env.get_task_state()`. Jika tidak ada task
  `Pending`, edge langsung ke `END`.
- **decide** — mengirim `SystemMessage` + `HumanMessage` berisi snapshot JSON
  dan hasil aksi sebelumnya. Mengambil tepat satu tool call dari respons LLM.
  Jika tidak ada tool call, `act` akan mencatat error dan loop berlanjut. Jika
  > 1 tool call, hanya yang pertama dijalankan dan logger memberi peringatan.
- **act** — menjalankan tool, menangkap exception argumen, memperbarui
  `snapshot`, `last_result`, `step`, dan `history`. Setelah `act`, edge membaca
  snapshot hasil refresh: selesai jika tidak ada `Pending` atau `step >= max_steps`.

## 5. Tools

| Tool | Efek | Ditolak jika |
|---|---|---|
| `schedule_task(task_id)` | status → `Scheduled`, `remaining_min -= duration_min`, id masuk `schedule` | id tidak ada, status bukan `Pending`, durasi > `remaining_min` |
| `postpone_task(task_id)` | status → `Postponed` | id tidak ada, status bukan `Pending` |

Tidak ada aksi `Finish`; loop berhenti otomatis lewat edge saat tidak ada task
`Pending`.

## 6. Konfigurasi dan model

Endpoint apa pun yang kompatibel dengan OpenAI, diatur lewat environment
variable (bisa juga lewat `agentic_ai/.env` atau `.env` di root):

| Variable | Default | Keterangan |
|---|---|---|
| `LLM_BASE_URL` | `https://openrouter.ai/api/v1` | OpenRouter default |
| `LLM_MODEL` | `google/gemma-4-26b-a4b-it:free` | Harus mendukung tool calling |
| `LLM_API_KEY` | — | Wajib untuk remote; fallback `"ollama"` untuk URL lokal |
| `LLM_TEMPERATURE` | `0.2` | Rentang 0.0–2.0 |
| `LLM_TOP_P` | `0.95` | Rentang (0.0, 1.0] |
| `LLM_MAX_TOKENS` | `800` | Harus > 0 |
| `LLM_TIMEOUT_S` | `60` | Timeout per request |
| `LLM_SEED` | kosong | Opsional; tidak menjamin deterministik |

`Config.from_env()` memvalidasi nilai dan tidak pernah menampilkan API key di
`repr`. `build_llm(config)` membuat `ChatOpenAI` dengan `max_retries=0`; retry
ditangani manual. Client di-`bind_tools([schedule_task, postpone_task])`.
LangSmith tidak dipakai.

## 7. System prompt

```text
You are a task scheduling agent. Your goal is to process every pending task.
You receive the current state. Task status is Pending, Scheduled, or Postponed;
act only on Pending tasks. Choose exactly one action by calling one tool.
Consider priority, deadline and remaining time. Do not split tasks. Postpone
tasks that do not fit. Give a short reason for the action.
```

System prompt sengaja tidak berisi rumus skor, agar keputusan berasal dari
penalaran LLM.

## 8. Skenario uji

### 9.1 Dasar (180 menit)

| Task | Priority | Due | Durasi | Status diharapkan |
|---|---|---|---|---|
| A | High | 1 hari | 120 | Scheduled |
| B | Medium | 3 hari | 60 | Scheduled |
| C | Low | 7 hari | 30 | Postponed |

Urutan yang diharapkan: `schedule A → schedule B → postpone C`.

### 9.2 Perubahan environment

Setelah A dijadwalkan, masuk D: `High`, 1 hari, 60 menit. Test script
memanggil `env.add_task(Task("D", ...))` setelah siklus pertama selesai
(`execute_graph(..., on_state=...)`), sehingga skenario reproducible. Task D
terbaca oleh `observe` pada siklus berikutnya.

Urutan yang diharapkan: `schedule A → schedule D → postpone B → postpone C`.

Urutan aktual bisa berbeda karena ditentukan LLM. Catat apa adanya.

## 9. Retry dan error

| Kegagalan | Penanganan |
|---|---|
| Task tidak muat dijadwalkan | Ditolak; error dikirim ke LLM |
| Id task tidak ada | Ditolak; error dikirim ke LLM |
| Task bukan `Pending` | Ditolak; error dikirim ke LLM |
| LLM tidak memanggil tool | Dicatat sebagai error; loop berlanjut |
| Berputar terus | Berhenti di `MAX_STEPS` (default 10) |
| Rate limit / error API sementara | Retry exponential backoff maksimal 3 retry (1s, 2s, 4s), lalu `LLMAPIError` |
| Error API non-retryable | Langsung berhenti |

Yang tidak tertangani: keputusan valid tetapi buruk (misalnya menunda task yang
masih muat). Jadwal akhir selalu diambil dari environment, bukan teks LLM.

## 10. Test

Test tidak memanggil API asli; LLM palsu di-inject ke `build_graph`.
Cakupan: environment, graph (termasuk skenario 9.1/9.2, no-tool-call, unknown
tool, argumen salah, `max_steps`), retry, konfigurasi, dan CLI. Jalankan dari
root folder `Agentic AI/`:

```powershell
.\.venv\Scripts\python.exe -m pytest
```
