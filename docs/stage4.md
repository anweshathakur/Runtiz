# Stage 4 — Workload Management (Detailed Walkthrough)

This document explains everything completed during **Stage 4** of **Runtiz** (Stages 4.1 through 4.6): every file created or modified, the exact design decisions behind request queuing, multithreaded workers, FIFO/priority scheduling, and `WorkloadManager`, plus a full breakdown of all **27 Stage 4 tests** (**50/50 total passing** across Stages 2–4).

> **Status:** Stage 4 complete (`Register → Load → Submit → Queue → WorkerPool → Predict → Unload`).

---

## 1. Objective of Stage 4

In Stage 3, Runtiz executed one synchronous prediction at a time (`registry.predict(model_id, inputs)`). Stage 4 introduces **workload management** so Runtiz can:

1. Represent each incoming prediction as a stateful `InferenceRequest` object with a unique ID, timestamp, priority, status, result, and error.
2. Buffer requests in a thread-safe `RequestQueue` supporting both **FIFO** and **Priority** scheduling policies.
3. Execute queued requests concurrently across a configurable pool of background worker threads (`Worker` and `WorkerPool`) without crashing the pool when individual requests fail.
4. Coordinate configuration, queueing, submission, and worker lifecycle behind a single internal facade: `WorkloadManager`.

```mermaid
flowchart LR
    Caller["Caller / Future Public API"] --> Manager["WorkloadManager"]
    Manager --> Queue["RequestQueue (FIFO / Priority)"]
    Manager --> Pool["WorkerPool (1..N Workers)"]
    Pool --> W1["Worker Thread 1"]
    Pool --> W2["Worker Thread 2"]
    Pool --> WN["Worker Thread N"]
    Queue --> W1
    Queue --> W2
    Queue --> WN
    W1 --> Registry["ModelRegistry.predict()"]
    W2 --> Registry
    WN --> Registry
    W1 --> Handle["InferenceRequest (status / result / error)"]
    W2 --> Handle
    WN --> Handle
```

---

## 2. Directory Structure (`runtiz/workload/` & Stage 4 Tests)

```text
Runtiz/
├── runtiz/
│   └── workload/
│       ├── __init__.py       # Public workload package facade (__all__)
│       ├── request.py        # 4.1 — RequestStatus & InferenceRequest
│       ├── queue.py          # 4.2, 4.4, 4.5 — SchedulingPolicy & RequestQueue (FIFO / Priority)
│       ├── worker.py         # 4.3 — Threaded Worker (process, start, stop, join, run)
│       ├── worker_pool.py    # 4.3 — WorkerPool managing N Workers
│       └── manager.py        # 4.6 — WorkloadManager internal coordinator
└── tests/
    ├── test_scheduler.py     # FIFO & Priority scheduling tests (6 tests)
    ├── test_workers.py       # WorkerPool unit, FIFO & concurrency integration tests (7 tests)
    └── workload/
        ├── __init__.py
        └── test_manager.py   # WorkloadManager config, policy, submit & e2e tests (14 tests)
```

---

## 3. Request Lifecycle State Machine

```mermaid
stateDiagram-v2
    [*] --> PENDING: WorkloadManager.submit() creates & enqueues InferenceRequest
    PENDING --> RUNNING: Worker.process() begins execution
    RUNNING --> COMPLETED: ModelRegistry.predict() succeeds (result stored)
    RUNNING --> FAILED: Exception raised (error recorded; worker stays alive)
```

---

## 4. File-by-File Breakdown

### 4.1 `runtiz/workload/request.py` — `RequestStatus` & `InferenceRequest`

Represents an individual inference request traveling through the queue and worker pool.

| Field | Type | Default | Purpose |
| --- | --- | --- | --- |
| `model_id` | `str` | *(required)* | Identifies which registered model in `ModelRegistry` to execute |
| `inputs` | `Any` | *(required)* | Raw input payload passed directly to the model |
| `priority` | `int` | `0` | Scheduling priority (higher numeric values run first under `PRIORITY`) |
| `request_id` | `str` | `uuid.uuid4()` | Globally unique identifier generated per request via `default_factory` |
| `submitted_at` | `float` | `time.time()` | Submission timestamp (Unix epoch seconds) via `default_factory` |
| `status` | `RequestStatus` | `PENDING` | Current lifecycle state (`PENDING`, `RUNNING`, `COMPLETED`, `FAILED`) |
| `result` | `Any` | `None` | Raw prediction output once `COMPLETED` |
| `error` | `str \| None` | `None` | Error string if execution fails (`FAILED`) |

**Lifecycle transition methods:**
- `mark_running()` — transitions to `RUNNING` and clears any previous `error`.
- `mark_completed(result)` — stores `result`, sets `status = COMPLETED`, clears `error`.
- `mark_failed(error)` — sets `result = None`, `status = FAILED`, records `error`.

**Why these design choices?**
- **`field(default_factory=...)`**: Evaluates `str(uuid.uuid4())` and `time.time()` fresh for every instance rather than once at class definition time.
- **`model_id` instead of a model object**: Keeps requests decoupled from in-memory model references so `ModelRegistry` validates model state (`LOADED` vs unloaded/missing) at execution time.
- **Explicit `result` and `error` fields**: Because submission is asynchronous relative to execution, the returned `InferenceRequest` acts as the initial handle for callers to inspect completion state, output, or failure details.

---

### 4.2 / 4.4 / 4.5 `runtiz/workload/queue.py` — `SchedulingPolicy` & `RequestQueue`

Unifies **FIFO** and **Priority** scheduling behind one thread-safe queue abstraction:

```python
class SchedulingPolicy(Enum):
    FIFO = "fifo"
    PRIORITY = "priority"
```

| Method | Behavior |
| --- | --- |
| `__init__(policy=SchedulingPolicy.FIFO)` | Validates `policy` is a `SchedulingPolicy`; allocates `queue.Queue` for `FIFO` or `queue.PriorityQueue` for `PRIORITY`. |
| `submit(request)` | Under `FIFO`: puts `request` directly. Under `PRIORITY`: assigns a thread-safe monotonic `sequence_number` and puts `(-request.priority, sequence_number, request)`. |
| `get(timeout=None)` | Blocks until an item is available (or raises `queue.Empty` after `timeout`). Under `PRIORITY`, unpacks and returns `request`. |
| `empty()` | Returns `True` if the underlying queue has no items. |
| `size()` | Returns the approximate queue length (`qsize()`, approximate under concurrent threads). |

**Why the `(-priority, sequence_number, request)` tuple?**
1. **Higher priority first**: Python's `PriorityQueue` is a min-heap (smallest key dequeued first). Negating `request.priority` turns higher numbers (`5`) into smaller keys (`-5`), so `A(1), B(5), C(2), D(5)` dequeues in exact **`B → D → C → A`** order.
2. **FIFO tie-breaking**: When two requests share the same priority (`B` and `D`, both `-5`), the smaller `sequence_number` wins, preserving original submission order.
3. **Avoids comparing `InferenceRequest` objects**: Because `sequence_number` (generated by `itertools.count()` guarded by a `threading.Lock`) is strictly unique, Python never falls through to comparing two `InferenceRequest` instances (which do not define `<`).
4. **Backward compatibility**: Defaulting `policy=SchedulingPolicy.FIFO` lets existing callers use `RequestQueue()` unchanged while opting into priority scheduling whenever needed.

---

### 4.3 `runtiz/workload/worker.py` — `Worker`

Independent execution unit that pulls requests from `RequestQueue` and runs them via `ModelRegistry`.

| Method | Responsibility |
| --- | --- |
| `__init__(queue, registry)` | Injects `RequestQueue` and `ModelRegistry`; initializes `_stop_event = Event()` and `_thread: Thread \| None = None`. |
| `process(request)` | Marks `RUNNING`, calls `self.registry.predict(request.model_id, request.inputs)`, and marks `COMPLETED` or `FAILED`. |
| `start()` | Guards against starting a duplicate thread if already alive, clears `_stop_event`, and launches `Thread(target=self.run)`. |
| `stop()` | Sets `_stop_event` to signal the worker loop to exit cleanly. |
| `join(timeout=None)` | Waits for `_thread` to terminate if started. |
| `run()` | Continuously polls `self.queue.get(timeout=0.5)`, ignores `queue.Empty` to re-check `_stop_event`, and processes each dequeued request. |

**Key design subtleties:**
- **Dependency injection**: `Worker` never constructs queues or loads models—it only depends on `RequestQueue` and `ModelRegistry`.
- **Error isolation (`except Exception`)**: Bad inputs or unloaded models record their error on the failing request without crashing the worker thread, while `BaseException` (`KeyboardInterrupt`, `SystemExit`) is never swallowed.
- **Polling with `timeout=0.5`**: Prevents both 100% CPU busy-waiting and indefinite blocking on `queue.get()` when `stop()` is called on an idle queue. Because `_stop_event` is checked between requests, any in-flight `process(request)` completes before the thread exits.
- **Idempotent `start()`**: Checking `self._thread is not None and self._thread.is_alive()` prevents accidentally spawning duplicate threads for the same `Worker` instance.

---

### 4.3 `runtiz/workload/worker_pool.py` — `WorkerPool`

Manages a fixed pool of `Worker` instances sharing one `RequestQueue` and one `ModelRegistry`:

- Validates `num_workers >= 1` (`ValueError` otherwise).
- Builds `self.workers = [Worker(queue=queue, registry=registry) for _ in range(num_workers)]`.
- Delegates `start()`, `stop()`, and `join(timeout=None)` across every worker in `self.workers`.
- Does **not** execute inference directly—execution remains solely `Worker`'s responsibility.

---

### 4.6 `runtiz/workload/manager.py` — `WorkloadManager`

Single internal coordinator tying configuration, scheduling policy, queue, and worker pool together.

```python
manager = WorkloadManager(
    registry=registry,
    num_workers="auto",
    policy=SchedulingPolicy.FIFO,
)
manager.start()
request = manager.submit(model_id="sentiment", inputs=data, priority=0)
# Workers process in the background; caller inspects request.status / result / error
manager.stop()
manager.join()
```

**Key design decisions:**
- **Explicit configuration boundary**: Validates both `policy` (`isinstance(policy, SchedulingPolicy)`) and `num_workers` directly inside `WorkloadManager`.
- **Boolean rejection in `_resolve_num_workers`**: Because `bool` is a subclass of `int` in Python (`isinstance(True, int) == True`), booleans are explicitly rejected first so `True` is never silently treated as `1` worker.
- **Conservative `"auto"` default**: Resolves via `max(1, min(os.cpu_count() or 1, 4))` (`DEFAULT_MAX_AUTO_WORKERS = 4`), falling back safely to `1` if `os.cpu_count()` returns `None`.
- **Encapsulated internals**: `_queue` and `_pool` are internal attributes; callers interact only through `start()`, `stop()`, `join()`, and `submit()`.
- **Non-blocking `submit()`**: Creates an `InferenceRequest`, enqueues it, and returns the request handle immediately without executing inference on the calling thread.

---

### 4.7 `runtiz/workload/__init__.py`

Cleanly re-exports `InferenceRequest`, `RequestQueue`, `RequestStatus`, `SchedulingPolicy`, `Worker`, `WorkerPool`, and `WorkloadManager` via `__all__`.

---

## 5. Stage 4 Test Coverage (27 New Tests)

### `tests/test_scheduler.py` (6 tests)
| Test | What it verifies |
| --- | --- |
| `test_request_queue_retrieves_requests_in_fifo_order` | Default `RequestQueue()` retrieves `A, B, C, D` in strict FIFO order and updates `size()`/`empty()`. |
| `test_request_queue_fifo_ignores_priority` | Under `SchedulingPolicy.FIFO`, `A(1), B(5), C(2), D(5)` still dequeues `A, B, C, D`. |
| `test_request_queue_priority_orders_highest_first_with_fifo_tie_breaking` | Under `SchedulingPolicy.PRIORITY`, `A(1), B(5), C(2), D(5)` dequeues **`B → D → C → A`**. |
| `test_request_queue_priority_handles_negative_and_zero_priorities` | Correctly orders positive, zero (with FIFO tie-break), and negative priorities. |
| `test_request_queue_rejects_invalid_policy` | Rejects non-`SchedulingPolicy` values with `ValueError`. |
| `test_worker_pool_executes_priority_queue_in_priority_order` | Single-worker `WorkerPool` + priority queue executes `B → D → C → A` end-to-end. |

### `tests/test_workers.py` (7 tests)
| Test | What it verifies |
| --- | --- |
| `test_worker_pool_creates_expected_number_of_workers` | `WorkerPool(3, ...)` creates 3 distinct `Worker` objects sharing the same queue and registry. |
| `test_worker_pool_rejects_non_positive_worker_count` | `num_workers=0` raises `ValueError`. |
| `test_worker_pool_start_launches_all_workers` | `start()` spawns a live background thread per worker. |
| `test_worker_pool_stop_signals_all_workers` | `stop()` sets `_stop_event` on every worker. |
| `test_worker_pool_join_waits_for_all_workers_to_finish` | `join()` blocks until all worker threads terminate cleanly. |
| `test_worker_pool_fifo_ordering_with_single_worker` | Single-worker pool processes queued requests in exact FIFO order. |
| `test_worker_pool_integration_concurrent_execution_and_error_isolation` | Uses a 3-party `threading.Barrier` to deterministically prove 3 workers run in parallel while isolating a failing request (`FAILED`) without stopping healthy requests (`COMPLETED`). |

### `tests/workload/test_manager.py` (14 tests)
| Test | What it verifies |
| --- | --- |
| `test_auto_worker_count_resolution_caps_at_four` | Monkeypatches `os.cpu_count()`: `16 → 4`, `2 → 2`, `None → 1`. |
| `test_explicit_worker_count` | Explicit `num_workers=3` creates a 3-worker pool. |
| `test_invalid_num_workers_rejected` (7 parametrized cases) | Rejects `0`, `-2`, `True`, `False`, `"fast"`, `2.5`, and `None` with `ValueError`. |
| `test_invalid_scheduling_policy_rejected` | Rejects raw string `"fifo"` with `ValueError`. |
| `test_scheduling_policy_configuration_and_priority_execution` | Configures `SchedulingPolicy.PRIORITY` and executes `B → D → C → A` through `WorkloadManager`. |
| `test_submit_enqueues_without_executing_synchronously` | Confirms `submit()` returns a `PENDING` `InferenceRequest` immediately and increments queue size without invoking the adapter. |
| `test_end_to_end_inference_through_workload_manager` | Runs 6 concurrent requests end-to-end through `start() → submit() → stop() → join()`. |
| `test_failed_inference_reflected_in_request_status` | Verifies both adapter `InferenceError` and unknown `model_id` mark requests `FAILED` with populated `error`, while concurrent valid requests still complete. |

---

## 6. Verification

Ran the full test suite in `.venv` (`Python 3.12.16`):

```powershell
.venv\Scripts\python.exe -m pytest -v
```

Observed output:

```text
50 passed, 6 warnings in 36.09s
- tests/registry/test_inference.py  (8 passed)
- tests/test_registry.py            (15 passed)
- tests/test_scheduler.py           (6 passed)
- tests/test_workers.py             (7 passed)
- tests/workload/test_manager.py    (14 passed)
```

---

## 7. Architectural Notes for Upcoming Stages

- **Request validation**: Validate `priority` as a non-boolean `int` and validate `model_id` inside `submit()` / `InferenceRequest` before exposing the public API.
- **Graceful shutdown draining**: Currently, `stop()` signals workers to exit after their active request, which can leave still-queued `PENDING` items unprocessed. Adding an explicit drain option (or documenting immediate-stop vs drain-stop behavior) will be important before production readiness.
- **Result retrieval (`Future`)**: Replace status polling (`request.status`) with `concurrent.futures.Future`-style handles so callers can block or await results cleanly.
- **Metrics & observability (Stage 5)**: Add `completed_at` / `started_at` timestamps on `InferenceRequest` to measure queue wait time, inference latency, and throughput.
- **Concurrent model lifecycle safety**: Add locking / in-flight request tracking in `ModelRegistry` so `unload()` cannot release a model while a worker thread is actively predicting on it.

---

## 8. Stage 4 Completion Checklist

- [x] **4.1** Implemented `RequestStatus` and `InferenceRequest` (`runtiz/workload/request.py`)
- [x] **4.2** Implemented thread-safe FIFO `RequestQueue` (`runtiz/workload/queue.py`)
- [x] **4.3** Implemented threaded `Worker` (`runtiz/workload/worker.py`) and `WorkerPool` (`runtiz/workload/worker_pool.py`) with unit & concurrent integration tests (`tests/test_workers.py`)
- [x] **4.4** Verified FIFO scheduling explicitly (`tests/test_scheduler.py`)
- [x] **4.5** Implemented configurable `SchedulingPolicy` (`FIFO` / `PRIORITY`) with tie-breaking (`runtiz/workload/queue.py`, `tests/test_scheduler.py`)
- [x] **4.6** Implemented `WorkloadManager` (`runtiz/workload/manager.py`) and full test coverage (`tests/workload/test_manager.py`)
- [x] Verified full regression suite across Stages 2–4 (**50/50 tests passing**)
