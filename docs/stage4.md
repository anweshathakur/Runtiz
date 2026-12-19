# Stage 4 — Workload Management (Walkthrough — In Progress)

This document tracks everything completed so far in **Stage 4** of **Runtiz** (up through the continuous `Worker` loop), explaining each file, design decision, and what comes next (multithreading, `WorkerPool`, priority scheduling, and tests).

> **Current Status:** Stages **4.1** and **4.2** are complete; **4.3** is in progress (worker execution & stoppable polling loop implemented; `Thread` integration & `WorkerPool` are next).

---

## 1. Objective of Stage 4

In Stage 3, Runtiz executed one synchronous prediction at a time (`registry.predict(model_id, inputs)`). Stage 4 introduces **workload management** so Runtiz can accept many incoming inference requests, buffer them in a queue, schedule them (FIFO first, then priority), and execute them concurrently across multiple workers.

```mermaid
flowchart LR
    Callers["Incoming Requests"] --> Queue["RequestQueue (FIFO / Priority)"]
    Queue --> W1["Worker 1"]
    Queue --> W2["Worker 2 (upcoming)"]
    W1 --> Registry["ModelRegistry.predict()"]
    W2 --> Registry
    W1 --> Outcomes["request.result / request.error"]
    W2 --> Outcomes
```

---

## 2. Current Directory Structure (`runtiz/workload/`)

```text
runtiz/
└── workload/
    ├── __init__.py    # Public exports: InferenceRequest, RequestQueue, RequestStatus, Worker
    ├── request.py     # Stage 4.1 — RequestStatus enum & InferenceRequest dataclass
    ├── queue.py       # Stage 4.2 — Thread-safe FIFO RequestQueue
    └── worker.py      # Stage 4.3 — Worker execution & stoppable run() loop
```

---

## 3. Request Lifecycle State Machine

```mermaid
stateDiagram-v2
    [*] --> PENDING: InferenceRequest created
    PENDING --> RUNNING: worker.process() starts
    RUNNING --> COMPLETED: registry.predict() succeeds (result stored)
    RUNNING --> FAILED: exception raised (error stored)
```

---

## 4. File-by-File Breakdown

### 4.1 `runtiz/workload/request.py` — `RequestStatus` & `InferenceRequest`

Represents a single inference request moving through the queue and worker pipeline.

| Field | Type | Default | Purpose |
| --- | --- | --- | --- |
| `model_id` | `str` | *(required)* | Identifies which registered model in `ModelRegistry` to execute |
| `inputs` | `Any` | *(required)* | Raw input data passed to the model |
| `priority` | `int` | `0` | Scheduling priority (used once priority scheduling is introduced) |
| `request_id` | `str` | `uuid.uuid4()` | Unique request identifier generated per instance |
| `submitted_at` | `float` | `time.time()` | Submission timestamp (Unix epoch seconds) |
| `status` | `RequestStatus` | `PENDING` | Current lifecycle state (`PENDING`, `RUNNING`, `COMPLETED`, `FAILED`) |
| `result` | `Any` | `None` | Prediction output once completed |
| `error` | `str \| None` | `None` | Failure message if execution fails |

**Lifecycle methods on `InferenceRequest`:**
- `mark_running()` — transitions to `RUNNING` and clears any previous `error`.
- `mark_completed(result)` — stores `result`, transitions to `COMPLETED`, clears `error`.
- `mark_failed(error)` — clears `result`, transitions to `FAILED`, stores `error`.

**Why these design choices?**
- **`field(default_factory=...)`**: Calling `uuid.uuid4()` and `time.time` via factories ensures every `InferenceRequest` gets its own unique ID and timestamp at creation time instead of sharing a single value evaluated at class definition time.
- **`model_id` instead of a model object**: Keeps requests decoupled from in-memory model instances so the registry controls model lookup and lifecycle validation at execution time.
- **Explicit `result` and `error` fields**: Because workers execute requests asynchronously from submission, callers need a structured place on the request object to inspect either the prediction output or the failure reason.
- **Future improvements noted for later stages**: Adding `completed_at` for latency calculation (Stage 5 metrics) and priority validation once the priority convention is defined.

---

### 4.2 `runtiz/workload/queue.py` — `RequestQueue`

A thin, typed wrapper around Python's standard-library thread-safe `queue.Queue[InferenceRequest]`:

| Method | Behavior |
| --- | --- |
| `submit(request)` | Enqueues `request` at the back of the FIFO queue (`_queue.put(request)`). |
| `get(timeout=None)` | Removes and returns the oldest request (`_queue.get(timeout=timeout)`), raising `queue.Empty` if `timeout` expires. |
| `empty()` | Returns `True` if the queue currently has no items. |
| `size()` | Returns the approximate number of queued items (`_queue.qsize()`). |

**Why wrap `queue.Queue` instead of using a plain `list` or `deque`?**
- `queue.Queue` provides built-in internal locking and blocking semantics out of the box, making it safe when multiple worker threads pull requests concurrently.
- Wrapping it in `RequestQueue` gives Runtiz a clean domain interface (`submit`, `get`, `empty`, `size`) so we can later introduce or swap in priority scheduling without changing worker code.
- Accepting an optional `timeout` on `get()` lets worker threads wake up periodically to check shutdown signals instead of blocking forever on an empty queue.
- `size()` explicitly notes that `qsize()` is approximate under concurrent multi-threaded access.

---

### 4.3 `runtiz/workload/worker.py` — `Worker` (Core Execution & Loop)

Implements the independent execution unit that pulls requests from `RequestQueue` and executes them through `ModelRegistry`.

**Components implemented so far:**
1. **Dependency Injection (`__init__`)**:
   - Accepts `queue: RequestQueue` and `registry: ModelRegistry` and initializes `self._stop_event = Event()`.
   - Keeps `Worker` completely decoupled from how models are loaded or how the queue orders items.
2. **Single-Request Execution (`process(request)`)**:
   - Calls `request.mark_running()`.
   - Executes `result = self.registry.predict(request.model_id, request.inputs)`.
   - On success: calls `request.mark_completed(result)`.
   - On failure (`except Exception as exc:`): calls `request.mark_failed(str(exc))`.
   - **Why catch `Exception` (not `BaseException`)?** A single bad request (invalid input shape, unloaded model, unknown model ID) is recorded on that request instead of crashing the worker loop, while system-level interrupts (`KeyboardInterrupt`, `SystemExit`) still propagate cleanly.
3. **Graceful Stop Signal & Polling Loop (`stop()` and `run()`)**:
   - `stop()` sets `self._stop_event` (a thread-safe `threading.Event`).
   - `run()` loops `while not self._stop_event.is_set():`:
     - Calls `self.queue.get(timeout=0.5)`.
     - On `queue.Empty`, loops back to re-check `_stop_event` (preventing both busy-waiting CPU burn and permanent blocking on shutdown).
     - Otherwise calls `self.process(request)`.
   - Because `_stop_event` is checked between requests, an in-flight `process(request)` call finishes naturally before the loop exits.

> **Note:** `run()` is currently a regular synchronous method—connecting it to `threading.Thread` and managing multiple workers in a `WorkerPool` is the immediate next step.

---

### 4.4 `runtiz/workload/__init__.py`

Re-exports `InferenceRequest`, `RequestQueue`, `RequestStatus`, and `Worker` via `__all__` as the public `runtiz.workload` facade.

---

## 5. Verification Performed So Far

Each component was verified in `.venv` (`Python 3.12.16`):

- **`InferenceRequest` & `RequestStatus`**: Confirmed unique UUID generation per instance, `float` `submitted_at` timestamps, default `priority=0`, and `PENDING → RUNNING → COMPLETED / FAILED` transitions.
- **`RequestQueue`**: Confirmed strict FIFO order (`A → B → C`), `size()`/`empty()` updates, and `queue.Empty` on `get(timeout=0.01)`.
- **`Worker.process()`**: Confirmed successful predictions store `result` with `COMPLETED`, and unknown/failing models record `error` with `FAILED` without crashing the worker.
- **`Worker.run()` & `Worker.stop()`**: Verified with a test thread that queued requests are drained to `COMPLETED` and `worker.stop()` cleanly terminates `run()`.

---

## 6. Stage 4 Checklist

### Completed so far
- [x] **4.1** Implemented `RequestStatus` and `InferenceRequest` with lifecycle helpers in `runtiz/workload/request.py`
- [x] **4.2** Implemented thread-safe FIFO `RequestQueue` in `runtiz/workload/queue.py`
- [x] **4.3 (Part 1)** Implemented `Worker` dependency injection, `process()`, `_stop_event`, `stop()`, and continuous `run()` loop in `runtiz/workload/worker.py`

### Upcoming in Stage 4
- [ ] **4.3 (Part 2)** Connect `Worker` to `threading.Thread` (`start()` / `join()`) and build `WorkerPool` for concurrent multi-worker execution + graceful shutdown
- [ ] **4.4** Verify FIFO scheduling end-to-end across workers
- [ ] **4.5** Implement priority scheduling (`PriorityQueue` / priority ordering rules)
- [ ] **4.6** Connect workload manager to `ModelRegistry` and add comprehensive `pytest` tests
