# Stage 2 — Model Registry and Lifecycle (Detailed Walkthrough)

This document explains everything completed during **Stage 2** of **Runtiz**: every file created or modified, how model registration, loading, unloading, and error recovery work, and **why** each architectural decision was made.

---

## 1. Objective of Stage 2

Stage 2 gives Runtiz its first real runtime functionality: managing ML models across their full in-memory lifecycle without coupling the runtime to any single ML framework.

By the end of Stage 2, Runtiz can:

1. Register models with immutable identity and configuration (`model_id`, `path`, `framework`).
2. Load models lazily into memory through pluggable framework adapters (PyTorch TorchScript and scikit-learn `joblib`).
3. Track explicit lifecycle states (`REGISTERED`, `LOADING`, `LOADED`, `UNLOADING`, `FAILED`).
4. Unload models cleanly, releasing in-memory references while handling cleanup failures conservatively.
5. Guard against duplicate IDs, unknown models, invalid state transitions, and accidental memory leaks on failed unloads.

---

## 2. Architecture & Directory Structure

```text
Runtiz/
├── runtiz/
│   ├── core/
│   │   └── exceptions.py             # RuntizError hierarchy (load/unload/registry errors)
│   └── registry/
│       ├── __init__.py               # Public registry exports
│       ├── model_entry.py            # ModelStatus, Framework, ModelConfig, ModelRuntimeState, ModelEntry
│       ├── model_registry.py         # ModelRegistry: register, get, list, load, unload
│       └── adapters/
│           ├── __init__.py           # Adapter exports
│           ├── base.py               # BaseModelAdapter (ABC contract)
│           ├── pytorch.py            # PyTorchAdapter (TorchScript CPU loader)
│           └── sklearn.py            # SklearnAdapter (joblib loader)
└── tests/
    └── test_registry.py              # 15 unit tests covering full lifecycle & edge cases
```

```mermaid
flowchart LR
    Caller["Caller / Runtime"] --> Registry["ModelRegistry"]
    Registry --> Entry["ModelEntry"]
    Entry --> Config["ModelConfig (immutable)"]
    Entry --> State["ModelRuntimeState (mutable)"]
    Registry --> AdapterMap["Framework -> Adapter Map"]
    AdapterMap --> Base["BaseModelAdapter (ABC)"]
    Base --> PyTorch["PyTorchAdapter (torch.jit.load)"]
    Base --> Sklearn["SklearnAdapter (joblib.load)"]
```

### Why separate Registry, Entry, and Adapters?
- **ModelRegistry** owns *collection management and lifecycle rules* (unique IDs, state transitions, retry rules).
- **ModelEntry** owns *per-model data* (separating immutable identity from mutable runtime state).
- **Model Adapters** own *framework-specific I/O* (`torch.jit.load` vs `joblib.load`). Adding ONNX or HuggingFace later only requires adding a new adapter class and registering it in the adapter map—no changes to registry lifecycle logic.

---

## 3. Model Lifecycle State Machine

```mermaid
stateDiagram-v2
    [*] --> REGISTERED: register()
    REGISTERED --> LOADING: load()
    LOADING --> LOADED: adapter.load() succeeds
    LOADING --> FAILED: adapter.load() fails (model = None)
    FAILED --> LOADING: load() retry (only if model is None)

    LOADED --> UNLOADING: unload()
    UNLOADING --> REGISTERED: adapter.unload() succeeds (model = None)
    UNLOADING --> FAILED: adapter.unload() fails (model retained)
    FAILED --> UNLOADING: unload() retry (only if model is not None)
```

### Disambiguating `FAILED` without adding extra status enums
A model can enter `FAILED` in two very different ways:

| Failure scenario | `runtime.model` | `load()` retry | `unload()` retry | Why |
| --- | --- | --- | --- | --- |
| **Load failed** (`LOADING → FAILED`) | `None` | **Allowed** | **Rejected** (`ModelUnloadError`) | Nothing is loaded in memory; retrying `load()` is safe. |
| **Unload failed** (`UNLOADING → FAILED`) | Retained instance | **Rejected** (`ModelLoadError`) | **Allowed** | Reloading would overwrite the retained reference and risk a memory leak; retrying `unload()` gives a safe recovery path back to `REGISTERED`. |

### Full Lifecycle Matrix

| Current `status` | `load()` behavior | `unload()` behavior |
| --- | --- | --- |
| `REGISTERED` | Load normally (`REGISTERED → LOADING → LOADED`) | No-op (returns entry unchanged) |
| `LOADED` | No-op (returns entry unchanged) | Unload normally (`LOADED → UNLOADING → REGISTERED`) |
| `LOADING` | Reject (`ModelLoadError`) | Reject (`ModelUnloadError`) |
| `UNLOADING` | Reject (`ModelLoadError`) | Reject (`ModelUnloadError`) |
| `FAILED` (`model is None`) | Retry load (`FAILED → LOADING → LOADED`) | Reject (`ModelUnloadError`) |
| `FAILED` (`model is not None`) | Reject (`ModelLoadError`) | Retry unload (`FAILED → UNLOADING → REGISTERED`) |

---

## 4. File-by-File Breakdown

### 4.1 `runtiz/core/exceptions.py`

```text
RuntizError(Exception)
├── ModelNotFoundError
├── ModelAlreadyRegisteredError
├── ModelLoadError
├── ModelUnloadError
└── InferenceError
```

**What changed and why:**
- Added `ModelAlreadyRegisteredError` (duplicate model IDs in `register()`) and `ModelUnloadError` (invalid unload states or adapter cleanup failures) under the existing `RuntizError` base class.
- Keeping all exceptions under `RuntizError` lets callers either handle specific failures (`except ModelNotFoundError`) or catch any Runtiz runtime error uniformly (`except RuntizError`).
- Adapters and the registry chain underlying framework exceptions with `raise ModelLoadError(...) from exc` and `raise ModelUnloadError(...) from exc`, standardizing the public error contract while preserving the original stack trace in `__cause__` for debugging.

---

### 4.2 `runtiz/registry/model_entry.py`

**Components implemented:**
- **`ModelStatus(Enum)`**: Descriptive string values (`"registered"`, `"loading"`, `"loaded"`, `"unloading"`, `"failed"`). Readable enum members prevent cryptic magic numbers (`-1`, `0`, `1`) in logs and conditions, and intermediate states (`LOADING`, `UNLOADING`) prepare for concurrent lifecycle protection later.
- **`Framework(Enum)`**: Supported adapter backends (`PYTORCH = "pytorch"`, `SKLEARN = "sklearn"`).
- **`ModelConfig` (`@dataclass(frozen=True)`)**: Holds immutable identity (`model_id: str`, `path: Path`, `framework: Framework`). Using `frozen=True` guarantees a model's path or framework cannot mutate unexpectedly after registration.
- **`ModelRuntimeState` (`@dataclass`)**: Holds mutable in-memory state (`status`, `model`, `error`).
- **`ModelEntry` (`@dataclass`)**:
  - Composes `config: ModelConfig` + `runtime: ModelRuntimeState`.
  - Exposes `@property def status(self) -> ModelStatus` so callers can read `entry.status` cleanly without duplicating state (`entry.status` delegates directly to `entry.runtime.status`).
  - Encapsulates state transitions in explicit methods:
    - `mark_loading()` — sets `LOADING` and clears any previous `error`.
    - `mark_loaded(model)` — attaches `model`, sets `LOADED`, clears `error`.
    - `mark_unloading()` — sets `UNLOADING`.
    - `mark_unloaded()` — sets `model = None`, `error = None`, and returns status to `REGISTERED`.
    - `mark_failed(error, clear_model=True)` — sets `FAILED` and records `error`; clears `model` when `clear_model=True` (load failure) and **preserves** `model` when `clear_model=False` (unload failure).

**Why split `ModelConfig` and `ModelRuntimeState`?**  
Python dataclasses support whole-object immutability (`frozen=True`) rather than per-field immutability. Splitting static configuration from mutable runtime state gives strong immutability guarantees on model identity while still allowing clean lifecycle transitions.

---

### 4.3 `runtiz/registry/adapters/base.py`

```python
class BaseModelAdapter(ABC):
    @abstractmethod
    def load(self, path: Path) -> Any:
        pass

    @abstractmethod
    def unload(self, model: Any) -> None:
        pass
```

**What it does and why:**
- Defines the minimal abstract contract every framework adapter must satisfy (`ABC` + `@abstractmethod` + explicit type hints).
- Prevents instantiating incomplete adapters at runtime (`TypeError` if a subclass omits `load` or `unload`).
- Keeps the registry completely decoupled from framework internals.

---

### 4.4 `runtiz/registry/adapters/pytorch.py`

**What `PyTorchAdapter` does and why:**
- **Lazy `import torch` inside `load()`**: Runtiz can still be imported and used with other frameworks even if PyTorch isn't installed; calling `load()` without `torch` raises a clear `ModelLoadError`.
- **Path normalization & file check**: Wraps `Path(path)` and validates `model_path.is_file()` before invoking PyTorch, giving immediate, clear errors for missing files.
- **TorchScript CPU loading + `.eval()`**:
  - Calls `torch.jit.load(str(model_path), map_location="cpu")` so models saved on GPU still load cleanly in our CPU-first MVP.
  - Uses TorchScript rather than raw `.pth` `state_dict` checkpoints because TorchScript bundles both architecture and weights into a self-contained artifact.
  - Calls `model.eval()` to disable training-only layers (dropout, batch norm updates) for deterministic inference.
- **Exception wrapping**: Catches `Exception` (never `BaseException`, so `KeyboardInterrupt`/`SystemExit` are never swallowed) and chains into `ModelLoadError(...) from exc`.
- **`unload(model)`**: Intentional no-op (`pass`) for CPU models. In Python, `del model` inside `unload()` only deletes the local parameter name—the actual object is freed when `ModelRegistry` drops `entry.runtime.model = None`. No CUDA cache management is added in the CPU-first MVP.

---

### 4.5 `runtiz/registry/adapters/sklearn.py`

**What `SklearnAdapter` does and why:**
- **Lazy `import joblib` inside `load()`**: Raises a clear `ModelLoadError` if `joblib` / `scikit-learn` is not installed.
- **Path validation + `joblib.load(model_path)`**: Validates file existence, deserializes the estimator, and returns it directly (scikit-learn estimators don't require an `.eval()` call).
- **Security note**: Documented in the docstring that `joblib` uses pickle-based serialization—only trusted model artifacts should be loaded.
- **Exception wrapping & no-op `unload()`**: Wraps failures into `ModelLoadError(...) from exc` and keeps `unload()` as a clean no-op (`pass`).

---

### 4.6 `runtiz/registry/model_registry.py` (and package `__init__.py` exports)

**What `ModelRegistry` implements:**
- **`__init__(adapters=None)`**: Defaults to `{Framework.PYTORCH: PyTorchAdapter(), Framework.SKLEARN: SklearnAdapter()}` and supports optional dependency injection of custom adapters (clean for extensibility and unit testing without monkeypatching internals).
- **`register(model_id, path, framework)`**:
  - Rejects empty/whitespace-only IDs (`ValueError`) and normalizes `model_id = model_id.strip()` so `"model1"` and `"  model1  "` cannot register as separate models.
  - Rejects duplicate IDs with `ModelAlreadyRegisteredError`.
  - Accepts `Framework` enum or string (e.g. `"pytorch"`), validates that a matching adapter exists, and stores a fresh `ModelEntry(config=config, runtime=ModelRuntimeState())` in `REGISTERED` state.
- **`get(model_id)` & `list_models()`**: Retrieves an entry (raising `ModelNotFoundError` if unknown) or lists all registered entries.
- **`_get_adapter(framework, error_cls=RuntizError)`**: Shared adapter lookup helper parameterized by `error_cls`, so `load()` raises `ModelLoadError` and `unload()` raises `ModelUnloadError` without duplicating lookup logic.
- **`load(model_id)`**:
  - No-op if already `LOADED`.
  - Rejects `LOADING`, `UNLOADING`, and `FAILED` entries that still retain a `model` reference (`ModelLoadError`).
  - Transitions `REGISTERED`/`FAILED (model=None)` → `LOADING` → `LOADED`, or transitions to `FAILED` (`clear_model=True`) and raises `ModelLoadError` on failure.
- **`unload(model_id)`**:
  - No-op if already `REGISTERED`.
  - Rejects `LOADING`, `UNLOADING`, and `FAILED` entries with `model is None` (`ModelUnloadError`).
  - For `LOADED` or `FAILED` (retained model): transitions to `UNLOADING`, invokes `adapter.unload(entry.runtime.model)`, and on success calls `entry.mark_unloaded()` (`model = None`, `error = None`, `status = REGISTERED`).
  - On adapter cleanup failure: calls `entry.mark_failed(str(exc), clear_model=False)` (preserving `entry.runtime.model` and recording the error) and raises `ModelUnloadError(...) from exc`.

**Public re-exports:**
- `runtiz/registry/adapters/__init__.py` exports `BaseModelAdapter`, `PyTorchAdapter`, `SklearnAdapter`.
- `runtiz/registry/__init__.py` exports `Framework`, `ModelConfig`, `ModelEntry`, `ModelRegistry`, `ModelRuntimeState`, `ModelStatus`.

---

### 4.7 `tests/test_registry.py`

Implements **15 pytest tests** (using a real TorchScript `nn.Linear` model, a stubbed `joblib` module to exercise `SklearnAdapter`, and a configurable `SpyAdapter` to observe intermediate states and simulate failures):

| Test | What it verifies |
| --- | --- |
| `test_unload_loaded_pytorch_model` | Real TorchScript model loads to `LOADED` and unloads cleanly to `REGISTERED` (`model=None`). |
| `test_unload_loaded_sklearn_model` | `SklearnAdapter` loads via `joblib` and unloads cleanly through `ModelRegistry`. |
| `test_unload_registered_model_is_noop` | Unloading a `REGISTERED` model returns without invoking `adapter.unload()`. |
| `test_unload_unknown_model_raises_not_found` | Unloading an unknown ID raises `ModelNotFoundError`. |
| `test_unload_failure_preserves_model_and_records_error` | Adapter unload error raises `ModelUnloadError` (chaining original `__cause__`), sets `FAILED`, stores `error`, and preserves `runtime.model`. |
| `test_unload_transitions_through_unloading_state` | Confirms `entry.status` is `UNLOADING` while `adapter.unload()` executes before transitioning to `REGISTERED`. |
| `test_unload_rejects_invalid_lifecycle_states` (3 cases) | Rejects unloading from `FAILED` (no model), `LOADING`, and `UNLOADING` without calling adapter. |
| `test_register_duplicate_model_id_raises` | Prevents duplicate model IDs via `ModelAlreadyRegisteredError`. |
| `test_register_normalizes_whitespace_model_id` | Strips whitespace on `register()` so `"  model1  "` and `"model1"` collide. |
| `test_load_rejects_failed_entry_with_retained_model_and_unload_retry_recovers` | Rejects `load()` while a failed-unload model is retained, then verifies retrying `unload()` recovers cleanly to `REGISTERED`. |
| `test_load_allows_retry_after_failed_load` | Verifies `load()` can be retried after a load failure (`FAILED` with `model=None`). |
| `test_unknown_model_id_raises_not_found_on_get_and_load` | Confirms `get()` and `load()` raise `ModelNotFoundError` for missing IDs. |
| `test_failed_pytorch_load_on_missing_file_sets_failed_status` | Missing TorchScript file raises `ModelLoadError` and records `FAILED` status + error message. |

---

## 5. Verification

Ran the full test suite in `.venv`:

```powershell
.venv\Scripts\python.exe -m pytest -v
```

Observed output:

```text
platform win32 -- Python 3.12.16, pytest-9.2.0
collected 15 items

tests/test_registry.py::test_unload_loaded_pytorch_model PASSED
tests/test_registry.py::test_unload_loaded_sklearn_model PASSED
tests/test_registry.py::test_unload_registered_model_is_noop PASSED
tests/test_registry.py::test_unload_unknown_model_raises_not_found PASSED
tests/test_registry.py::test_unload_failure_preserves_model_and_records_error PASSED
tests/test_registry.py::test_unload_transitions_through_unloading_state PASSED
tests/test_registry.py::test_unload_rejects_invalid_lifecycle_states[ModelStatus.FAILED] PASSED
tests/test_registry.py::test_unload_rejects_invalid_lifecycle_states[ModelStatus.LOADING] PASSED
tests/test_registry.py::test_unload_rejects_invalid_lifecycle_states[ModelStatus.UNLOADING] PASSED
tests/test_registry.py::test_register_duplicate_model_id_raises PASSED
tests/test_registry.py::test_register_normalizes_whitespace_model_id PASSED
tests/test_registry.py::test_load_rejects_failed_entry_with_retained_model_and_unload_retry_recovers PASSED
tests/test_registry.py::test_load_allows_retry_after_failed_load PASSED
tests/test_registry.py::test_unknown_model_id_raises_not_found_on_get_and_load PASSED
tests/test_registry.py::test_failed_pytorch_load_on_missing_file_sets_failed_status PASSED

15 passed in 20.26s
```

---

## 6. Architectural Notes for Upcoming Stages

- **Concurrency & in-flight requests**: Stage 2 intentionally implements synchronous lifecycle operations without locks. Once Stage 3+ introduces concurrent inference workers, `ModelRegistry` will need thread-safe locking and in-flight request tracking so a model cannot be unloaded while a worker is actively running inference on it.
- **PyTorch deprecation notice**: `torch 2.15.0` emits a `FutureWarning` noting `torch.jit.load` is deprecated in favor of `torch.export`; TorchScript remains our Stage 2 format, and the adapter boundary makes adding a `torch.export` or custom loader straightforward later.

---

## 7. Stage 2 Completion Checklist

- [x] Defined `ModelStatus`, `Framework`, frozen `ModelConfig`, mutable `ModelRuntimeState`, and `ModelEntry` with `@property def status` and lifecycle transition methods
- [x] Created `BaseModelAdapter` ABC contract in `runtiz/registry/adapters/base.py`
- [x] Implemented `PyTorchAdapter` (TorchScript CPU + `.eval()`) and `SklearnAdapter` (`joblib`) with lazy imports and exception chaining
- [x] Expanded `runtiz/core/exceptions.py` with `ModelUnloadError` and `ModelAlreadyRegisteredError`
- [x] Implemented `ModelRegistry` (`register`, `get`, `list_models`, `load`, `unload`) with whitespace normalization, adapter mapping, and `FAILED`-state retry disambiguation
- [x] Verified all lifecycle scenarios and edge cases with 15 passing `pytest` tests
