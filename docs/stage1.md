# Stage 1 — Project Setup and Architecture (Detailed Walkthrough)

This document explains everything completed during **Stage 1** of **Runtiz**: every file created or modified, what each piece of code/config does, and **why** each engineering decision was made.

---

## 1. Objective of Stage 1

The goal of Stage 1 is **not** to build the inference engine yet. Instead, it establishes:

1. A clean, installable Python package (`runtiz`) with explicit module boundaries.
2. An isolated, reproducible Python environment (`.venv`) with minimal core dependencies.
3. Foundational interfaces (`RuntimeConfig` and custom exceptions) and documented component responsibilities so later stages (model registry, inference engine, scheduler, workers, monitoring, HTTP API) can be added cleanly without reorganizing the codebase.

---

## 2. Project Structure & Naming Decisions

```text
Runtiz/                        # Repository root (matches the GitHub repo name)
├── runtiz/                    # Installable Python package (lowercase per PEP 8)
│   ├── __init__.py            # Public package facade & version
│   ├── core/                  # Runtime lifecycle, config, and shared exceptions
│   │   ├── __init__.py
│   │   ├── runtime.py
│   │   ├── config.py
│   │   └── exceptions.py
│   ├── registry/              # Model registration, loading, retrieval, unloading
│   ├── inference/             # Request/response models and execution engine
│   ├── scheduler/             # Request queues, dynamic batching, scheduling policies
│   ├── workers/               # Concurrent worker threads/processes & worker pool
│   ├── monitoring/            # Latency/throughput metrics and profiling
│   └── api/                   # FastAPI HTTP layer (app & routes)
├── models/                    # Example models and model configuration YAML
├── benchmarks/                # Sequential, concurrent, and batching benchmarks
│   └── results/               # Benchmark output directory (tracked via .gitkeep)
├── tests/                     # Unit and integration tests (pytest)
├── examples/                  # End-user usage scripts
├── docs/                      # Architecture and stage documentation
├── scripts/                   # Helper CLI/server runner scripts
├── .venv/                     # Local virtual environment (git-ignored)
├── .gitignore                 # Files/directories excluded from Git
├── pyproject.toml             # Package metadata, build config, dependencies
├── requirements.txt
├── README.md
└── LICENSE
```

### Why this structure?
- **`Runtiz/` vs `runtiz/`**: Repository names commonly use title case (`Runtiz`), while Python package names follow **PEP 8** (all-lowercase `runtiz`) so imports read cleanly as `import runtiz`.
- **Subpackage `__init__.py` files**: Placing `__init__.py` inside each subfolder (`core/`, `registry/`, `inference/`, etc.) marks them as explicit Python packages so imports like `from runtiz.core.config import RuntimeConfig` work reliably across tools and packaging builds.
- **Architectural boundaries up front**: Even while most files are empty, separating `scheduler/`, `inference/`, `workers/`, `registry/`, `monitoring/`, and `api/` enforces **separation of concerns** from day one—preventing circular dependencies and monolithic "god modules" later.
- **Separating library code from non-library folders**: Keeping `tests/`, `benchmarks/`, `examples/`, `models/`, `docs/`, and `scripts/` outside `runtiz/` ensures only the runtime library itself gets shipped when building or installing the package.

---

## 3. Python Environment & Editable Installation

### What was done
1. Checked installed Python versions on the machine and found Python `3.14.2` globally, plus `uv` available as a fast Python/package manager.
2. Created a dedicated virtual environment at `.venv/` using **Python 3.12.16** with `pip 26.3.1` seeded:
   ```powershell
   uv venv --python 3.12 --seed .venv
   ```
3. Installed the `runtiz` package in **editable mode** along with development dependencies:
   ```powershell
   uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
   ```

### Why each decision was made
- **Why Python 3.12 instead of 3.14?**  
  Stage 1 specifically targets Python 3.11 or 3.12. ML libraries with native C/C++ extensions (especially PyTorch and NumPy) have rock-solid prebuilt binary wheels on 3.12, avoiding compilation issues or missing wheel support on bleeding-edge Python releases.
- **Why a local `.venv`?**  
  A virtual environment isolates Runtiz's dependencies (`torch`, `numpy`, `fastapi`, etc.) from your system Python and other projects so version upgrades never break unrelated code.
- **Why `--seed`?**  
  By default, `uv venv` creates a minimal venv without `pip`. Passing `--seed` installs `pip` inside `.venv` so standard commands like `pip install` and `python -m pip` work out of the box whenever you activate `.venv\Scripts\Activate.ps1`.
- **Why editable mode (`-e ".[dev]"`)?**  
  - `-e .` (editable install) installs a lightweight pointer (`.pth` / editable finder) inside `.venv\Lib\site-packages` referencing `c:\Users\anwes\Desktop\Runtiz`. Any code change you make in `runtiz/` is immediately active on the next `import runtiz`—no reinstall required.
  - `[dev]` installs the optional development dependency group (`pytest`, `pytest-asyncio`) in addition to the core runtime dependencies.

---

## 4. File-by-File Breakdown

### 4.1 `pyproject.toml`

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "runtiz"
version = "0.1.0"
description = "A lightweight experimental ML inference runtime"
requires-python = ">=3.11"
dependencies = [
    "numpy",
    "torch",
    "fastapi",
    "uvicorn",
]

[project.optional-dependencies]
dev = [
    "pytest",
    "pytest-asyncio",
]

[tool.setuptools.packages.find]
include = ["runtiz*"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

**What each section does and why it exists:**

| Section / Key | What it does | Why it matters |
| --- | --- | --- |
| `[build-system]` | Declares `setuptools>=68` and its PEP 517 build backend (`setuptools.build_meta`). | Modern Python packaging standard (PEP 517/518); replaces legacy `setup.py` scripts and makes builds reproducible across `pip` and `uv`. |
| `[project]` metadata | Sets package `name`, `version`, `description`, and `requires-python = ">=3.11"`. | Allows `pip`/`uv` to identify the package, track versions, and prevent accidental installation on unsupported older Python versions. |
| `dependencies` | Installs `numpy`, `torch`, `fastapi`, and `uvicorn`. | Minimal core stack: `numpy` for array/tensor input prep, `torch` to execute ML models, `fastapi` to expose HTTP inference endpoints later, and `uvicorn` as the ASGI server. Concurrency, queues, and batching will start with Python's standard library (`threading`, `queue`, `concurrent.futures`, `asyncio`) to keep internals transparent and dependency-light. |
| `[project.optional-dependencies]` (`dev`) | Adds `pytest` and `pytest-asyncio` only when installed with `.[dev]`. | Keeps test tooling out of production/runtime installs. `pytest-asyncio` prepares the test suite for testing async request handling and FastAPI routes later. |
| `[tool.setuptools.packages.find]` (`include = ["runtiz*"]`) | Restricts package discovery strictly to `runtiz` and its subpackages (`runtiz.core`, `runtiz.registry`, etc.). | **Crucial for flat-layout repos**: because the root directory also contains `models/`, `benchmarks/`, `tests/`, `examples/`, `docs/`, and `scripts/`, without `include = ["runtiz*"]`, `setuptools` would fail with a multiple top-level packages discovery error or accidentally bundle non-library folders. |
| `[tool.pytest.ini_options]` (`testpaths = ["tests"]`) | Points `pytest` directly to the `tests/` folder. | Running `pytest` from the project root automatically discovers tests only in `tests/` without scanning `.venv/`, `examples/`, or `benchmarks/`. |

---

### 4.2 `docs/architecture.md`

Documents the high-level purpose of Runtiz, the 6 core components, and the 6 design principles:

```mermaid
flowchart LR
    Client["Client / API"] --> Core["Core (Lifecycle & Config)"]
    Core --> Scheduler["Scheduler (Queues & Batching)"]
    Scheduler --> Workers["Workers (Concurrent Execution)"]
    Workers --> Inference["Inference (Model Execution)"]
    Inference --> Registry["Registry (Model Loading & Lookup)"]
    Core --> Monitoring["Monitoring (Metrics & Profiling)"]
    Inference --> Monitoring
    Scheduler --> Monitoring
```

**Component responsibilities:**
- **Core (`runtiz/core`)**: Coordinates runtime startup, shutdown, configuration (`RuntimeConfig`), and shared error types.
- **Registry (`runtiz/registry`)**: Owns the lifecycle of loaded models—registering, loading into memory, retrieving by name/version, and unloading.
- **Inference (`runtiz/inference`)**: Encapsulates prediction requests, responses, and running the forward pass on a loaded model.
- **Scheduler (`runtiz/scheduler`)**: Manages incoming requests, queuing policies, and grouping compatible requests into dynamic batches.
- **Workers (`runtiz/workers`)**: Executes scheduled work items concurrently across a worker pool.
- **Monitoring (`runtiz/monitoring`)**: Captures latency, throughput, queue depth, batch size, and profiling metrics.

**Why write this before coding?**  
Documenting ownership up front establishes one key architectural rule: **the scheduler never executes models directly**. The scheduler only decides *which* requests are ready and *how* to batch them, then hands execution off to the worker/inference layer. That decoupling is what makes it possible later to swap sequential execution for multi-worker pools and dynamic batching without rewriting the scheduler or API.

---

### 4.3 `runtiz/core/config.py`

```python
from dataclasses import dataclass


@dataclass
class RuntimeConfig:
    device: str = "cpu"
    max_workers: int = 2
    max_batch_size: int = 8
```

**What it does:**
- Defines a typed `RuntimeConfig` data container with three initial defaults:
  - `device: str = "cpu"` — aligns with the **CPU-first execution** principle (portable, easy to benchmark locally without requiring a GPU).
  - `max_workers: int = 2` — default concurrency budget for the future worker pool.
  - `max_batch_size: int = 8` — default upper bound on how many requests the future batch scheduler groups into a single forward pass.

**Why `@dataclass`?**
- Automatically generates `__init__`, `__repr__`, and `__eq__` with zero boilerplate.
- Provides static type annotations for IDEs and type checkers.
- Centralizes runtime defaults in one object so you don't scatter magic numbers (`"cpu"`, `2`, `8`) across files. Later, this class can easily gain validation (`__post_init__`) or YAML/env loaders without breaking callers.

---

### 4.4 `runtiz/core/exceptions.py`

```python
class RuntizError(Exception):
    """Base exception for Runtiz."""


class ModelNotFoundError(RuntizError):
    """Raised when a requested model does not exist."""


class ModelLoadError(RuntizError):
    """Raised when a model cannot be loaded."""


class InferenceError(RuntizError):
    """Raised when model execution fails."""
```

**What it does:**
- Creates a structured exception hierarchy rooted at `RuntizError`, with three domain-specific subclasses:
  - `ModelNotFoundError` — caller requested a model name/version that isn't registered.
  - `ModelLoadError` — loading model weights, config, or architecture failed.
  - `InferenceError` — the model is loaded, but the forward pass / prediction failed (e.g., shape mismatch or runtime failure).

**Why custom exceptions instead of generic `Exception` or `ValueError`?**
1. **Granular error handling**: Callers can catch a specific failure (e.g., `except ModelNotFoundError`) or catch every runtime error uniformly (`except RuntizError`).
2. **Clean API mapping later**: In FastAPI, each exception type can map cleanly to an HTTP status code—for example, `ModelNotFoundError` → `404 Not Found`, `ModelLoadError` → `503 Service Unavailable`, and `InferenceError` → `500 Internal Server Error` (or `422` for bad inputs).
3. **Clearer debugging**: Stack traces and logs immediately reveal *which stage* of the lifecycle failed.

---

### 4.5 `runtiz/__init__.py`

```python
from runtiz.core.config import RuntimeConfig
from runtiz.core.exceptions import RuntizError

__version__ = "0.1.0"
__all__ = ["RuntimeConfig", "RuntizError"]
```

**What it does:**
- Re-exports `RuntimeConfig` and `RuntizError` directly at the top-level package so users can write `import runtiz; runtiz.RuntimeConfig()` instead of deep internal imports.
- Exposes `__version__ = "0.1.0"` so callers, logs, or API health endpoints can inspect the installed runtime version programmatically.
- Declares `__all__ = ["RuntimeConfig", "RuntizError"]`, explicitly defining the public API surface of the top-level package (used by `from runtiz import *`, linters, and documentation generators).

**Why create a top-level facade?**  
It hides internal file paths from external callers. Even if internal modules are refactored later, users importing `runtiz.RuntimeConfig` or `runtiz.RuntizError` remain unaffected.

---

### 4.6 `.gitignore` and `benchmarks/results/.gitkeep`

**What `.gitignore` excludes and why:**
- **Python bytecode (`__pycache__/`, `*.py[cod]`, `*.so`)**: Machine-generated artifacts that clutter diffs.
- **Packaging outputs (`build/`, `dist/`, `*.egg-info/`, `wheels/`)**: Generated by `pip install -e .` and builds (for example, `runtiz.egg-info/` was created during Stage 1 and stayed cleanly ignored).
- **Virtual environments (`.venv/`, `venv/`, etc.)**: Large, OS-specific, and reproducible from `pyproject.toml`.
- **Test/linter caches (`.pytest_cache/`, `.coverage`, `.mypy_cache/`, `.ruff_cache/`)**: Local tool caches.
- **Secrets (`.env`, `.env.*`, `!.env.example`)**: Prevents accidentally committing API keys or local credentials.
- **Logs, profilers, and benchmark outputs (`*.log`, `*.prof`, `benchmarks/results/*`, `!benchmarks/results/.gitkeep`)**: Keeps generated run artifacts out of Git while preserving the `benchmarks/results/` folder via the empty `.gitkeep` file (since Git does not track empty directories).
- **Binary model weights (`*.pt`, `*.pth`, `*.onnx`, `*.safetensors`, `*.ckpt`, `*.bin`, `*.h5`, `*.pkl`)**: Prevents huge binary blobs from bloating Git history while still allowing code/configs like `models/example_model.py` and `models/model_config.yaml` to be tracked.
- **IDE & OS files (`.vscode/`, `.idea/`, `.DS_Store`, `Thumbs.db`)**: Personal editor and OS metadata.

---

## 5. Verification

Ran the Stage 1 verification command inside `.venv`:

```powershell
.venv\Scripts\python.exe --version
.venv\Scripts\python.exe -c "import runtiz; config = runtiz.RuntimeConfig(); print(runtiz.__version__); print(config.device); print(config.max_workers)"
git status -s
```

Observed output:

```text
Python 3.12.16
0.1.0
cpu
2
 M docs/architecture.md
 M pyproject.toml
 M runtiz/__init__.py
 M runtiz/core/config.py
 M runtiz/core/exceptions.py
```

### What this verification proved
1. **Right Python version**: `.venv` runs `Python 3.12.16`.
2. **Package is properly installed in editable mode**: `import runtiz` resolves without manually tweaking `PYTHONPATH`.
3. **Public exports & defaults work**: `runtiz.__version__` is `"0.1.0"`, `config.device` is `"cpu"`, and `config.max_workers` is `2`.
4. **Clean repository hygiene**: `git status -s` shows only the 5 intentionally edited Stage 1 files—`.venv/` and `runtiz.egg-info/` are ignored as expected.

---

## 6. Stage 1 Completion Checklist

- [x] Created the Runtiz directory structure
- [x] Created and configured the Python 3.12 virtual environment (`.venv`)
- [x] Configured `pyproject.toml`
- [x] Installed `runtiz` and `[dev]` dependencies in editable mode
- [x] Documented component responsibilities in `docs/architecture.md`
- [x] Created `RuntimeConfig` and custom exception hierarchy
- [x] Configured Git, `.gitignore`, and pushed initial repo to GitHub
- [x] Verified `runtiz` package import and default configuration
