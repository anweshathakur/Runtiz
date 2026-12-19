Let's build Stage 2 properly. This is where Runtiz starts getting its first real functionality.

We'll do it incrementally. I don't want to dump an entire implementation on you; I'll explain the design, let you implement each piece, and help debug it.

# **Stage 2 — Model Registry and Lifecycle**



Stage 1 completed

Now working on Stage 2



## **1. What are we building?**

Imagine a developer wants to use three ML models in Runtiz:

- `sentiment-model` — a text classification model.
- `embedding-model` — a sentence embedding model.
- `image-model` — an image classification model.

Currently, Runtiz has no way to keep track of these models.

We need a component that can:

1. Register models.
2. Keep track of their configurations and metadata.
3. Load models into memory when required.
4. Track whether a model is loaded or unloaded.
5. Unload models and release their resources.
6. Retrieve information about registered models.

This component is called the **Model Registry**.

## **2. Understand the architecture first**

We'll separate Stage 2 into three responsibilities.

**Model Registry**

Central manager of registered models

**Model Entry**

ID, path, framework, status, instance

**Model Adapter**

Framework-specific loading and unloading

**Actual ML Models**

PyTorch · scikit-learn

Why separate these?

Because Runtiz shouldn't need to know the internal loading mechanism of every ML framework.

The registry manages models. The adapters know how to interact with specific frameworks.

For example, loading a PyTorch model and loading a scikit-learn model are different operations. We want to hide those differences behind a common interface.

## **3. Files we'll create**

Inside your existing `runtiz/registry/` directory:

```
registry/
├── __init__.py
├── model_entry.py
├── model_registry.py
└── adapters/
    ├── __init__.py
    ├── base.py
    ├── pytorch.py
    └── sklearn.py
```

Their responsibilities:

| File                  | Responsibility                                 |
| --------------------- | ---------------------------------------------- |
| `model_entry.py`      | Represents an individual registered model      |
| `model_registry.py`   | Registers, retrieves, loads and unloads models |
| `adapters/base.py`    | Defines the common adapter interface           |
| `adapters/pytorch.py` | PyTorch-specific model loading                 |
| `adapters/sklearn.py` | scikit-learn-specific model loading            |

## **4. Break Stage 2 into implementation steps**

**Step 2.1 — Model representation**

Start here

Define what information Runtiz needs to store about a model.

- Model ID
- Model path
- Framework
- Model status
- Loaded model instance
- Adapter reference

**Output:** `ModelEntry`

**Step 2.2 — Model adapter interface**

Define a common contract for framework-specific adapters.

- Load a model.
- Unload a model.
- Report loading failures consistently.

**Output:** Base adapter interface.

**Step 2.3 — Framework adapters**

Implement the actual loading mechanisms.

- PyTorch adapter.
- scikit-learn adapter.

**Output:** Two working framework adapters.

**Step 2.4 — Model registry**

Implement the central manager.

- Register a model.
- Retrieve a model.
- List models.
- Load a model.
- Unload a model.
- Prevent duplicate IDs.

**Output:** Functional model registry.

**Step 2.5 — Lifecycle and error handling**

Handle edge cases.

- Loading an already loaded model.
- Unloading an unloaded model.
- Registering duplicate models.
- Loading nonexistent model files.
- Handling corrupted or incompatible models.

**Output:** Reliable model lifecycle management.

**Step 2.6 — Testing**

Write tests for the complete registry and adapters.

**Output:** Verified Stage 2 implementation.

## **5. One important decision about model loading**

We need to be careful about what model formats we support.

A PyTorch `.pth` file isn't necessarily a complete model. It may only contain a `state_dict` (model weights). Loading those weights requires knowing the architecture.

So for the initial version:

- PyTorch: support TorchScript models, which can be loaded without separately reconstructing their architecture.
- scikit-learn: support serialized models using `joblib`.
- Later: support custom model-loading functions for models that require architecture-specific initialization.

This gives us a realistic, testable starting point without pretending every model file is interchangeable.

# **Let's start with Step 2.1**

The first thing I want you to understand is `ModelEntry`.

Suppose someone registers a model:

```
registry.register(    model_id="sentiment-model",    path="./models/sentiment.pt",    framework="pytorch")
```

Runtiz needs to maintain an internal representation of this model.

Conceptually:

```
ModelEntry(    model_id="sentiment-model",    path="./models/sentiment.pt",    framework="pytorch",    status="registered",    model=None)
```

Notice something important:

- `path` tells us where the model file is.
- `model` holds the actual loaded model object.
- `status` tells us whether it is registered, loaded, or in another lifecycle state.

The distinction between the file and the loaded object is fundamental. The model file lives on disk; the loaded object occupies memory.

**Your first task:** Design `ModelEntry` in `model_entry.py`.

I'd like you to decide:

1. Which fields should it contain?
2. Should `status` be a regular string or an Enum?
3. Should the model entry be mutable or immutable?

Don't worry about writing the whole registry yet. Send me your proposed `ModelEntry` implementation, and we'll review the design before moving to adapters.

We'll build this one component at a time.&#x20;
YES, your reasoning makes sense. In fact, you've identified an important distinction: **a model's identity/configuration and its runtime state are two different things.**

I'd make a small adjustment to your design rather than making the entire `ModelEntry` immutable or mutable.

## **1. First, let's settle the fields**

I'd suggest:

| Field       | Type           | Mutable?       | Purpose                 |
| ----------- | -------------- | -------------- | ----------------------- |
| `model_id`  | `str`          | No             | Unique identifier       |
| `path`      | `Path`         | No (initially) | Model file location     |
| `framework` | `Framework`    | No             | PyTorch / scikit-learn  |
| `status`    | `ModelStatus`  | Yes            | Current lifecycle state |
| `model`     | `Any \\| None` | Yes            | Loaded model object     |

One additional field we can consider later is `metadata`, for things like model version, description, and configuration.

### **Why keep&#x20;**`path`**&#x20;immutable?**

You're right that model specifications generally shouldn't change unexpectedly.

If someone wants to register a model at a different path, I'd prefer them to unregister the old entry and register a new one.

That makes model identity predictable.

## **2. Enum: strings or 1, 0, -1?**

I'd strongly recommend using a Python `Enum` with descriptive string values.

For example:

```
from enum import Enumclass ModelStatus(Enum):    REGISTERED = "registered"    LOADING = "loading"    LOADED = "loaded"    UNLOADING = "unloading"    FAILED = "failed"
```

Why not `1`, `0`, `-1`?

Because imagine debugging this:

```
if model.status == -1:
```

What does `-1` mean? Failed? Unloaded? Unavailable?

Compare:

```
if model.status == ModelStatus.FAILED:
```

Much easier to understand.

Also, notice that I've added `LOADING` and `UNLOADING`.

These intermediate states will become useful when we introduce concurrent execution and lifecycle management.

## **3. Should ModelEntry be partially immutable?**

Python's `dataclass` provides a neat way to make an entire object immutable using `frozen=True`.

But it doesn't provide field-level immutability automatically.

We could use a separate configuration object and runtime state object.

I'd actually recommend this approach for Runtiz.

**ModelEntry**

**ModelConfig**

Immutable

- model_id
- path
- framework

**ModelRuntimeState**

Mutable

- status
- model (loaded instance)
- error (if loading fails)

This separation gives us two advantages:

- Model configuration cannot accidentally change during execution.
- Runtime state can change as the model is loaded, unloaded, or fails.

It also makes future concurrency-related work easier to reason about.

## **4. What the implementation could look like**

For now, don't copy this blindly. Understand the structure:

```
from dataclasses import dataclassfrom enum import Enumfrom pathlib import Pathfrom typing import Anyclass ModelStatus(Enum):    REGISTERED = "registered"    LOADING = "loading"    LOADED = "loaded"    UNLOADING = "unloading"    FAILED = "failed"class Framework(Enum):    PYTORCH = "pytorch"    SKLEARN = "sklearn"@dataclass(frozen=True)class ModelConfig:    model_id: str    path: Path    framework: Framework@dataclassclass ModelRuntimeState:    status: ModelStatus = ModelStatus.REGISTERED    model: Any | None = None    error: str | None = None@dataclassclass ModelEntry:    config: ModelConfig    runtime: ModelRuntimeState
```

A small design detail: `frozen=True` prevents reassignment of the configuration fields, but it doesn't recursively freeze objects stored inside them. Here, using immutable values like strings, enums, and `Path` keeps things simple.

## **5. One thing I want you to think about**

Suppose a model fails while loading.

Should Runtiz:

A. Keep the entry registered with `status = FAILED`, allowing the developer to inspect the error and retry loading?

B. Automatically remove the model from the registry?

I'd choose A. A failed model is still a registered model, and retaining its error information makes debugging much easier.

**Your next step:** Implement these three classes in `model_entry.py` yourself. Don't worry about the registry or adapters yet.

Send me your implementation, and we'll review it like an actual code review.a


2.2 Model Adapter Interface
This is good. I'd approve this as the initial implementation of `ModelEntry`. You've got the separation right: immutable model configuration, mutable runtime state, and a model entry that brings them together.

A few code-review notes before we move on.

## **Code review**

Design approved

| Component           | Review                                          |
| ------------------- | ----------------------------------------------- |
| `ModelStatus`       | Good. Covers the lifecycle states.              |
| `Framework`         | Good. Explicit framework identifiers.           |
| `ModelConfig`       | Good. `frozen=True` protects configuration.     |
| `ModelRuntimeState` | Good. Holds mutable execution state and errors. |
| `ModelEntry`        | Good. Combines configuration and runtime state. |

### **Three small improvements**

**1. Use&#x20;**`slots=True`**&#x20;(optional)**

You can use:

```
@dataclass(frozen=True, slots=True)
```

This prevents arbitrary attributes from being added to instances and can reduce memory overhead. Not essential for now.

**2. Consider&#x20;**`Enum`**&#x20;vs&#x20;**`StrEnum`

Python's `StrEnum` makes enum members behave like strings:

```
from enum import StrEnumclass ModelStatus(StrEnum):    REGISTERED = "registered"
```

Useful when serializing statuses into API responses or JSON. Your current `Enum` is perfectly valid, though. We can keep it for now.

**3. Think about validation**

Eventually, we should validate that:

- `model_id` isn't empty.
- `path` is a valid path.
- `framework` is supported.

We'll implement this at the registry boundary rather than complicating the data classes prematurely.

## **Next: Step 2.2 — Model Adapter Interface**

Now comes an important architectural concept: **abstraction**.

Suppose Runtiz supports PyTorch and scikit-learn.

Loading a PyTorch model:

```
model = torch.jit.load(path)
```

Loading a scikit-learn model:

```
model = joblib.load(path)
```

Different libraries, different loading mechanisms.

But the registry shouldn't need to know these differences.

Instead, both adapters should follow the same contract:

**BaseModelAdapter**

Common interface

`load(path) → model`

`unload(model) → None`

**PyTorchAdapter**

TorchScript loading

**SklearnAdapter**

Joblib loading

### **Your task: Design the base adapter**

Before coding, think about these three questions:

1. Should `BaseModelAdapter` be an abstract base class (`ABC`)?
2. Should `load()` and `unload()` be abstract methods?
3. Should `load()` return the loaded model object, or should it directly modify `ModelEntry.runtime.model`?

My recommendation is to use `ABC` and return the loaded model object. But I want you to reason through why before implementing it.

One architectural rule worth keeping: adapters should handle framework-specific operations; the registry should own lifecycle state transitions. This separation will matter a lot when we introduce concurrent workloads.