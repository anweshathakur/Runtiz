# Runtiz

**A lightweight experimental ML inference runtime.**

Runtiz explores the systems behind efficient machine learning inference — from model lifecycle management and request scheduling to dynamic batching and concurrent execution.

Rather than building another ML application, Runtiz focuses on the infrastructure that makes model serving work.

---

## What is Runtiz?

Running an ML model is only one part of inference. Managing incoming requests, coordinating execution, handling workloads and measuring performance are equally important.

Runtiz is an attempt to understand and engineer that execution layer.

The project aims to provide a modular runtime that can:

- Manage model registration, loading and unloading.
- Accept and manage incoming inference requests.
- Schedule requests for efficient execution.
- Group compatible requests through dynamic batching.
- Coordinate concurrent execution using worker pools.
- Measure latency, throughput and runtime performance.

## Architecture

```text
                 Python SDK / HTTP API
                          |
                     Core Runtime
                          |
             +------------+------------+
             |            |            |
          Registry    Scheduler    Monitoring
             |            |
             |       Request Queue
             |            |
             |      Batch Scheduler
             |            |
             +------- Worker Pool
                          |
                   Inference Engine
                          |
                     ML Backend
```

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python |
| Model execution | PyTorch |
| Numerical operations | NumPy |
| API layer | FastAPI |
| Concurrency | Python threading / asyncio |
| Testing | pytest |


## Project Status

**Early development.**

Runtiz is currently being developed as a CPU-first experimental runtime. Features and interfaces are subject to change as the architecture evolves.

## Design Goals

- Modular and extensible architecture.
- Explicit control over inference execution.
- Experimentation with scheduling and batching strategies.
- Transparent performance measurements.
- Understanding systems-level trade-offs in ML inference.

---

*Built to explore the systems behind ML inference.*