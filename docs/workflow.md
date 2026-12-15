
# **Runtiz — Development Roadmap**

**Overall development plan**

Stage 1 completed

# **8 stages**

A usable MVP first, followed by advanced workload optimization.

1. Foundation and project setup
2. Model registry and lifecycle
3. Inference runtime
4. Workload management
5. Monitoring and observability
6. Workload benchmarking
7. Scheduling and optimization
8. Developer interface and release

## **Stage 1 — Foundation and project setup**

Completed

**Objective:** Establish the project foundation and a clean, extensible Python package.

Steps:

- Create the repository and Python package structure.
- Configure the development environment and dependencies.
- Set up project configuration.
- Define core exceptions.
- Establish the initial architecture documentation.
- Verify package installation and imports.

**Deliverable:** A functioning project scaffold ready for implementation.

You've already completed the bulk of this stage. We don't need to restart it.

## **Stage 2 — Model registry and lifecycle**

**Objective:** Give Runtiz the ability to manage multiple ML models.

Before managing workloads, Runtiz needs to know which models exist, how they are loaded, and what state they're in.

Steps:

1\. Define a standard model representation.

- Model identifier.
- Model location or loading configuration.
- Model framework.
- Model status.
- Loaded model instance.

2\. Implement model registration.

- Register a model.
- Validate its configuration.
- Prevent duplicate registrations.
- Retrieve registered models.

3\. Implement model loading and unloading.

- Load a model into memory.
- Track its lifecycle.
- Unload it safely.
- Handle loading failures.

4\. Implement model inspection.

- List registered models.
- Check model availability.
- Inspect model state.

5\. Introduce model adapters.

- Start with PyTorch.
- Add scikit-learn support.
- Establish a common interface for future frameworks.

**Stage deliverable**

A developer can register multiple models, load them, inspect their status, and unload them through Runtiz.

## **Stage 3 — Inference runtime**

**Objective:** Establish a common execution environment for registered models.

Runtiz should be able to accept inference requests and execute them against the appropriate models.

Steps:

1. Define a standard inference request.
   - Request ID.
   - Target model.
   - Input payload.
   - Submission timestamp.
2. Implement the inference engine.
   - Resolve the requested model.
   - Validate the input.
   - Execute model inference.
   - Return the prediction or result.
3. Implement response handling.
   - Successful execution.
   - Invalid input.
   - Unknown model.
   - Model unavailable.
   - Execution failure.
4. Add execution timing.
   - Record inference start and completion.
   - Calculate execution latency.
   - Associate results with request IDs.
5. Add a basic Python interface.

Example of the intended user experience:

```
runtime = Runtiz()runtime.register("classifier", "./models/classifier")runtime.load("classifier")result = runtime.predict(    model="classifier",    input=data)
```

**Stage deliverable**

Multiple registered models can receive and execute inference requests through one consistent interface.

## **Stage 4 — Workload management**

**Objective:** Coordinate incoming inference requests instead of executing everything independently.

This is where Runtiz starts becoming more than a model execution wrapper.

Steps:

1\. Introduce a request queue.

- Store incoming requests.
- Maintain request states.
- Track waiting and execution times.

2\. Implement request management.

- Request submission.
- Queue insertion.
- Request dispatch.
- Completion and failure handling.

3\. Introduce concurrent execution.

- Worker pool.
- Configurable worker limits.
- Safe execution across multiple requests.
- Concurrency control.

4\. Implement basic queue policies.

- FIFO (First In, First Out).
- Priority-based ordering.

5\. Handle workload failures.

- Request timeouts.
- Queue limits.
- Failed requests.
- Graceful shutdown.

**Stage deliverable**

Runtiz can accept multiple requests, queue them, and execute them concurrently under controlled worker limits.

## **Stage 5 — Monitoring and observability**

**Objective:** Make workload behaviour visible to developers.

Runtiz should help developers understand what is happening inside their runtime.

Steps:

1\. Implement request-level metrics.

- Request count.
- Successful and failed requests.
- Queue waiting time.
- Inference latency.

2\. Implement system-level metrics.

- CPU utilization.
- Memory consumption.
- Worker utilization.
- Active model count.

3\. Introduce model-level metrics.

- Per-model request volume.
- Per-model execution latency.
- Model loading time.
- Model memory footprint, where measurable.

4\. Implement metric aggregation.

- Average latency.
- P50, P95 and P99 latency.
- Throughput.
- Resource consumption over time.

5\. Provide structured logs and runtime inspection.

**Stage deliverable**

Developers can inspect the runtime and understand how their models and requests are using available resources.

## **Stage 6 — Workload benchmarking**

**Objective:** Allow developers to reproduce workloads and evaluate runtime performance.

This is an important part of making Runtiz genuinely useful as a developer tool.

Steps:

1\. Define workload configurations.

- Models involved.
- Request distribution.
- Request rate.
- Input sizes.
- Duration.
- Concurrency level.

2\. Build a workload generator.

- Generate inference requests.
- Simulate different request rates.
- Support concurrent workloads.
- Support mixed-model workloads.

3\. Implement benchmark execution.

- Run a workload.
- Collect metrics.
- Record runtime configuration.
- Save benchmark results.

4\. Implement comparative benchmarking.

- Different concurrency levels.
- Different queue policies.
- Different model combinations.
- Different resource constraints.

5\. Generate benchmark reports.

- Latency distribution.
- Throughput.
- CPU and memory consumption.
- Queue waiting time.
- Failed request rate.

**Stage deliverable**

A developer can define a workload, execute it, and receive a reproducible performance report.

## **Stage 7 — Scheduling and optimization**

Core differentiating research area

**Objective:** Explore better ways of scheduling ML inference workloads under resource constraints.

This is where we move beyond basic request management.

Steps:

1\. Establish baseline scheduling.

- FIFO.
- Priority-based scheduling.
- Measure their behaviour under different workloads.

2\. Study workload characteristics.

- Model execution costs.
- Request arrival patterns.
- Memory requirements.
- Request deadlines.
- Resource contention.

3\. Implement a resource-aware scheduling policy.

- Consider available execution capacity.
- Consider workload characteristics.
- Avoid unnecessarily overwhelming the system.
- Balance latency and throughput.

4\. Introduce workload-aware model lifecycle management.

- Identify inactive models.
- Track memory pressure.
- Explore automatic unloading.
- Explore model reloading when needed.

5\. Evaluate scheduling strategies.

- Compare P95/P99 latency.
- Compare throughput.
- Measure memory consumption.
- Evaluate starvation and fairness.
- Measure scheduling overhead.

6\. Document the results and limitations.

**Stage deliverable**

A working experimental scheduling system with measurable comparisons against baseline policies.

Importantly, we shouldn't assume our resource-aware policy is automatically better. Benchmark results should determine whether it actually provides an improvement.

## **Stage 8 — Developer interface and open-source release**

**Objective:** Make Runtiz accessible to developers beyond the people building it.

Steps:

1\. Build a CLI.

- Initialize projects.
- Register and inspect models.
- Start and stop the runtime.
- Execute workloads.
- Generate reports.

2\. Add an HTTP interface.

- Runtime management.
- Model management.
- Inference requests.
- Runtime metrics.

3\. Package the library.

- Clean installation.
- Dependency management.
- Versioning.
- Configuration handling.

4\. Write documentation.

- Installation guide.
- Quick-start tutorial.
- API reference.
- Workload configuration guide.
- Benchmarking guide.

5\. Add quality checks.

- Unit tests.
- Integration tests.
- Benchmark validation.
- CI workflow.

6\. Prepare the open-source release.

- License.
- Contribution guidelines.
- Issue templates.
- Release notes.
- Example workloads.

**Stage deliverable**

A developer can install Runtiz, register models, run inference workloads, monitor performance, and benchmark different configurations without manually modifying its internals.

# **What should we finish in the first three weeks?**

I would not try to complete all eight stages during your break. The aim is a genuinely usable first release, not a large collection of unfinished features.

## **Three-week MVP plan**

**Week 1 — Core runtime**

Foundation

Stages 2 and 3

- Model registry and lifecycle
- PyTorch and scikit-learn adapters
- Inference execution
- Unified Python interface

**Week 2 — Workload management**

Stages 4 and 5

- Request queue
- Worker pool and concurrency
- FIFO and priority scheduling
- Runtime and request metrics

**Week 3 — Benchmarking and usability**

Stages 6 and selected parts of 8

- Workload definitions
- Benchmark runner
- Performance reports
- Basic CLI
- Documentation and tests

**Stage 7 — Advanced scheduling**

Post-MVP

Begin experimentation once the baseline runtime and benchmark system work. Don't force an advanced scheduling algorithm into the three-week deadline.

# **How we will know Runtiz is actually usable**

By the end of the MVP, a developer should be able to:

- Install Runtiz.
- Register at least two different ML models.
- Send inference requests to both.
- Submit multiple requests concurrently.
- Control how requests are queued and executed.
- Monitor request latency and resource consumption.
- Run a repeatable benchmark.
- Compare the performance of different execution policies.

If these work reliably, we have a real first release.

## **A few scope decisions I'd lock in**

| Area                  | MVP decision                                   |
| --------------------- | ---------------------------------------------- |
| Language              | Python                                         |
| Initial execution     | CPU-first                                      |
| Model frameworks      | PyTorch + scikit-learn                         |
| Interface             | Python SDK + CLI                               |
| API                   | Basic HTTP interface, after core functionality |
| Concurrency           | Worker pool                                    |
| Scheduling            | FIFO + priority                                |
| Monitoring            | Request and system metrics                     |
| Benchmarking          | Local workload runner                          |
| Dashboard             | Not required                                   |
| Distributed execution | Out of scope                                   |

**One architectural principle:** Runtiz should not reinvent model execution. It should provide a common layer for managing inference workloads and make its scheduling and resource-management decisions observable.

My recommendation is to work through these stages sequentially, with a working, tested deliverable at the end of each one. The first task is Stage 2: designing the model registry and model adapter interface. That's the foundation everything else will build upon.