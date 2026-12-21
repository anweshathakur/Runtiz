Let's get into Stage 5. This is where Runtiz starts becoming **observable**.

So far, Runtiz can register models, execute inference, queue requests, schedule them and manage concurrent workers.

But there's a problem: we don't actually know how well the system is performing.

For example:

- Is one model taking significantly longer than another?
- Are requests spending too much time waiting in the queue?
- Are our workers being utilised efficiently?
- Is throughput improving when we increase the worker count?
- Are we running out of memory?

Stage 5 answers these questions.

# **Stage 5 — Monitoring & Observability**

**Goal:** Build an internal metrics system that collects, stores and exposes information about Runtiz's execution.

Think of it as giving Runtiz the ability to understand its own behaviour.

## **1. What exactly will we measure?**

Let's divide metrics into four categories.

**A. Request performance**

How long does each inference request take?

- Inference latency
- Total request latency
- Queue waiting time

**B. Workload performance**

How much work can Runtiz handle?

- Throughput (requests per second)
- Total requests processed
- Successful requests
- Failed requests
- Pending requests

**C. Worker performance**

How effectively are workers being used?

- Active workers
- Idle workers
- Requests currently being processed
- Worker utilisation

**D. System resources**

What resources is Runtiz consuming?

- CPU utilisation
- Memory usage
- Potential memory pressure

### **A few important metrics explained**

**Inference latency:** Time spent executing the actual model prediction.

**Queue wait time:** Time between request submission and execution starting.

**Total request latency:** Time between submission and completion.

\\[ T\_{\text{total}} = T\_{\text{queue}} + T\_{\text{inference}} \\]

**Throughput:** Number of completed requests per unit of time.

\\[ \text{Throughput} = \frac{\text{Completed requests}}{\text{Elapsed time}} \\]

These measurements will become especially useful in Stage 6, when we benchmark different workload configurations.

## **2. Breakdown of implementation**

I'd split Stage 5 into six steps.

### **5.1 — Request-level timing**

First, we need to measure individual requests.

Currently, your `InferenceRequest` has:

```
submitted_atstatusresulterror
```

We'll extend it with timestamps:

```
started_atcompleted_at
```

Then we'll calculate:

- Queue wait time = `started_at - submitted_at`
- Inference latency = `completed_at - started_at`
- Total latency = `completed_at - submitted_at`

We'll use `time.perf_counter()` for duration measurements because it's better suited to measuring elapsed time than `time.time()`.

**Deliverable:** Every completed or failed request has measurable timing information.

### **5.2 — MetricsCollector**

Create:

`runtiz/monitoring/collector.py`

This will be the central component responsible for collecting metrics.

It will maintain information such as:

```
total_requestssuccessful_requestsfailed_requestspending_requestscompleted_requests
```

It will also collect latency measurements and throughput information.

One important design decision: multiple workers can update metrics simultaneously, so our collector needs thread-safe updates using locks.

**Deliverable:** A central metrics collector that safely tracks workload statistics.

### **5.3 — Per-model metrics**

We shouldn't only measure Runtiz as a whole.

Suppose you have three models:

| Model          | Avg inference latency |
| -------------- | --------------------- |
| Sentiment      | 12 ms                 |
| Classification | 35 ms                 |
| Embeddings     | 80 ms                 |

You should be able to identify which model is contributing most to inference latency.

We'll track metrics grouped by `model_id`.

**Deliverable:** Global and per-model performance statistics.

### **5.4 — Worker metrics**

We'll extend worker instrumentation to track:

- Number of active workers.
- Number of idle workers.
- Number of requests each worker has processed.
- Current worker activity.

This will help us understand whether adding more workers actually improves execution.

**Deliverable:** WorkerPool exposes its execution state.

### **5.5 — System resource monitoring**

We'll monitor:

- CPU utilisation.
- Memory usage.
- Process memory consumption.

We can use `psutil` for this.

This can be an optional dependency rather than something required for basic inference.

**Deliverable:** Runtiz can report the resources consumed by its process and the machine.

### **5.6 — Unified metrics interface**

Finally, we connect everything.

The developer should eventually be able to do something like:

```
runtime.metrics.get_summary()runtime.metrics.get_model_metrics("sentiment")runtime.metrics.get_worker_metrics()runtime.metrics.get_system_metrics()
```

The actual implementation will be backed by the collector and monitoring components.

**Deliverable:** One clean interface for inspecting Runtiz's performance.

## **3. How the components will connect**

Here's the architecture I have in mind:

**WorkloadManager**

Receives and submits requests

**RequestQueue**

Queue timing

**WorkerPool**

Worker activity

**MetricsCollector**

Receives timing, request and worker metrics

**Metrics API**

Exposes statistics to developers

We'll keep monitoring separate from inference execution. Collecting metrics should not unnecessarily complicate the model adapters or prediction logic.

## **4. Testing strategy**

We'll write tests for:

1. Correct latency calculations.
2. Concurrent metric updates from multiple workers.
3. Accurate success and failure counts.
4. Correct per-model aggregation.
5. Throughput calculations.
6. Worker utilisation.
7. System metrics retrieval.
8. Integration: submit requests, execute inference and verify the collected metrics.

We'll use fake models and controlled delays where necessary so tests aren't dependent on unpredictable real inference times.

## **5. What we're deliberately NOT building**

For this MVP:

- No Grafana or Prometheus integration.
- No live dashboard.
- No distributed monitoring.
- No persistent metrics database.
- No automatic worker scaling.

We'll keep metrics in memory and expose them through Python interfaces. Exporting metrics or building a dashboard can come later.

## **6. Why Stage 5 matters for the bigger project**

This is probably the most important connection between Stages 5, 6 and 7:

1. **Stage 5 — Observe**

   Measure latency, throughput, resource consumption and worker activity.
2. **Stage 6 — Benchmark**

   Run controlled workloads and compare different configurations.
3. **Stage 7 — Optimize**

   Use measured performance to make better scheduling and resource-management decisions.

For example, Stage 5 tells us that increasing workers from 2 to 8 increases memory usage significantly but barely improves throughput.

Stage 6 lets us reproduce and compare that result.

Stage 7 can eventually use this information to recommend a better configuration.

**That's the progression I want for Runtiz: observe → measure → optimize.**

### **Your Stage 5 roadmap**

| Step | Task                       | Status   |
| ---- | -------------------------- | -------- |
| 5.1  | Request-level timing       | Upcoming |
| 5.2  | MetricsCollector           | Upcoming |
| 5.3  | Per-model metrics          | Upcoming |
| 5.4  | Worker metrics             | Upcoming |
| 5.5  | System resource monitoring | Upcoming |
| 5.6  | Unified metrics interface  | Upcoming |

My recommendation is to start with **5.1 only**. We'll modify `InferenceRequest` and `Worker.process()` to capture timestamps, write tests, and understand the timing measurements before building the collector.

No need to rush into all six steps at once.