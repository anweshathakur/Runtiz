# **Runtiz**

### **Understand. Manage. Optimize. ML workloads.**

## **1. What is Runtiz?**

Runtiz is an open-source developer tool designed to help developers manage, understand, and optimize machine learning inference workloads on resource-constrained machines.

As machine learning applications grow, developers increasingly work with multiple models within a single application. These models may serve different purposes, receive requests at different rates, and compete for limited system resources such as CPU, memory, and execution time.

Managing these workloads efficiently can become difficult, particularly when running locally or on machines without dedicated inference infrastructure.

Runtiz aims to simplify this process by providing a unified environment where developers can run multiple ML models, manage incoming inference requests, monitor resource consumption, and experiment with different execution strategies.

**In simple terms, Runtiz helps developers understand what happens when multiple ML models compete for the same computing resources and gives them tools to manage that competition.**

## **2. The problem Runtiz addresses**

Running an individual machine learning model is relatively straightforward. Managing several models simultaneously introduces a different set of challenges.

Consider a developer building an AI application that uses:

- A text classification model.
- An embedding model.
- An image recognition model.
- A semantic reranking model.

All four models may need to operate within the same application and share the available system resources.

This creates several challenges:

**Resource contention:** Multiple models compete for limited CPU and memory resources, potentially affecting each other's performance.

**Inference latency:** Requests may experience delays because other workloads are occupying available execution capacity.

**Model lifecycle management:** Keeping every model loaded can consume significant memory, while repeatedly loading and unloading models introduces additional latency.

**Concurrent execution:** Incoming requests need to be coordinated so that the system uses available resources efficiently without becoming overloaded.

**Performance visibility:** Developers need to understand how their workloads behave under different request volumes, resource constraints, and execution configurations.

Runtiz is intended to bring these concerns into one manageable environment.

## **3. What does Runtiz offer?**

Runtiz revolves around five core capabilities.

### **3.1 Unified model management**

Runtiz provides a centralized way to work with multiple machine learning models within a single runtime.

Developers should be able to register models, manage their availability, inspect their status, and control their lifecycle without having to manage each model independently.

### **3.2 Inference workload management**

Runtiz provides a common environment for handling inference requests across registered models.

Rather than treating every request as an isolated execution, it considers how requests interact with one another and compete for available resources.

### **3.3 Intelligent workload scheduling**

Runtiz explores different ways of deciding which inference requests should execute and when.

The objective is to make better use of available computing resources while balancing competing performance requirements.

This includes investigating scheduling strategies based on request priority, resource availability, workload characteristics, and latency requirements.

### **3.4 Resource and performance monitoring**

Runtiz gives developers visibility into how their inference workloads behave.

This includes information such as:

- Request latency and throughput.
- Queue waiting time.
- CPU and memory consumption.
- Model loading and unloading behaviour.
- Execution concurrency.
- Performance under varying workload conditions.

The goal is to help developers identify bottlenecks and understand the trade-offs involved in different execution strategies.

### **3.5 Workload benchmarking and optimization**

Runtiz allows developers to evaluate their inference workloads under different conditions.

Developers can experiment with request volumes, concurrent execution, model configurations, and scheduling strategies to understand how these choices affect overall performance.

Rather than relying on assumptions, they can compare measurable results and make informed decisions about their runtime configuration.

## **4. Who is Runtiz for?**

Runtiz is intended primarily for:

- **ML developers** working with multiple models within a single application.
- **AI engineers** building local or resource-constrained inference pipelines.
- **Independent developers and researchers** experimenting with model execution and workload optimization.
- **Open-source contributors** interested in machine learning infrastructure, scheduling, concurrency, and systems engineering.

It is particularly relevant to developers who want more visibility and control over their local ML inference workloads without immediately introducing heavyweight infrastructure.

## **5. What makes Runtiz different?**

Runtiz is not intended to be another machine learning model or a replacement for established inference engines.

Its focus is on the workload-management problem surrounding model inference.

Existing inference infrastructure provides capabilities for serving models, batching requests, and managing execution. Runtiz aims to explore a more accessible, developer-oriented environment for understanding and experimenting with how multiple models share constrained resources.

Its emphasis is on three things:

1. **Accessibility:** Making workload management and performance experimentation approachable for developers.
2. **Visibility:** Making resource contention, execution behaviour, and performance trade-offs easier to understand.
3. **Experimentation:** Providing an environment to compare scheduling and resource-management strategies.

Runtiz will need to establish its specific advantages through implementation, benchmarking, and comparison with existing solutions.

## **6. Project vision**

The long-term vision for Runtiz is to become a lightweight, extensible open-source environment for local ML inference workload management.

It should allow developers not only to execute multiple models but also to understand how their applications behave under different resource constraints and optimize their execution accordingly.

Over time, Runtiz can explore more advanced capabilities, including adaptive scheduling, workload-aware model lifecycle management, memory optimization, and automated execution configuration.

The broader ambition is to make ML workload management less of a black box and give developers greater control over the infrastructure behind their AI applications.

**Runtiz is built around one central idea:**

*Running multiple ML models is one problem. Making them work efficiently together is another.*

Runtiz exists to tackle the second.