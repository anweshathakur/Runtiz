Stage 3 is where Runtiz starts doing something useful: **running inference on registered models.**

So far, you've built the infrastructure to register, load, inspect and unload models. Now we're going to make those models actually accept input and return predictions.

# **Stage 3 — Inference Runtime**

Next development stage

## **1. What are we building?**

Imagine you've registered two models:

```
Runtiz
│
├── sentiment-model
│   └── Framework: sklearn
│
└── image-classifier
    └── Framework: PyTorch
```

You should be able to do something like:

```
result = registry.predict(    model_id="sentiment-model",    inputs=["This product is amazing!"])
```

And get a prediction back.

Similarly:

```
result = registry.predict(    model_id="image-classifier",    inputs=image_tensor)
```

The important part: **the caller shouldn't need to know which framework the model uses.**

Runtiz handles that internally.

## **2. What needs to be implemented?**

I'd split Stage 3 into four steps.

1. **Step 3.1 — Inference adapter interface**

   Define a common `predict()` interface for executing inference.

   Both PyTorch and sklearn need framework-specific prediction implementations.
2. **Step 3.2 — Inference execution**

   Implement actual model execution:
   - PyTorch: inference mode and model invocation.
   - sklearn: `predict()` method.
   - Input and output handling.
3. **Step 3.3 — Registry integration**

   Add a public inference method to the registry.

   It should validate model existence and lifecycle state, retrieve the loaded model, select the correct adapter and execute inference.
4. **Step 3.4 — Error handling and tests**

   Handle:
   - Model not found.
   - Model not loaded.
   - Invalid inputs.
   - Framework execution errors.
   - Successful predictions.

## **3. Proposed architecture**

One architectural decision: I'd keep inference separate from model lifecycle operations.

Your current architecture:

**ModelRegistry**

Registration · Loading · Unloading

**PyTorchAdapter**

**SklearnAdapter**

Proposed architecture:

**ModelRegistry**

Model lifecycle and lookup

**InferenceEngine**

Coordinates inference execution

**PyTorchAdapter**

**SklearnAdapter**

The `InferenceEngine` is a separate component responsible for coordinating prediction execution. The registry remains responsible for model lifecycle.

For the MVP, we can keep the public API convenient by exposing inference through the registry while delegating execution to the engine.

## **4. Suggested project structure**

```
runtiz/
├── core/
│   └── exceptions.py
│
├── registry/
│   ├── adapters/
│   │   ├── base.py
│   │   ├── pytorch.py
│   │   └── sklearn.py
│   ├── model_entry.py
│   └── model_registry.py
│
├── runtime/
│   ├── inference.py
│   └── ...
│
└── tests/
    ├── test_registry.py
    └── test_inference.py
```

## **5. What should the final output look like?**

By the end of Stage 3, a developer should be able to:

```
registry = ModelRegistry()registry.register(    model_id="sentiment",    path="models/sentiment.joblib",    framework=Framework.SKLEARN)registry.load("sentiment")result = registry.predict(    model_id="sentiment",    inputs=["I love this product"])print(result)
```

The output would contain the model's prediction, returned in the format produced by the underlying estimator.

We'll also define a consistent inference result structure later, rather than forcing every model's output into the same data type.

