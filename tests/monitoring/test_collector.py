from dataclasses import FrozenInstanceError
from threading import Thread

import pytest

from runtiz.monitoring import MetricsCollector, MetricsSnapshot, ModelMetricsSnapshot
from runtiz.workload import InferenceRequest, RequestStatus


def _make_finished_request(
    *,
    request_id: str,
    submitted: float,
    started: float | None,
    completed: float,
    model_id: str = "sentiment",
    failed: bool = False,
) -> InferenceRequest:
    return InferenceRequest(
        model_id=model_id,
        inputs="data",
        request_id=request_id,
        submitted_monotonic=submitted,
        started_at=started,
        completed_at=completed,
        status=RequestStatus.FAILED if failed else RequestStatus.COMPLETED,
        result=None if failed else "ok",
        error="boom" if failed else None,
    )


def test_empty_collector_returns_zero_defaults() -> None:
    collector = MetricsCollector()

    assert collector.total_requests == 0
    assert collector.completed_requests == 0
    assert collector.failed_requests == 0
    assert collector.total_queue_wait == 0.0
    assert collector.total_inference_time == 0.0
    assert collector.total_request_time == 0.0
    assert collector.avg_queue_wait == 0.0
    assert collector.avg_inference_latency == 0.0
    assert collector.avg_total_latency == 0.0
    assert collector.success_rate == 0.0

    snap = collector.snapshot()
    assert isinstance(snap, MetricsSnapshot)
    assert snap.total_requests == 0
    assert snap.success_rate == 0.0


def test_first_request_for_model_creates_metrics_state() -> None:
    collector = MetricsCollector()
    req = _make_finished_request(
        request_id="first-1",
        model_id="sentiment",
        submitted=1.0,
        started=1.2,
        completed=1.5,
    )

    collector.record_request(req)

    metrics = collector.get_model_metrics("sentiment")
    assert isinstance(metrics, ModelMetricsSnapshot)
    assert metrics.model_id == "sentiment"
    assert metrics.total_requests == 1
    assert metrics.completed_requests == 1
    assert metrics.failed_requests == 0
    assert metrics.total_queue_wait == pytest.approx(0.2)
    assert metrics.total_inference_time == pytest.approx(0.3)
    assert metrics.total_request_time == pytest.approx(0.5)
    assert metrics.avg_queue_wait == pytest.approx(0.2)
    assert metrics.avg_inference_latency == pytest.approx(0.3)
    assert metrics.avg_total_latency == pytest.approx(0.5)
    assert metrics.success_rate == pytest.approx(1.0)


def test_record_completed_and_failed_requests_aggregates_metrics() -> None:
    collector = MetricsCollector()

    r1 = _make_finished_request(
        request_id="req-1", submitted=10.0, started=10.2, completed=10.5
    )
    r2 = _make_finished_request(
        request_id="req-2", submitted=20.0, started=20.4, completed=20.5
    )
    r3 = _make_finished_request(
        request_id="req-3",
        submitted=30.0,
        started=30.3,
        completed=30.8,
        failed=True,
    )

    for req in (r1, r2, r3):
        collector.record_request(req)

    snap = collector.snapshot()
    assert snap.total_requests == 3
    assert snap.completed_requests == 2
    assert snap.failed_requests == 1
    assert snap.total_queue_wait == pytest.approx(0.9)
    assert snap.total_inference_time == pytest.approx(0.9)
    assert snap.total_request_time == pytest.approx(1.8)
    assert snap.avg_queue_wait == pytest.approx(0.3)
    assert snap.avg_inference_latency == pytest.approx(0.3)
    assert snap.avg_total_latency == pytest.approx(0.6)
    assert snap.success_rate == pytest.approx(2 / 3)


def test_duplicate_request_is_ignored_globally_and_per_model() -> None:
    collector = MetricsCollector()
    req = _make_finished_request(
        request_id="dup-1",
        model_id="classifier",
        submitted=1.0,
        started=1.1,
        completed=1.4,
    )

    collector.record_request(req)
    collector.record_request(req)

    assert collector.total_requests == 1
    assert collector.completed_requests == 1
    assert collector.total_queue_wait == pytest.approx(0.1)
    assert collector.total_inference_time == pytest.approx(0.3)
    assert collector.total_request_time == pytest.approx(0.4)

    model_snap = collector.get_model_metrics("classifier")
    assert model_snap.total_requests == 1
    assert model_snap.completed_requests == 1
    assert model_snap.total_inference_time == pytest.approx(0.3)


@pytest.mark.parametrize("status", [RequestStatus.PENDING, RequestStatus.RUNNING])
def test_incomplete_request_is_rejected(status: RequestStatus) -> None:
    collector = MetricsCollector()
    req = InferenceRequest(model_id="sentiment", inputs="hi", status=status)

    with pytest.raises(ValueError):
        collector.record_request(req)

    assert collector.total_requests == 0


def test_missing_timings_are_rejected_and_not_marked_recorded() -> None:
    collector = MetricsCollector()

    invalid_req = _make_finished_request(
        request_id="req-missing-start",
        submitted=10.0,
        started=None,
        completed=10.5,
    )

    with pytest.raises(ValueError, match="missing required timing measurements"):
        collector.record_request(invalid_req)

    assert collector.total_requests == 0

    invalid_req.started_at = 10.2
    collector.record_request(invalid_req)

    snap = collector.snapshot()
    assert snap.total_requests == 1
    assert snap.completed_requests == 1
    assert snap.avg_queue_wait == pytest.approx(0.2)
    assert snap.avg_inference_latency == pytest.approx(0.3)
    assert snap.avg_total_latency == pytest.approx(0.5)


def test_per_model_metrics_keeps_models_separate_and_matches_global_invariants() -> None:
    collector = MetricsCollector()

    # sentiment: 2 completed, 1 failed (inference latencies: 0.1, 0.2, 0.3 -> avg 0.2)
    collector.record_request(
        _make_finished_request(
            request_id="s-1", model_id="sentiment", submitted=0.0, started=0.05, completed=0.15
        )
    )
    collector.record_request(
        _make_finished_request(
            request_id="s-2", model_id="sentiment", submitted=1.0, started=1.05, completed=1.25
        )
    )
    collector.record_request(
        _make_finished_request(
            request_id="s-3",
            model_id="sentiment",
            submitted=2.0,
            started=2.05,
            completed=2.35,
            failed=True,
        )
    )

    # embeddings: 2 completed (inference latencies: 0.4, 0.6 -> avg 0.5)
    collector.record_request(
        _make_finished_request(
            request_id="e-1", model_id="embeddings", submitted=0.0, started=0.1, completed=0.5
        )
    )
    collector.record_request(
        _make_finished_request(
            request_id="e-2", model_id="embeddings", submitted=1.0, started=1.1, completed=1.7
        )
    )

    # classifier: 1 failed (inference latency: 0.25)
    collector.record_request(
        _make_finished_request(
            request_id="c-1",
            model_id="classifier",
            submitted=3.0,
            started=3.05,
            completed=3.30,
            failed=True,
        )
    )

    sentiment = collector.get_model_metrics("sentiment")
    embeddings = collector.get_model_metrics("embeddings")
    classifier = collector.get_model_metrics("classifier")

    assert sentiment.total_requests == 3
    assert sentiment.completed_requests == 2
    assert sentiment.failed_requests == 1
    assert sentiment.avg_queue_wait == pytest.approx(0.05)
    assert sentiment.avg_inference_latency == pytest.approx(0.2)
    assert sentiment.avg_total_latency == pytest.approx(0.25)
    assert sentiment.success_rate == pytest.approx(2 / 3)

    assert embeddings.total_requests == 2
    assert embeddings.completed_requests == 2
    assert embeddings.failed_requests == 0
    assert embeddings.avg_queue_wait == pytest.approx(0.1)
    assert embeddings.avg_inference_latency == pytest.approx(0.5)
    assert embeddings.avg_total_latency == pytest.approx(0.6)
    assert embeddings.success_rate == pytest.approx(1.0)

    assert classifier.total_requests == 1
    assert classifier.completed_requests == 0
    assert classifier.failed_requests == 1
    assert classifier.avg_inference_latency == pytest.approx(0.25)
    assert classifier.success_rate == pytest.approx(0.0)

    global_snap = collector.snapshot()
    all_models = collector.get_all_model_metrics()
    assert set(all_models.keys()) == {"sentiment", "embeddings", "classifier"}
    assert global_snap.total_requests == sum(m.total_requests for m in all_models.values())
    assert global_snap.completed_requests == sum(
        m.completed_requests for m in all_models.values()
    )
    assert global_snap.failed_requests == sum(m.failed_requests for m in all_models.values())


def test_unknown_model_id_raises_key_error() -> None:
    collector = MetricsCollector()

    with pytest.raises(KeyError):
        collector.get_model_metrics("unknown-model")


def test_per_model_snapshot_is_immutable() -> None:
    collector = MetricsCollector()
    collector.record_request(
        _make_finished_request(
            request_id="imm-1", model_id="classifier", submitted=0.0, started=0.1, completed=0.2
        )
    )

    metrics = collector.get_model_metrics("classifier")

    with pytest.raises(FrozenInstanceError):
        metrics.total_requests = 999  # type: ignore[misc]


def test_reset_clears_global_and_per_model_metrics() -> None:
    collector = MetricsCollector()
    req = _make_finished_request(
        request_id="r-1", model_id="sentiment", submitted=1.0, started=1.1, completed=1.3
    )

    collector.record_request(req)
    assert collector.total_requests == 1
    assert collector.get_model_metrics("sentiment").total_requests == 1

    collector.reset()
    assert collector.total_requests == 0
    assert collector.total_request_time == 0.0
    assert collector.get_all_model_metrics() == {}
    with pytest.raises(KeyError):
        collector.get_model_metrics("sentiment")

    collector.record_request(req)
    assert collector.total_requests == 1
    assert collector.get_model_metrics("sentiment").total_requests == 1


def test_concurrent_multi_model_recording_preserves_global_and_model_invariants() -> None:
    collector = MetricsCollector()
    model_ids = ["sentiment", "embeddings", "classifier"]
    num_threads = 9
    per_thread = 60

    def worker(worker_idx: int) -> None:
        model_id = model_ids[worker_idx % len(model_ids)]
        for i in range(per_thread):
            req = _make_finished_request(
                request_id=f"w{worker_idx}-r{i}",
                model_id=model_id,
                submitted=0.0,
                started=0.1,
                completed=0.3,
                failed=(i % 5 == 0),
            )
            # Record twice per request to stress concurrent deduplication
            collector.record_request(req)
            collector.record_request(req)

    threads = [Thread(target=worker, args=(idx,)) for idx in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    expected_total = num_threads * per_thread
    expected_failed = num_threads * (per_thread // 5)
    expected_completed = expected_total - expected_failed

    global_snap = collector.snapshot()
    all_models = collector.get_all_model_metrics()

    assert global_snap.total_requests == expected_total
    assert global_snap.failed_requests == expected_failed
    assert global_snap.completed_requests == expected_completed
    assert global_snap.total_queue_wait == pytest.approx(expected_total * 0.1)
    assert global_snap.total_inference_time == pytest.approx(expected_total * 0.2)
    assert global_snap.total_request_time == pytest.approx(expected_total * 0.3)
    assert global_snap.success_rate == pytest.approx(expected_completed / expected_total)

    assert set(all_models.keys()) == set(model_ids)
    for model_id in model_ids:
        m = collector.get_model_metrics(model_id)
        assert m.total_requests == expected_total // len(model_ids)
        assert m.failed_requests == expected_failed // len(model_ids)
        assert m.completed_requests == expected_completed // len(model_ids)

    assert global_snap.total_requests == sum(m.total_requests for m in all_models.values())
    assert global_snap.completed_requests == sum(
        m.completed_requests for m in all_models.values()
    )
    assert global_snap.failed_requests == sum(m.failed_requests for m in all_models.values())
