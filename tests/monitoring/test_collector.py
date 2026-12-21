from threading import Thread

import pytest

from runtiz.monitoring import MetricsCollector, MetricsSnapshot
from runtiz.workload import InferenceRequest, RequestStatus


def _make_finished_request(
    *,
    request_id: str,
    submitted: float,
    started: float | None,
    completed: float,
    failed: bool = False,
) -> InferenceRequest:
    request = InferenceRequest(
        model_id="sentiment",
        inputs="data",
        request_id=request_id,
        submitted_monotonic=submitted,
        started_at=started,
        completed_at=completed,
        status=RequestStatus.FAILED if failed else RequestStatus.COMPLETED,
        result=None if failed else "ok",
        error="boom" if failed else None,
    )
    return request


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


def test_record_completed_and_failed_requests_aggregates_metrics() -> None:
    collector = MetricsCollector()

    # req-1: wait=0.2, inference=0.3, total=0.5 (completed)
    r1 = _make_finished_request(
        request_id="req-1", submitted=10.0, started=10.2, completed=10.5
    )
    # req-2: wait=0.4, inference=0.1, total=0.5 (completed)
    r2 = _make_finished_request(
        request_id="req-2", submitted=20.0, started=20.4, completed=20.5
    )
    # req-3: wait=0.3, inference=0.5, total=0.8 (failed)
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


def test_duplicate_request_is_ignored_without_double_counting() -> None:
    collector = MetricsCollector()
    req = _make_finished_request(
        request_id="dup-1", submitted=1.0, started=1.1, completed=1.4
    )

    collector.record_request(req)
    collector.record_request(req)

    assert collector.total_requests == 1
    assert collector.completed_requests == 1
    assert collector.total_queue_wait == pytest.approx(0.1)
    assert collector.total_inference_time == pytest.approx(0.3)
    assert collector.total_request_time == pytest.approx(0.4)


@pytest.mark.parametrize("status", [RequestStatus.PENDING, RequestStatus.RUNNING])
def test_incomplete_request_is_rejected(status: RequestStatus) -> None:
    collector = MetricsCollector()
    req = InferenceRequest(model_id="sentiment", inputs="hi", status=status)

    with pytest.raises(ValueError):
        collector.record_request(req)

    assert collector.total_requests == 0


def test_missing_timings_are_rejected_and_not_marked_recorded() -> None:
    collector = MetricsCollector()

    # Completed request missing started_at (simulates skipped mark_running())
    invalid_req = _make_finished_request(
        request_id="req-missing-start",
        submitted=10.0,
        started=None,
        completed=10.5,
    )

    with pytest.raises(ValueError, match="missing required timing measurements"):
        collector.record_request(invalid_req)

    assert collector.total_requests == 0

    # Because validation ran before recording request_id, fixing timings allows recording
    invalid_req.started_at = 10.2
    collector.record_request(invalid_req)

    snap = collector.snapshot()
    assert snap.total_requests == 1
    assert snap.completed_requests == 1
    assert snap.avg_queue_wait == pytest.approx(0.2)
    assert snap.avg_inference_latency == pytest.approx(0.3)
    assert snap.avg_total_latency == pytest.approx(0.5)


def test_reset_clears_metrics_and_allows_re_recording() -> None:
    collector = MetricsCollector()
    req = _make_finished_request(
        request_id="r-1", submitted=1.0, started=1.1, completed=1.3
    )

    collector.record_request(req)
    assert collector.total_requests == 1

    collector.reset()
    assert collector.total_requests == 0
    assert collector.total_request_time == 0.0

    collector.record_request(req)
    assert collector.total_requests == 1


def test_collector_is_thread_safe_under_concurrent_recording() -> None:
    collector = MetricsCollector()
    num_threads = 8
    per_thread = 50

    def worker(worker_idx: int) -> None:
        for i in range(per_thread):
            req = _make_finished_request(
                request_id=f"w{worker_idx}-r{i}",
                submitted=0.0,
                started=0.1,
                completed=0.3,
                failed=(i % 5 == 0),
            )
            # Record twice per request to stress concurrent deduplication too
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

    snap = collector.snapshot()
    assert snap.total_requests == expected_total
    assert snap.failed_requests == expected_failed
    assert snap.completed_requests == expected_completed
    assert snap.total_queue_wait == pytest.approx(expected_total * 0.1)
    assert snap.total_inference_time == pytest.approx(expected_total * 0.2)
    assert snap.total_request_time == pytest.approx(expected_total * 0.3)
    assert snap.success_rate == pytest.approx(expected_completed / expected_total)
