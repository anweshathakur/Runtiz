import time

import pytest

from runtiz.workload import InferenceRequest, RequestStatus


def test_new_request_has_no_timings() -> None:
    request = InferenceRequest(model_id="sentiment", inputs="hello")

    assert request.status is RequestStatus.PENDING
    assert request.started_at is None
    assert request.completed_at is None
    assert request.queue_wait_time is None
    assert request.inference_latency is None
    assert request.total_latency is None


def test_running_request_exposes_only_queue_wait_time() -> None:
    request = InferenceRequest(model_id="sentiment", inputs="hello")
    time.sleep(0.02)

    request.mark_running()

    assert request.status is RequestStatus.RUNNING
    assert request.started_at is not None
    assert request.completed_at is None
    assert request.queue_wait_time is not None
    assert request.queue_wait_time >= 0.015
    assert request.inference_latency is None
    assert request.total_latency is None


def test_completed_request_exposes_all_three_timings() -> None:
    request = InferenceRequest(model_id="sentiment", inputs="hello")
    time.sleep(0.02)
    request.mark_running()
    time.sleep(0.03)
    request.mark_completed({"label": "positive"})

    assert request.status is RequestStatus.COMPLETED
    assert request.queue_wait_time is not None
    assert request.inference_latency is not None
    assert request.total_latency is not None
    assert request.queue_wait_time >= 0.015
    assert request.inference_latency >= 0.025
    assert request.total_latency == pytest.approx(
        request.queue_wait_time + request.inference_latency,
        rel=1e-6,
    )


def test_failed_request_after_start_exposes_all_three_timings() -> None:
    request = InferenceRequest(model_id="sentiment", inputs="bad")
    time.sleep(0.015)
    request.mark_running()
    time.sleep(0.02)
    request.mark_failed("inference failed")

    assert request.status is RequestStatus.FAILED
    assert request.completed_at is not None
    assert request.queue_wait_time is not None
    assert request.inference_latency is not None
    assert request.total_latency is not None
    assert request.queue_wait_time >= 0.01
    assert request.inference_latency >= 0.015
    assert request.total_latency == pytest.approx(
        request.queue_wait_time + request.inference_latency,
        rel=1e-6,
    )


def test_uncompleted_request_returns_none_for_inference_and_total_latency() -> None:
    pending = InferenceRequest(model_id="sentiment", inputs="a")
    assert pending.inference_latency is None
    assert pending.total_latency is None

    running = InferenceRequest(model_id="sentiment", inputs="b")
    running.mark_running()
    assert running.inference_latency is None
    assert running.total_latency is None


def test_failed_request_before_start_exposes_only_total_latency() -> None:
    request = InferenceRequest(model_id="sentiment", inputs="rejected")
    time.sleep(0.01)
    request.mark_failed("rejected before execution")

    assert request.status is RequestStatus.FAILED
    assert request.queue_wait_time is None
    assert request.inference_latency is None
    assert request.total_latency is not None
    assert request.total_latency >= 0.005
