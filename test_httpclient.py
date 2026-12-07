import logging

import pytest
import requests
from requests_mock import Mocker

from httpclient import fetch_json, retry_with_backoff

URL = "https://api.example.com/data"


def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("httpclient.time.sleep", lambda _seconds: None)


def test_fetch_json_success(requests_mock: Mocker) -> None:
    requests_mock.get(URL, json={"ok": True, "items": [1, 2, 3]})

    assert fetch_json(URL) == {"ok": True, "items": [1, 2, 3]}


def test_fetch_json_raises_on_error(requests_mock: Mocker) -> None:
    requests_mock.get(URL, status_code=500)

    with pytest.raises(requests.HTTPError):
        fetch_json(URL)


@pytest.mark.parametrize("status_code", [429, 502, 503, 504])
def test_fetch_json_retries_transient_status_then_succeeds(
    requests_mock: Mocker,
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
) -> None:
    _no_sleep(monkeypatch)
    requests_mock.get(
        URL,
        [{"status_code": status_code}, {"json": {"ok": True}}],
    )

    assert fetch_json(URL) == {"ok": True}
    assert requests_mock.call_count == 2


def test_fetch_json_retries_timeout_then_succeeds(
    requests_mock: Mocker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _no_sleep(monkeypatch)
    requests_mock.get(
        URL,
        [{"exc": requests.Timeout("timed out")}, {"json": {"ok": True}}],
    )

    assert fetch_json(URL) == {"ok": True}
    assert requests_mock.call_count == 2


def test_fetch_json_stops_after_default_max_attempts(
    requests_mock: Mocker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _no_sleep(monkeypatch)
    requests_mock.get(URL, status_code=503)

    with pytest.raises(requests.HTTPError):
        fetch_json(URL)

    assert requests_mock.call_count == 3


@pytest.mark.parametrize("status_code", [400, 401, 403, 404, 422, 500])
def test_non_transient_status_is_not_retried(
    requests_mock: Mocker,
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
) -> None:
    slept: list[float] = []
    monkeypatch.setattr("httpclient.time.sleep", slept.append)
    requests_mock.get(URL, status_code=status_code)

    with pytest.raises(requests.HTTPError):
        fetch_json(URL)

    assert requests_mock.call_count == 1
    assert slept == []


def test_unrelated_exception_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    slept: list[float] = []
    monkeypatch.setattr("httpclient.time.sleep", slept.append)
    calls = 0

    @retry_with_backoff(max_attempts=4)
    def boom() -> None:
        nonlocal calls
        calls += 1
        raise ValueError("bad request payload")

    with pytest.raises(ValueError, match="bad request payload"):
        boom()

    assert calls == 1
    assert slept == []


def test_max_attempts_is_configurable(
    requests_mock: Mocker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _no_sleep(monkeypatch)
    requests_mock.get(URL, status_code=502)

    @retry_with_backoff(max_attempts=5)
    def fetch() -> dict:
        response = requests.get(URL, timeout=5)
        response.raise_for_status()
        return response.json()

    with pytest.raises(requests.HTTPError):
        fetch()

    assert requests_mock.call_count == 5


def test_backoff_grows_exponentially_and_uses_jitter(monkeypatch: pytest.MonkeyPatch) -> None:
    bounds: list[tuple[float, float]] = []
    sleeps: list[float] = []

    def record_uniform(low: float, high: float) -> float:
        bounds.append((low, high))
        return (low + high) / 2

    monkeypatch.setattr("httpclient.random.uniform", record_uniform)
    monkeypatch.setattr("httpclient.time.sleep", sleeps.append)

    calls = 0

    @retry_with_backoff(max_attempts=4, base_delay=0.25, max_delay=1.0)
    def flaky() -> str:
        nonlocal calls
        calls += 1
        if calls < 4:
            raise requests.Timeout("slow")
        return "ok"

    assert flaky() == "ok"
    assert bounds == [(0.0, 0.25), (0.0, 0.5), (0.0, 1.0)]
    assert sleeps == [0.125, 0.25, 0.5]


def test_backoff_delay_is_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    bounds: list[tuple[float, float]] = []

    def record_uniform(low: float, high: float) -> float:
        bounds.append((low, high))
        return high

    monkeypatch.setattr("httpclient.random.uniform", record_uniform)
    monkeypatch.setattr("httpclient.time.sleep", lambda _seconds: None)

    calls = 0

    @retry_with_backoff(max_attempts=4, base_delay=1.0, max_delay=1.5)
    def flaky() -> str:
        nonlocal calls
        calls += 1
        if calls < 4:
            raise requests.ConnectTimeout("connect timed out")
        return "ok"

    assert flaky() == "ok"
    assert bounds == [(0.0, 1.0), (0.0, 1.5), (0.0, 1.5)]


def test_retries_and_final_failure_are_logged(
    requests_mock: Mocker,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _no_sleep(monkeypatch)
    requests_mock.get(URL, status_code=504)

    with caplog.at_level(logging.WARNING):
        with pytest.raises(requests.HTTPError):
            fetch_json(URL)

    warnings = [record for record in caplog.records if record.levelno == logging.WARNING]
    errors = [record for record in caplog.records if record.levelno == logging.ERROR]
    assert len(warnings) == 2
    assert all("retrying" in record.message for record in warnings)
    assert len(errors) == 1
    assert "failed after 3 attempt(s)" in errors[0].message


def test_non_transient_failure_is_logged(
    requests_mock: Mocker,
    caplog: pytest.LogCaptureFixture,
) -> None:
    requests_mock.get(URL, status_code=404)

    with caplog.at_level(logging.ERROR):
        with pytest.raises(requests.HTTPError):
            fetch_json(URL)

    assert len(caplog.records) == 1
    assert "will not be retried" in caplog.records[0].message


def test_retry_config_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="max_attempts"):
        retry_with_backoff(max_attempts=0)
    with pytest.raises(ValueError, match="base_delay"):
        retry_with_backoff(base_delay=-0.1)
    with pytest.raises(ValueError, match="max_delay"):
        retry_with_backoff(max_delay=-1.0)
