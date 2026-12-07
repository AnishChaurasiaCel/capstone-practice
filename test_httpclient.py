from unittest.mock import patch

import pytest
import requests
from requests_mock import Mocker

from httpclient import fetch_json, retry_with_backoff

URL = "https://api.example.com/data"


def test_fetch_json_success(requests_mock: Mocker) -> None:
    requests_mock.get(URL, json={"ok": True, "items": [1, 2, 3]})

    assert fetch_json(URL) == {"ok": True, "items": [1, 2, 3]}


def test_fetch_json_raises_on_error(requests_mock: Mocker) -> None:
    requests_mock.get(URL, status_code=500)

    with pytest.raises(requests.HTTPError):
        fetch_json(URL)


def test_fetch_json_retries_timeout(requests_mock: Mocker) -> None:
    requests_mock.get(
        URL,
        [
            {"exc": requests.Timeout("timed out")},
            {"json": {"ok": True}},
        ],
    )

    with (
        patch("httpclient.time.sleep") as sleep,
        patch("httpclient.random.uniform", return_value=0.25),
    ):
        assert fetch_json(URL) == {"ok": True}

    sleep.assert_called_once_with(0.25)


@pytest.mark.parametrize("status_code", [429, 502, 503, 504])
def test_fetch_json_retries_transient_http_errors(
    requests_mock: Mocker,
    status_code: int,
) -> None:
    requests_mock.get(
        URL,
        [
            {"status_code": status_code},
            {"json": {"ok": True}},
        ],
    )

    with (
        patch("httpclient.time.sleep") as sleep,
        patch("httpclient.random.uniform", return_value=0.25),
    ):
        assert fetch_json(URL) == {"ok": True}

    sleep.assert_called_once_with(0.25)


@pytest.mark.parametrize("status_code", [400, 401, 403, 404])
def test_fetch_json_does_not_retry_non_transient_client_errors(
    requests_mock: Mocker,
    status_code: int,
) -> None:
    requests_mock.get(URL, status_code=status_code)

    with patch("httpclient.time.sleep") as sleep:
        with pytest.raises(requests.HTTPError):
            fetch_json(URL)

    sleep.assert_not_called()


def test_fetch_json_stops_after_max_attempts(requests_mock: Mocker) -> None:
    requests_mock.get(URL, status_code=503)

    with patch("httpclient.time.sleep") as sleep:
        with pytest.raises(requests.HTTPError):
            fetch_json(URL)

    assert sleep.call_count == 2


def test_retry_with_backoff_rejects_invalid_attempt_counts() -> None:
    with pytest.raises(ValueError, match="max_attempts"):
        retry_with_backoff(max_attempts=0)


def test_retry_with_backoff_supports_bare_decorator() -> None:
    calls = 0

    @retry_with_backoff
    def succeeds() -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise requests.Timeout("try again")
        return "ok"

    with (
        patch("httpclient.time.sleep"),
        patch("httpclient.random.uniform", return_value=0.1),
    ):
        assert succeeds() == "ok"
