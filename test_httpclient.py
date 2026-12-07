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


@patch("httpclient.time.sleep", return_value=None)
def test_fetch_json_retries_on_503_then_succeeds(mock_sleep, requests_mock: Mocker) -> None:
    requests_mock.get(
        URL,
        [
            {"status_code": 503},
            {"status_code": 503},
            {"json": {"ok": True}, "status_code": 200},
        ],
    )

    assert fetch_json(URL) == {"ok": True}
    assert requests_mock.call_count == 3
    assert mock_sleep.call_count == 2


@patch("httpclient.time.sleep", return_value=None)
def test_fetch_json_retries_on_429(mock_sleep, requests_mock: Mocker) -> None:
    requests_mock.get(
        URL,
        [
            {"status_code": 429},
            {"json": {"ok": True}, "status_code": 200},
        ],
    )

    assert fetch_json(URL) == {"ok": True}
    assert requests_mock.call_count == 2


@patch("httpclient.time.sleep", return_value=None)
def test_fetch_json_exhausts_retries_on_persistent_502(mock_sleep, requests_mock: Mocker) -> None:
    requests_mock.get(URL, status_code=502)

    with pytest.raises(requests.HTTPError):
        fetch_json(URL)

    assert requests_mock.call_count == 3  # default max_attempts
    assert mock_sleep.call_count == 2


@patch("httpclient.time.sleep", return_value=None)
def test_fetch_json_does_not_retry_on_404(mock_sleep, requests_mock: Mocker) -> None:
    requests_mock.get(URL, status_code=404)

    with pytest.raises(requests.HTTPError):
        fetch_json(URL)

    assert requests_mock.call_count == 1
    mock_sleep.assert_not_called()


@patch("httpclient.time.sleep", return_value=None)
def test_fetch_json_retries_on_timeout(mock_sleep, requests_mock: Mocker) -> None:
    requests_mock.get(
        URL,
        [
            {"exc": requests.Timeout},
            {"json": {"ok": True}, "status_code": 200},
        ],
    )

    assert fetch_json(URL) == {"ok": True}
    assert requests_mock.call_count == 2


def test_retry_with_backoff_respects_max_attempts(requests_mock: Mocker) -> None:
    calls = {"count": 0}

    @retry_with_backoff(max_attempts=2, base_delay=0)
    def flaky() -> None:
        calls["count"] += 1
        response = requests.Response()
        response.status_code = 503
        raise requests.HTTPError(response=response)

    with pytest.raises(requests.HTTPError):
        flaky()

    assert calls["count"] == 2
