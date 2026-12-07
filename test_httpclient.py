import pytest
import requests
from requests_mock import Mocker

from httpclient import fetch_json

URL = "https://api.example.com/data"


def test_fetch_json_success(requests_mock: Mocker) -> None:
    requests_mock.get(URL, json={"ok": True, "items": [1, 2, 3]})

    assert fetch_json(URL) == {"ok": True, "items": [1, 2, 3]}


def test_fetch_json_raises_on_client_error(requests_mock: Mocker) -> None:
    requests_mock.get(URL, status_code=400)

    with pytest.raises(requests.HTTPError):
        fetch_json(URL)

    assert requests_mock.call_count == 1


def test_fetch_json_retries_transient_status(
    requests_mock: Mocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    from httpclient import time

    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    requests_mock.get(URL, [{"status_code": 503}, {"json": {"ok": True}}])

    assert fetch_json(URL) == {"ok": True}
    assert requests_mock.call_count == 2
    assert len(sleeps) == 1
    assert 0 <= sleeps[0] <= 0.5


def test_fetch_json_retries_timeout(
    requests_mock: Mocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    from httpclient import requests as client_requests
    from httpclient import time

    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    requests_mock.get(URL, [{"exc": client_requests.Timeout}, {"json": {"ok": True}}])

    assert fetch_json(URL) == {"ok": True}
    assert requests_mock.call_count == 2
    assert len(sleeps) == 1


def test_fetch_json_exhausts_retries(
    requests_mock: Mocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    from httpclient import time

    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    requests_mock.get(URL, status_code=503)

    with pytest.raises(requests.HTTPError):
        fetch_json(URL)

    assert requests_mock.call_count == 3
    assert len(sleeps) == 2


