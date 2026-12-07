import pytest
import requests
from requests_mock import Mocker

from httpclient import fetch_json

URL = "https://api.example.com/data"


def test_fetch_json_success(requests_mock: Mocker) -> None:
    requests_mock.get(URL, json={"ok": True, "items": [1, 2, 3]})

    assert fetch_json(URL) == {"ok": True, "items": [1, 2, 3]}


def test_fetch_json_raises_on_error(requests_mock: Mocker) -> None:
    requests_mock.get(URL, status_code=500)

    with pytest.raises(requests.HTTPError):
        fetch_json(URL)
