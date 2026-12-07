"""Minimal HTTP client used by the internal CLI to fetch JSON from external APIs."""

import requests


def fetch_json(url: str) -> dict:
    """Fetch ``url`` and return its decoded JSON body.

    Raises ``requests.HTTPError`` for non-2xx responses.
    """
    response = requests.get(url, timeout=5)
    response.raise_for_status()
    return response.json()
