"""Minimal HTTP client used by the internal CLI to fetch JSON from external APIs."""

from __future__ import annotations

import logging
import random
import time
from functools import wraps
from typing import Callable, ParamSpec, TypeVar

import requests

P = ParamSpec("P")
R = TypeVar("R")

_TRANSIENT_STATUS_CODES = {429, 502, 503, 504}


def retry_with_backoff(
    *, max_attempts: int = 3, base_delay: float = 0.5, max_delay: float = 8.0
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Retry transient API failures so temporary outages do not fail the CLI immediately."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")

    def decorate(func: Callable[P, R]) -> Callable[P, R]:
        @wraps(func)
        def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except (requests.Timeout, requests.ConnectionError) as error:
                    transient_error: requests.RequestException = error
                except requests.HTTPError as error:
                    response = error.response
                    if response is None or response.status_code not in _TRANSIENT_STATUS_CODES:
                        logging.error("Non-retryable HTTP failure in %s: %s", func.__name__, error)
                        raise
                    transient_error = error

                if attempt == max_attempts:
                    logging.error(
                        "Retry attempts exhausted for %s after %d attempts: %s",
                        func.__name__, max_attempts, transient_error,
                    )
                    raise transient_error

                delay_limit = min(max_delay, base_delay * (2 ** (attempt - 1)))
                delay = random.uniform(0, delay_limit)
                logging.warning(
                    "Retrying %s after transient failure (attempt %d/%d) in %.2f seconds: %s",
                    func.__name__, attempt, max_attempts, delay, transient_error,
                )
                time.sleep(delay)

            raise AssertionError("unreachable")

        return wrapped

    return decorate


@retry_with_backoff()
def fetch_json(url: str) -> dict:
    """Fetch ``url`` and return its decoded JSON body.

    Raises ``requests.HTTPError`` for non-2xx responses.
    """
    response = requests.get(url, timeout=5)
    response.raise_for_status()
    return response.json()

