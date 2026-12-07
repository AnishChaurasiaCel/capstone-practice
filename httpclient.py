"""Minimal HTTP client used by the internal CLI to fetch JSON from external APIs."""

import logging
import random
import time
from collections.abc import Callable
from functools import wraps
from typing import ParamSpec, TypeVar, cast

import requests

logger = logging.getLogger(__name__)

# Timeouts and these statuses are typically short-lived upstream or rate-limit
# failures. Other 4xx responses reflect the request itself and must not be retried.
_TRANSIENT_STATUS_CODES = frozenset({429, 502, 503, 504})

P = ParamSpec("P")
R = TypeVar("R")


def _is_transient_error(exc: BaseException) -> bool:
    if isinstance(exc, requests.Timeout):
        return True
    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None)
    return status_code in _TRANSIENT_STATUS_CODES


def _backoff_delay(failed_attempt: int, base_delay: float, max_delay: float) -> float:
    """Spread retries with full jitter so callers do not stampede the upstream."""
    ceiling = min(max_delay, base_delay * (2 ** (failed_attempt - 1)))
    return random.uniform(0.0, ceiling)


def retry_with_backoff(
    max_attempts: int = 3,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Retry transient failures so a brief upstream outage does not fail the fetch.

    Timeouts and HTTP 429/502/503/504 are retried with exponential backoff and
    jitter, up to ``max_attempts`` total calls. Any other 4xx response is
    raised immediately so a client mistake is not retried.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    if base_delay < 0:
        raise ValueError("base_delay must be non-negative")
    if max_delay < 0:
        raise ValueError("max_delay must be non-negative")

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as exc:
                    if not _is_transient_error(exc):
                        logger.error(
                            "%s failed with a non-transient error and will not be retried: %s",
                            func.__name__,
                            exc,
                        )
                        raise
                    if attempt >= max_attempts:
                        logger.error(
                            "%s failed after %s attempt(s): %s",
                            func.__name__,
                            max_attempts,
                            exc,
                        )
                        raise
                    delay = _backoff_delay(attempt, base_delay, max_delay)
                    logger.warning(
                        "%s hit a transient error on attempt %s/%s: %s; retrying in %.3fs",
                        func.__name__,
                        attempt,
                        max_attempts,
                        exc,
                        delay,
                    )
                    time.sleep(delay)
            raise RuntimeError("retry loop exited without a result")

        return cast(Callable[P, R], wrapper)

    return decorator


@retry_with_backoff()
def fetch_json(url: str) -> dict:
    """Fetch ``url`` and return its decoded JSON body.

    Transient failures (timeouts and HTTP 429/502/503/504) are retried with
    exponential backoff and jitter. Other 4xx responses fail immediately.

    Raises ``requests.HTTPError`` for HTTP error responses that are not recovered.
    """
    response = requests.get(url, timeout=5)
    response.raise_for_status()
    return response.json()
