"""Minimal HTTP client used by the internal CLI to fetch JSON from external APIs."""

import functools
import logging
import random
import time
from typing import Callable, ParamSpec, TypeVar, overload

import requests

P = ParamSpec("P")
R = TypeVar("R")

logger = logging.getLogger(__name__)


@overload
def retry_with_backoff(func: Callable[P, R], /) -> Callable[P, R]: ...


@overload
def retry_with_backoff(
    func: None = None,
    *,
    max_attempts: int = 3,
    backoff_factor: float = 0.5,
) -> Callable[[Callable[P, R]], Callable[P, R]]: ...


def retry_with_backoff(
    func: Callable[P, R] | None = None,
    *,
    max_attempts: int = 3,
    backoff_factor: float = 0.5,
) -> Callable[[Callable[P, R]], Callable[P, R]] | Callable[P, R]:
    """Retry transient failures with bounded, jittered exponential backoff."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    if backoff_factor < 0:
        raise ValueError("backoff_factor must be non-negative")

    def decorator(target: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(target)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            for attempt in range(1, max_attempts + 1):
                try:
                    return target(*args, **kwargs)
                except (requests.Timeout, requests.ConnectionError) as exc:
                    if attempt == max_attempts:
                        logger.error(
                            "Request failed after %d attempts: %s",
                            max_attempts,
                            exc,
                        )
                        raise
                    delay = random.uniform(
                        0,
                        backoff_factor * (2 ** (attempt - 1)),
                    )
                    logger.warning(
                        "Transient request failure on attempt %d/%d; retrying in %.3f seconds: %s",
                        attempt,
                        max_attempts,
                        delay,
                        exc,
                    )
                    time.sleep(delay)
                except requests.HTTPError as exc:
                    status_code = exc.response.status_code if exc.response is not None else None
                    if status_code not in (429, 502, 503, 504) or attempt == max_attempts:
                        logger.error(
                            "Request failed with non-retryable or exhausted HTTP error %s",
                            status_code,
                        )
                        raise
                    delay = random.uniform(
                        0,
                        backoff_factor * (2 ** (attempt - 1)),
                    )
                    logger.warning(
                        "HTTP %s on attempt %d/%d; retrying in %.3f seconds",
                        status_code,
                        attempt,
                        max_attempts,
                        delay,
                    )
                    time.sleep(delay)

            raise RuntimeError("retry_with_backoff exhausted without a result")

        return wrapper

    if func is None:
        return decorator
    return decorator(func)


@retry_with_backoff(max_attempts=3, backoff_factor=0.5)
def fetch_json(url: str) -> dict:
    """Fetch ``url`` and return its decoded JSON body.

    Raises ``requests.HTTPError`` for non-2xx responses.
    """
    response = requests.get(url, timeout=5)
    response.raise_for_status()
    return response.json()
