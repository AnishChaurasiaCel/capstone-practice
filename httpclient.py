"""Minimal HTTP client used by the internal CLI to fetch JSON from external APIs."""

import functools
import logging
import random
import time
from typing import Callable, TypeVar

import requests

logger = logging.getLogger(__name__)

T = TypeVar("T")

_TRANSIENT_STATUS_CODES = {429, 502, 503, 504}


def _is_transient(exc: Exception) -> bool:
    """Return whether ``exc`` represents a transient failure worth retrying.

    Timeouts and connection errors are always transient. HTTP errors are
    transient only for 429/502/503/504; other 4xx/5xx responses indicate a
    client error that will not succeed on retry.
    """
    if isinstance(exc, (requests.Timeout, requests.ConnectionError)):
        return True
    if isinstance(exc, requests.HTTPError):
        response = exc.response
        if response is not None and response.status_code in _TRANSIENT_STATUS_CODES:
            return True
        return False
    return False


def retry_with_backoff(
    max_attempts: int = 3,
    base_delay: float = 0.5,
    max_delay: float = 30.0,
) -> Callable[[Callable[..., T]], Callable[..., T]]:
    """Retry a function on transient network/HTTP errors with jittered exponential backoff.

    Non-transient errors (e.g. 4xx responses other than 429) are re-raised
    immediately without retrying, since retrying them cannot succeed.
    ``max_attempts`` bounds the total number of tries (including the first),
    and jitter is added to each backoff delay to avoid thundering-herd
    retries against the same upstream service.
    """

    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(func)
        def wrapper(*args: object, **kwargs: object) -> T:
            attempt = 1
            while True:
                try:
                    return func(*args, **kwargs)
                except Exception as exc:
                    if not _is_transient(exc) or attempt >= max_attempts:
                        if attempt > 1:
                            logger.error(
                                "%s failed after %d attempt(s): %s", func.__name__, attempt, exc
                            )
                        else:
                            logger.error(
                                "%s failed with non-transient error: %s", func.__name__, exc
                            )
                        raise

                    delay = min(max_delay, base_delay * (2 ** (attempt - 1)))
                    delay = random.uniform(0, delay)
                    logger.warning(
                        "%s failed (attempt %d/%d): %s - retrying in %.2fs",
                        func.__name__,
                        attempt,
                        max_attempts,
                        exc,
                        delay,
                    )
                    time.sleep(delay)
                    attempt += 1

        return wrapper

    return decorator


@retry_with_backoff()
def fetch_json(url: str) -> dict:
    """Fetch ``url`` and return its decoded JSON body.

    Raises ``requests.HTTPError`` for non-2xx responses.
    """
    response = requests.get(url, timeout=5)
    response.raise_for_status()
    return response.json()
