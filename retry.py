
import time
from collections.abc import Callable
from typing import TypeVar

from config import (
    MAX_RETRIES,
    INITIAL_RETRY_DELAY,
    MAX_RETRY_DELAY,
)


T = TypeVar("T")


def retry_operation(
    operation: Callable[[], T],
    max_retries: int = MAX_RETRIES,
    initial_delay: float = INITIAL_RETRY_DELAY,
    max_delay: float = MAX_RETRY_DELAY,
    retryable_errors: tuple = (
        ConnectionError,
        TimeoutError,
    ),
) -> T:
    """
    Execute an operation with bounded exponential
    backoff for retryable errors.
    """

    if max_retries < 0:
        raise ValueError(
            "max_retries cannot be negative."
        )

    if initial_delay <= 0 or max_delay <= 0:
        raise ValueError(
            "Retry delays must be positive."
        )

    delay = min(initial_delay, max_delay)

    for attempt in range(max_retries + 1):

        try:
            return operation()

        except retryable_errors as error:

            if attempt == max_retries:
                raise

            print(
                f"Retry {attempt + 1}/{max_retries}: "
                f"{type(error).__name__}: {error}"
            )

            print(
                f"Retrying in {delay} seconds..."
            )

            time.sleep(delay)

            delay = min(
                delay * 2,
                max_delay,
            )

    raise RuntimeError("Unexpected retry state.")
