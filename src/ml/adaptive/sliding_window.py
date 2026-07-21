"""Fixed-size sliding window over recently verified adaptive samples."""

from __future__ import annotations

import logging
from collections import deque
from typing import Any, Deque, Mapping

from src.ml.adaptive.config import WINDOW_SIZE

logger = logging.getLogger(__name__)


class SlidingWindowManager:
    """Retain only the most recent verified samples for adaptation checks.

    The window bounds drift detection and candidate-training eligibility so
    adaptation reacts to recent traffic rather than the entire history.
    Samples are keyed by ``prediction_id`` to prevent duplicate inserts.
    """

    def __init__(self, window_size: int = WINDOW_SIZE) -> None:
        """Create a bounded verified-sample window.

        Args:
            window_size: Maximum number of retained samples.
        """
        if window_size <= 0:
            raise ValueError(f"window_size must be positive; received {window_size}.")
        self._window_size = int(window_size)
        self._window: Deque[dict[str, Any]] = deque(maxlen=self._window_size)
        self._prediction_ids: set[str] = set()

    @property
    def window_size(self) -> int:
        """Configured maximum window capacity."""
        return self._window_size

    def add_sample(self, sample: Mapping[str, Any]) -> bool:
        """Insert one verified sample into the sliding window.

        When the window is at capacity, the oldest sample is discarded
        automatically by the underlying ``deque``. Duplicate
        ``prediction_id`` values are ignored.

        Args:
            sample: Verified sample mapping (same representation as the
                adaptive dataset), including ``prediction_id``.

        Returns:
            ``True`` if the sample was inserted, ``False`` if a sample with
            the same ``prediction_id`` was already present.

        Raises:
            KeyError: If ``prediction_id`` is missing from ``sample``.
        """
        prediction_id = sample["prediction_id"]
        if not isinstance(prediction_id, str) or not prediction_id:
            raise ValueError("sample['prediction_id'] must be a non-empty string.")

        if prediction_id in self._prediction_ids:
            logger.debug(
                "Skipped duplicate sliding-window sample | prediction_id=%s",
                prediction_id,
            )
            return False

        if self.is_full():
            evicted = self._window[0]
            self._prediction_ids.discard(str(evicted["prediction_id"]))

        self._window.append(dict(sample))
        self._prediction_ids.add(prediction_id)
        logger.debug(
            "Sliding window updated | size=%d/%d",
            len(self._window),
            self._window_size,
        )
        return True

    def get_window(self) -> list[dict[str, Any]]:
        """Return the current window contents from oldest to newest."""
        return [dict(sample) for sample in self._window]

    def size(self) -> int:
        """Return the number of samples currently retained."""
        return len(self._window)

    def clear(self) -> None:
        """Remove all samples from the sliding window."""
        self._window.clear()
        self._prediction_ids.clear()

    def latest(self) -> dict[str, Any] | None:
        """Return the newest sample in the window, or ``None`` if empty."""
        if not self._window:
            return None
        return dict(self._window[-1])

    def oldest(self) -> dict[str, Any] | None:
        """Return the oldest sample in the window, or ``None`` if empty."""
        if not self._window:
            return None
        return dict(self._window[0])

    def is_full(self) -> bool:
        """Return ``True`` when the window has reached configured capacity."""
        return len(self._window) >= self._window_size


__all__ = ["SlidingWindowManager"]
