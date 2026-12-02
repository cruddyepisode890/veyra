"""Lightweight RSS tracking for the Flask process and isolated AI workers."""

import logging
import threading
from contextlib import contextmanager

import psutil

logger = logging.getLogger(__name__)


@contextmanager
def track_rss(operation: str):
    process = psutil.Process()
    initial = process.memory_info().rss
    peak = [initial]
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            try:
                peak[0] = max(peak[0], process.memory_info().rss)
            except psutil.Error:
                return
            stop.wait(0.05)

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    try:
        yield
    finally:
        stop.set()
        sampler.join()
        try:
            final = process.memory_info().rss
        except psutil.Error:
            final = peak[0]
        logger.info(
            "RSS operation=%s before_mib=%.1f peak_mib=%.1f after_mib=%.1f",
            operation,
            initial / 1048576,
            peak[0] / 1048576,
            final / 1048576,
        )
