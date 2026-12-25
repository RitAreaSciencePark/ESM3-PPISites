#!/usr/bin/env python3
"""Start and end messages of the pipeline scripts: timing and peak memory."""
import atexit
import resource
import time


def announce(script_name: str) -> None:
    """Print the start message and register the end message.

    The end message is printed at exit, also when the script fails.
    """
    start_time = time.time()
    print(f"[PYTHON-INFO] {script_name} started")

    def final_log() -> None:
        """Print the elapsed time and peak memory."""
        peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        elapsed = time.time() - start_time
        print(f"[PYTHON-INFO] {script_name} finished in {elapsed:.1f} s | "
              f"max memory {peak_mb:.0f} MB")

    atexit.register(final_log)
