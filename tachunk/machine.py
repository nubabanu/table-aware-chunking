# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""What the machine is, which package versions ran, and how long things took."""

import platform
import sys
import time
from importlib import metadata
from typing import Any, Self

import psutil

PACKAGES = ("torch", "transformers", "sentence-transformers", "tokenizers", "numpy", "huggingface_hub")


def cpu_name() -> str:
    if sys.platform == "win32":
        import winreg

        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def versions() -> dict[str, str | None]:
    found: dict[str, str | None] = {}
    for package in PACKAGES:
        try:
            found[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            found[package] = None
    return found


def describe() -> dict[str, Any]:
    import torch

    return {
        "cpu": cpu_name(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch_threads": int(torch.get_num_threads()),
        "gpu": False,
        "packages": versions(),
    }


def cpu_busy_percent(seconds: float = 2.0) -> float:
    """How busy the whole CPU is over a short window, recorded before a timed step."""
    return float(psutil.cpu_percent(interval=seconds))


class Timer:
    """with Timer() as t: ...; then t.seconds"""

    seconds: float

    def __enter__(self) -> Self:
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.seconds = time.perf_counter() - self._start
