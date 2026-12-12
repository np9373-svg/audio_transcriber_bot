#!/usr/bin/env python3
"""Start one local HTTP worker with pip-installed CUDA libraries on Linux."""

import argparse
import os
import sys
import sysconfig
from pathlib import Path


def service_environment(environment=None):
    env = dict(os.environ if environment is None else environment)
    site = Path(sysconfig.get_path("purelib"))
    libraries = [site / "nvidia" / name / "lib" for name in ("cublas", "cudnn")]
    paths = [str(path) for path in libraries if path.is_dir()]
    if paths:
        previous = env.get("LD_LIBRARY_PATH")
        if previous:
            paths.append(previous)
        env["LD_LIBRARY_PATH"] = os.pathsep.join(paths)
    return env


def main():
    parser = argparse.ArgumentParser(description="Запустить сервис транскрибации без Docker")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    # exec creates a new Python process: the dynamic loader sees LD_LIBRARY_PATH
    # before any CUDA extension is imported. This also reaches the model child.
    os.execve(sys.executable, [sys.executable, "-m", "uvicorn", "transcription.src.main:app",
                             "--host", args.host, "--port", str(args.port), "--workers", "1",
                             "--timeout-graceful-shutdown", "5"],
              service_environment())


if __name__ == "__main__":
    main()
