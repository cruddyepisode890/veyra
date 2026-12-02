"""Runs an isolated AI worker and parses its structured result."""

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)
_RESULT_PREFIX = "VEYRA_RESULT:"


def run_ai_worker(task: str, *arguments: str, timeout: int = 300) -> dict:
    project_root = Path(__file__).resolve().parent.parent
    environment = os.environ.copy()
    environment["VEYRA_AI_WORKER"] = "1"
    command = [
        sys.executable,
        "-m",
        "modules.ai_worker",
        task,
        *(str(argument) for argument in arguments),
    ]

    try:
        completed = subprocess.run(
            command,
            cwd=project_root,
            env=environment,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"AI worker timed out during {task}.") from exc

    if completed.stderr.strip():
        logger.info(
            "AI worker task=%s logs:\n%s",
            task,
            completed.stderr.strip()[-4000:],
        )

    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise RuntimeError(
            f"AI worker failed during {task} "
            f"(exit {completed.returncode}): {detail[-2000:]}"
        )

    for line in reversed(completed.stdout.splitlines()):
        if line.startswith(_RESULT_PREFIX):
            try:
                return json.loads(line[len(_RESULT_PREFIX):])
            except json.JSONDecodeError as exc:
                raise RuntimeError("AI worker returned invalid JSON.") from exc

    raise RuntimeError(f"AI worker returned no result for {task}.")
