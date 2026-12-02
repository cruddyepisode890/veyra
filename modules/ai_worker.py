"""Short-lived command-line worker for memory-intensive AI operations."""

import argparse
import json
import logging
import math
import sys

import numpy as np

from modules.memory_monitor import track_rss

logger = logging.getLogger(__name__)
_RESULT_PREFIX = "VEYRA_RESULT:"


def _emit_result(result: dict) -> None:
    print(_RESULT_PREFIX + json.dumps(result, allow_nan=False), flush=True)


def _run_task(task: str, arguments: list[str]) -> dict:
    if task == "enroll":
        if len(arguments) < 3:
            raise ValueError("Enrollment requires a sample rate and at least two samples.")

        from modules.noise_suppression import suppress_noise
        from modules.speaker_auth import SpeakerAuthenticator

        sample_rate = int(arguments[0])

        def denoised_samples():
            for path in arguments[1:]:
                audio = np.load(path, allow_pickle=False)
                yield suppress_noise(audio, sample_rate)

        authenticator = SpeakerAuthenticator()
        with track_rss("voice_enrollment"):
            return authenticator.enroll(denoised_samples(), sample_rate)

    if task == "process-audio":
        if len(arguments) != 3:
            raise ValueError("Audio processing requires a sample rate and two paths.")

        from modules.noise_suppression import estimate_noise_level, suppress_noise
        from modules.speaker_auth import SpeakerAuthenticator

        sample_rate = int(arguments[0])
        audio = np.load(arguments[1], allow_pickle=False)
        cleaned_path = arguments[2]
        with track_rss("noise_suppression_and_speaker_verification"):
            before_db = estimate_noise_level(audio)
            cleaned = suppress_noise(audio, sample_rate)
            after_db = estimate_noise_level(cleaned)
            auth = SpeakerAuthenticator().verify(cleaned, sample_rate)
            np.save(cleaned_path, cleaned, allow_pickle=False)
        return {
            "auth": auth,
            "before_db": before_db if math.isfinite(before_db) else -120.0,
            "after_db": after_db if math.isfinite(after_db) else -120.0,
        }

    if task == "verify":
        if len(arguments) != 2:
            raise ValueError("Speaker verification requires a sample rate and an audio path.")

        from modules.speaker_auth import SpeakerAuthenticator

        sample_rate = int(arguments[0])
        audio = np.load(arguments[1], allow_pickle=False)
        with track_rss("speaker_verification"):
            return SpeakerAuthenticator().verify(audio, sample_rate)

    if task == "transcribe":
        if len(arguments) != 3:
            raise ValueError("Transcription requires a model name, sample rate, and audio path.")

        from modules.stt_engine import STTEngine

        model_name, sample_rate, audio_path = arguments
        audio = np.load(audio_path, allow_pickle=False)
        with track_rss("speech_to_text"):
            return STTEngine(model_name=model_name).transcribe(audio, int(sample_rate))

    raise ValueError(f"Unsupported AI worker task: {task}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("enroll", "process-audio", "verify", "transcribe"))
    parser.add_argument("arguments", nargs="*")
    parsed = parser.parse_args()

    try:
        result = _run_task(parsed.task, parsed.arguments)
    except Exception:
        logger.exception("AI worker task failed: %s", parsed.task)
        return 1

    _emit_result(result)
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    raise SystemExit(main())
