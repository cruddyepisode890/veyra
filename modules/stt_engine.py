"""
VEYRA AI — Speech-to-Text Engine
Uses Faster-Whisper for CPU int8 offline transcription.

IMPORTANT: Audio is passed as a numpy array directly to Whisper,
so audio decoding does not require the ffmpeg executable.
"""

import math
import os
import tempfile
import traceback
import numpy as np

from modules.memory_monitor import track_rss
from modules.worker_client import run_ai_worker


class STTEngine:
    """
    Wraps Faster-Whisper for single-utterance transcription.

    Audio is always passed as a float32 numpy array at 16 kHz so that
    Whisper never shells out to ffmpeg (which may not be installed).
    """

    def __init__(self, model_name: str = "tiny"):
        self.model_name = model_name
        self._in_worker = os.environ.get("VEYRA_AI_WORKER") == "1"
        self._model = None

    def _get_model(self):
        if self._model is None:
            with track_rss("whisper_model_initialization"):
                from faster_whisper import WhisperModel

                self._model = WhisperModel(
                    self.model_name,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=1,
                    num_workers=1,
                )
        return self._model

    def transcribe(self, audio_data: np.ndarray, sample_rate: int = 16000) -> dict:
        """
        Transcribe an audio waveform to text.

        Args:
            audio_data:  1-D float32 numpy array (mono).
            sample_rate: Sample rate in Hz.

        Returns:
            dict with ``success``, ``text``, and ``language``.
        """
        if audio_data is None or audio_data.size == 0:
            return {"success": True, "text": "", "language": "en"}

        if not self._in_worker:
            with tempfile.TemporaryDirectory(prefix="veyra-transcribe-") as directory:
                audio_path = os.path.join(directory, "audio.npy")
                np.save(audio_path, audio_data, allow_pickle=False)
                return run_ai_worker(
                    "transcribe",
                    self.model_name,
                    str(sample_rate),
                    audio_path,
                )

        try:
            # ── Guard: empty / None ──────────────────────────────
            if audio_data is None or audio_data.size == 0:
                return {"success": True, "text": "", "language": "en"}

            # ── Stereo → mono ────────────────────────────────────
            if audio_data.ndim > 1:
                audio_data = np.mean(audio_data, axis=1)

            audio_data = audio_data.astype(np.float32)

            # ── Sanitize NaN / Inf ───────────────────────────────
            if not np.isfinite(audio_data).all():
                audio_data = np.nan_to_num(
                    audio_data, nan=0.0, posinf=1.0, neginf=-1.0
                )

            # ── Resample to 16 kHz (Whisper's native rate) ───────
            target_sr = 16000
            if sample_rate != target_sr and audio_data.size > 0:
                from scipy.signal import resample_poly

                gcd = math.gcd(int(sample_rate), target_sr)
                up = target_sr // gcd
                down = int(sample_rate) // gcd
                audio_data = resample_poly(audio_data, up, down).astype(np.float32)

            # ── Normalize if clipping ────────────────────────────
            peak = float(np.max(np.abs(audio_data))) if audio_data.size > 0 else 0.0
            if peak > 1.0:
                audio_data = audio_data / peak

            # ── Too short (< 0.1 s at 16 kHz) ───────────────────
            if audio_data.size < 1600:
                return {"success": True, "text": "", "language": "en"}

            # ── Transcribe via numpy array — no ffmpeg executable needed ──
            segments, info = self._get_model().transcribe(
                audio_data,
                beam_size=1,
                language="en",
            )

            text = "".join(segment.text for segment in segments).strip()
            language = info.language or "en"

            return {"success": True, "text": text, "language": language}

        except Exception as exc:
            traceback.print_exc()
            return {"success": False, "text": "", "error": str(exc)}
