"""
VEYRA AI — Flask Application Server
=========================================
Main entry-point.  Exposes REST endpoints consumed by the browser UI:

    GET  /                   → Dashboard
    GET  /api/status         → Enrollment check
    POST /api/enroll         → Multi-sample voice enrollment
    POST /api/process        → Full pipeline (denoise → auth → STT → NLP → TTS)
    GET  /api/tts-audio      → Stream a TTS WAV file
    DELETE /api/delete-profile → Remove stored voice profile
"""

import logging
import os
import threading
from functools import wraps

import numpy as np
import soundfile as sf
from flask import Flask, render_template, request, jsonify, send_file
from flask_cors import CORS
from werkzeug.exceptions import RequestEntityTooLarge

from modules.speaker_auth import SpeakerAuthenticator
from modules.stt_engine import STTEngine
from modules.nlp_engine import recognize_intent
from modules.tts_engine import TTSEngine
from modules.memory_monitor import track_rss

logging.basicConfig(level=logging.INFO)

# ── Bootstrap ─────────────────────────────────────────────────
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = int(
    os.environ.get("MAX_UPLOAD_BYTES", str(4 * 1024 * 1024))
)
allowed_origins_env = os.environ.get("ALLOWED_ORIGINS", "").strip()
cors_origins = (
    [o.strip() for o in allowed_origins_env.split(",") if o.strip()]
    if allowed_origins_env and allowed_origins_env != "*"
    else "*"
)
CORS(app, resources={r"/*": {"origins": cors_origins}})

print("\n==========================================")
print("          Veyra AI -- Starting            ")
print("==========================================\n")

authenticator = SpeakerAuthenticator()
stt_engine = STTEngine(model_name=os.environ.get("WHISPER_MODEL", "tiny"))
tts_engine = TTSEngine()

print("AI models will load in isolated workers when required.\n")

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "static", "audio")
os.makedirs(UPLOAD_DIR, exist_ok=True)
MAX_AUDIO_DURATION_SECONDS = 30
_AI_REQUEST_LOCK = threading.BoundedSemaphore(1)


def _single_ai_request(operation: str):
    def decorate(handler):
        @wraps(handler)
        def wrapped(*args, **kwargs):
            if not _AI_REQUEST_LOCK.acquire(blocking=False):
                return jsonify({
                    "success": False,
                    "error": "Another AI request is being processed. Please retry shortly.",
                }), 503
            try:
                with track_rss(operation):
                    return handler(*args, **kwargs)
            finally:
                _AI_REQUEST_LOCK.release()

        return wrapped

    return decorate


# ── Helpers ───────────────────────────────────────────────────
def _read_audio(file_storage) -> tuple[np.ndarray | None, int, str | None]:
    """Read a WAV from a Flask FileStorage object."""
    try:
        file_storage.stream.seek(0)
        info = sf.info(file_storage.stream)
        if info.samplerate <= 0:
            return None, 16000, "Audio has an invalid sample rate."
        duration = info.frames / info.samplerate
        if duration > MAX_AUDIO_DURATION_SECONDS:
            return (
                None,
                16000,
                f"Audio must be {MAX_AUDIO_DURATION_SECONDS} seconds or shorter.",
            )

        file_storage.stream.seek(0)
        data, sr = sf.read(file_storage.stream, dtype="float32")
        if data.ndim > 1:                       # stereo → mono
            data = np.mean(data, axis=1, dtype=np.float32)
        return data, sr, None
    except Exception as exc:
        return None, 16000, str(exc)


# ── Global Error Handlers ─────────────────────────────────────
@app.errorhandler(500)
def handle_500(e):
    return jsonify({"success": False, "message": "Internal server error", "error": str(e)}), 500

@app.errorhandler(404)
def handle_404(e):
    if request.path.startswith("/api/"):
        return jsonify({"success": False, "message": "API route not found", "error": str(e)}), 404
    return render_template("index.html")


@app.errorhandler(413)
def handle_413(_error):
    return jsonify({
        "success": False,
        "error": (
            "Upload is too large. The maximum request size is "
            f"{app.config['MAX_CONTENT_LENGTH'] / (1024 * 1024):g} MiB."
        ),
    }), 413


# ── Auth Hook (Optional Shared Token) ─────────────────────────
@app.before_request
def _verify_backend_token():
    expected_token = os.environ.get("VEYRA_BACKEND_TOKEN", "").strip()
    if not expected_token:
        return None
    if request.path.startswith("/api/") and request.path != "/api/health":
        provided = request.headers.get("x-veyra-token", "")
        if provided != expected_token:
            return jsonify({"success": False, "error": "Unauthorized backend access."}), 401
    return None


# ── Routes ────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
@app.route("/health", methods=["GET"])
def api_health():
    return jsonify({"status": "ok", "enrolled": authenticator.is_enrolled()})


@app.route("/api/status", methods=["GET"])
def api_status():
    try:
        return jsonify({"enrolled": authenticator.is_enrolled(), "status": "ready"})
    except Exception as exc:
        return jsonify({"enrolled": False, "status": "error", "error": str(exc)}), 500


@app.route("/api/enroll", methods=["POST"])
@_single_ai_request("voice_enrollment_request")
def api_enroll():
    """Accept multiple audio files and build a voice profile."""
    try:
        samples: list[np.ndarray] = []
        rate = 16000

        for key in sorted(request.files):
            audio, sr, _ = _read_audio(request.files[key])
            if audio is not None and audio.size > 0:
                samples.append(audio)
                rate = sr

        if len(samples) < 2:
            return jsonify({
                "success": False,
                "message": "Please provide at least 2 clear audio samples.",
            }), 400

        result = authenticator.enroll(samples, rate)
        status = 200 if result["success"] else 400
        return jsonify(result), status
    except RequestEntityTooLarge:
        raise
    except Exception as exc:
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "message": f"Server error: {str(exc)}"}), 500


@app.route("/api/process", methods=["POST"])
@_single_ai_request("voice_command_request")
def api_process():
    """
    Full voice-command pipeline:
        1. Noise suppression
        2. Speaker verification
        3. Speech-to-text  (Whisper)
        4. NLP / intent recognition
        5. Text-to-speech  (response)
    """
    try:
        if "audio" not in request.files:
            return jsonify({"success": False, "error": "No audio file provided."}), 400

        audio, sr, err = _read_audio(request.files["audio"])
        if err or audio is None:
            return jsonify({"success": False, "error": err or "Invalid audio data."}), 400

        # Noise suppression and speaker verification share one short-lived worker.
        speaker_result = authenticator.verify_with_denoising(audio, sr)
        auth = speaker_result["auth"]
        cleaned = speaker_result["cleaned_audio"]
        db_before = speaker_result["before_db"]
        db_after = speaker_result["after_db"]
        del audio

        if not auth["authorized"]:
            return jsonify({
                "success": True,
                "authorized": False,
                "similarity": auth["similarity"],
                "threshold": auth["threshold"],
                "message": auth["message"],
                "pipeline": {
                    "noise_suppression": {
                        "before_db": round(db_before, 2),
                        "after_db": round(db_after, 2),
                    },
                    "speaker_auth": auth,
                },
            })

        # 3 — Speech-to-text
        try:
            stt = stt_engine.transcribe(cleaned, sr)
        finally:
            del cleaned, speaker_result
        if not stt["success"]:
            err_msg = stt.get("error", "Unknown error")
            print(f"[STT Error] {err_msg}")
            return jsonify({"success": False, "error": f"Speech recognition failed: {err_msg}"}), 500

        # 4 — NLP
        nlp = recognize_intent(stt["text"])

        # 5 — TTS
        tts = tts_engine.synthesize(nlp["response"])

        response = {
            "success": True,
            "authorized": True,
            "pipeline": {
                "noise_suppression": {
                    "before_db": round(db_before, 2),
                    "after_db": round(db_after, 2),
                },
                "speaker_auth": {
                    "similarity": auth["similarity"],
                    "threshold": auth["threshold"],
                    "authorized": True,
                },
                "stt": {
                    "text": stt["text"],
                    "language": stt.get("language", "en"),
                },
                "nlp": {
                    "intent": nlp["intent"],
                    "confidence": nlp["confidence"],
                    "response": nlp["response"],
                },
                "tts": {"success": tts["success"]},
            },
        }

        if tts["success"] and tts.get("audio_path"):
            filename = os.path.basename(tts["audio_path"])
            response["audio_url"] = f"/api/tts-audio?filename={filename}"

        return jsonify(response)
    except RequestEntityTooLarge:
        raise
    except Exception as exc:
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": f"Processing error: {str(exc)}"}), 500


@app.route("/api/tts-audio", methods=["GET"])
def api_tts_audio():
    filename = request.args.get("filename", "")
    path = request.args.get("path", "")
    tts_dir = os.path.abspath(tts_engine.output_dir)
    resolved_path = ""

    if filename:
        safe_name = os.path.basename(filename)
        resolved_path = os.path.join(tts_dir, safe_name)
    elif path:
        safe_name = os.path.basename(path)
        candidate = os.path.join(tts_dir, safe_name)
        if os.path.isfile(candidate):
            resolved_path = candidate
        elif os.path.isfile(path) and os.path.abspath(path).startswith(tts_dir):
            resolved_path = path

    if resolved_path and os.path.isfile(resolved_path):
        return send_file(resolved_path, mimetype="audio/wav")
    return jsonify({"error": "Audio not found."}), 404


@app.route("/api/delete-profile", methods=["DELETE"])
def api_delete_profile():
    try:
        return jsonify(authenticator.delete_profile())
    except Exception as exc:
        return jsonify({"success": False, "message": str(exc)}), 500


# ── Entry-point ───────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, use_reloader=False, host="0.0.0.0", port=port)

