"""Shared pipeline: STT -> RAG -> LLM -> TTS+RVC -> PCM bytes.

Imported by both esp32_server.py and laptop_test.py.
RVC model is loaded once at module import for performance.
"""
from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from typing import Optional

import edge_tts
import numpy as np
import soundfile as sf
import speech_recognition as sr
from openai import OpenAI
from rvc_python.infer import RVCInference

from config import settings

ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# RVC model (loaded once at import)
# ---------------------------------------------------------------------------
_rvc: Optional[RVCInference] = None
_rvc_ready = False


def _init_rvc() -> None:
    """Load the RVC model once. Called lazily on first use."""
    global _rvc, _rvc_ready
    if _rvc_ready:
        return
    _rvc = RVCInference(device=settings.rvc_device)
    model_path = ROOT / settings.rvc_model_path
    if model_path.exists():
        _rvc.load_model(str(model_path))
        index_path = settings.rvc_index_path
        _rvc.set_params(
            f0method="pm",
            f0up_key=settings.rvc_pitch_shift,
            index_path=index_path if index_path and (ROOT / index_path).exists() else "",
            index_rate=0.5,
        )
    else:
        print(f"[Warning] RVC model '{settings.rvc_model_path}' not found at {model_path}")
    _rvc_ready = True


# ---------------------------------------------------------------------------
# 9Router LLM client
# ---------------------------------------------------------------------------
def _get_llm_client() -> OpenAI:
    return OpenAI(
        base_url=settings.ninerouter_base_url,
        api_key=settings.ninerouter_api_key or "not-needed",
    )


SYSTEM_PROMPT = (
    "Kamu adalah asisten virtual rumah sakit yang ramah dan membantu. "
    "Gunakan bahasa Indonesia sehari-hari yang natural dan mudah dipahami, "
    "seperti berbicara dengan teman dekat. "
    "Gunakan tanda baca koma (,) untuk jeda napas singkat, "
    "dan akhiri kalimat dengan tanda seru atau tanya agar intonasinya naik. "
    "Jangan gunakan kata gaul yang terkesan dipaksakan. "
    "Hanya jawab pertanyaan tentang rumah sakit, gunakan konteks yang diberikan."
    "Jika ditanya selain urusan rumah sakit, Minta maaf lalu tolak untuk menjawab"
)


# ---------------------------------------------------------------------------
# STT
# ---------------------------------------------------------------------------
def transcribe(audio_bytes: bytes) -> str:
    """Convert PCM 16-bit 16kHz mono bytes to text via Google Speech API."""
    recognizer = sr.Recognizer()
    audio_data = sr.AudioData(audio_bytes, sample_rate=16000, sample_width=2)
    try:
        return recognizer.recognize_google(audio_data, language="id-ID")
    except sr.UnknownValueError:
        return ""
    except Exception as e:
        print(f"[STT] Error: {e}")
        return ""


# ---------------------------------------------------------------------------
# RAG
# ---------------------------------------------------------------------------
def retrieve_context(query: str) -> str:
    """Retrieve top-k context from ChromaDB for the query."""
    from rag.retrieve import retrieve_context as _retrieve

    return _retrieve(query, settings.rag_top_k)


# ---------------------------------------------------------------------------
# LLM
# ---------------------------------------------------------------------------
def generate_response(prompt: str, context: str = "") -> str:
    """Generate a response using 9Router (OpenAI-compatible API),
    falling back to local Ollama if 9Router is unavailable."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if context:
        messages.append(
            {"role": "system", "content": f"[Konteks rumah sakit]:\n{context}"}
        )
    messages.append({"role": "user", "content": prompt})

    # --- Try 9Router first ---
    try:
        client = _get_llm_client()
        resp = client.chat.completions.create(
            model=settings.ninerouter_model,
            messages=messages,
            max_tokens=512,
            temperature=0.7,
        )
        content = resp.choices[0].message.content or ""
        if content.strip():
            return content
    except Exception as e:
        print(f"[LLM] 9Router error: {e}")

    # --- Fallback to local Ollama ---
    try:
        ollama_client = OpenAI(
            base_url=settings.ollama_base_url,
            api_key="not-needed",
        )
        resp = ollama_client.chat.completions.create(
            model=settings.ollama_model,
            messages=messages,
            max_tokens=512,
            temperature=0.7,
        )
        content = resp.choices[0].message.content or ""
        if content.strip():
            return content
    except Exception as e:
        print(f"[LLM] Ollama fallback error: {e}")

    return "Maaf, terjadi kesalahan koneksi ke layanan AI. Coba lagi sebentar."


# ---------------------------------------------------------------------------
# TTS + RVC
# ---------------------------------------------------------------------------
async def synthesize_voice(text: str) -> bytes:
    """Text -> Edge TTS WAV -> RVC -> 16kHz mono PCM bytes."""
    _init_rvc()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        tts_out = tmp / "tts.wav"
        rvc_out = tmp / "rvc.wav"

        # Edge TTS
        try:
            communicate = edge_tts.Communicate(
                text, settings.edge_tts_voice, rate=settings.edge_tts_rate
            )
            await communicate.save(str(tts_out))
        except Exception as e:
            print(f"[TTS] Edge TTS error: {e}")
            # Return silence so the app doesn't crash; text response is still valid
            silence = np.zeros(settings.ws_sample_rate, dtype=np.int16)
            return silence.tobytes()

        # RVC conversion
        if _rvc_ready and (ROOT / settings.rvc_model_path).exists():
            _rvc.infer_file(str(tts_out), str(rvc_out))
        else:
            # Fallback: use TTS output directly
            rvc_out = tts_out

        # Resample to 16kHz mono PCM
        audio, _ = sf.read(str(rvc_out))
        if audio.ndim > 1:
            audio = audio.mean(axis=1)  # mono
        # soundfile reads as float64; convert to int16
        audio = np.clip(audio, -1.0, 1.0)
        pcm = (audio * 32767).astype(np.int16)
        return pcm.tobytes()


def synthesize_voice_sync(text: str) -> bytes:
    """Synchronous wrapper for synthesize_voice."""
    return asyncio.run(synthesize_voice(text))


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------
async def process_turn(audio_bytes: bytes) -> bytes:
    """Full pipeline: STT -> RAG -> LLM -> TTS+RVC -> PCM bytes."""
    text = transcribe(audio_bytes)
    if not text.strip():
        return b""

    context = retrieve_context(text)
    response = generate_response(text, context)
    if not response.strip():
        return b""

    pcm = await synthesize_voice(response)
    return pcm