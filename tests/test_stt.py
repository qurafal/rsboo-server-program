"""Speech-to-text only test: audio file or microphone -> transcribe -> text.

Induk: stt-test.py (dipindahkan dari root).
STT sekarang melalui pipeline.transcribe() yang menggunakan Faster-Whisper
lokal (bukan Google SpeechRecognition API).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import speech_recognition as sr

from pipeline import transcribe


def transcribe_file(path: str) -> str:
    """Read a WAV file and run STT on its PCM bytes."""
    with sr.AudioFile(path) as source:
        audio = sr.Recognizer().record(source)
    # AudioFile gives us frame_data + sample_rate + sample_width
    recognizer = sr.Recognizer()
    return transcribe(audio.frame_data)


def transcribe_mic() -> str:
    """Record from microphone until silence, then run STT."""
    recognizer = sr.Recognizer()
    with sr.Microphone(sample_rate=16000) as source:
        print("[STT] Adjusting for ambient noise...", flush=True)
        recognizer.adjust_for_ambient_noise(source, duration=0.5)
        print("[STT] Speaking now... (auto-stops on silence)", flush=True)
        try:
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=15)
        except sr.WaitTimeoutError:
            print("[STT] No speech detected within timeout.")
            return ""
    return transcribe(audio.frame_data)


def main() -> int:
    parser = argparse.ArgumentParser(description="STT-only test: audio/mic -> text")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--file", help="Path to a WAV audio file to transcribe")
    group.add_argument("--mic", action="store_true", help="Use the microphone")
    args = parser.parse_args()

    try:
        if args.mic:
            text = transcribe_mic()
        else:
            text = transcribe_file(args.file)
    except Exception as e:
        print(f"[STT] ERROR: {e}")
        return 1

    if not text.strip():
        print("[STT] FAIL: no text recognized (empty result).")
        return 1

    print(f"[STT] OK: {text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
