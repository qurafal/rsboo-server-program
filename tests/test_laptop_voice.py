"""Local voice test: mic -> pipeline -> speaker.

Induk: laptop_test.py (dipindahkan dari root).
"""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pyaudio

from config import settings
from pipeline import process_turn

# Audio constants
CHUNK = 1024
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = settings.ws_sample_rate  # 16000
SILENCE_THRESHOLD = 500  # RMS energy threshold for speech
SILENCE_TIMEOUT_S = settings.vad_silence_timeout_ms / 1000.0


def _rms(chunk: bytes) -> float:
    samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float64)
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples ** 2)))


def record_until_silence(p: pyaudio.PyAudio) -> bytes:
    """Record from mic until silence is detected past the timeout."""
    stream = p.open(
        format=FORMAT,
        channels=CHANNELS,
        rate=RATE,
        input=True,
        frames_per_buffer=CHUNK,
    )
    buffer = bytearray()
    last_speech: float | None = None

    print("\n[Mic] Dengarkan... (otomatis berhenti jika diam)")

    try:
        while True:
            data = stream.read(CHUNK, exception_on_overflow=False)
            buffer.extend(data)

            chunk_rms = _rms(data)
            if chunk_rms > SILENCE_THRESHOLD:
                last_speech = time.time()
            elif last_speech is not None:
                elapsed = time.time() - last_speech
                if elapsed > SILENCE_TIMEOUT_S:
                    break
    finally:
        stream.stop_stream()
        stream.close()

    return bytes(buffer)


def play_pcm(p: pyaudio.PyAudio, pcm: bytes) -> None:
    """Play raw PCM 16-bit 16kHz mono bytes through speaker."""
    stream = p.open(
        format=FORMAT,
        channels=CHANNELS,
        rate=RATE,
        output=True,
        frames_per_buffer=CHUNK,
    )
    try:
        # Stream in chunks
        for i in range(0, len(pcm), CHUNK * 2):
            stream.write(pcm[i : i + CHUNK * 2])
    finally:
        stream.stop_stream()
        stream.close()


def main() -> None:
    print("\n=== AI Voice Assistant (Local Test) ===")
    print("Tekan [ENTER] untuk bicara via mic, 'exit' untuk keluar.\n")

    p = pyaudio.PyAudio()

    try:
        while True:
            user_input = input("Tekan [ENTER] untuk bicara (atau 'exit'): ")
            if user_input.lower() in ["exit", "keluar"]:
                print("Sampai jumpa!")
                break

            audio = record_until_silence(p)
            if not audio.strip(b"\x00"):
                print("Tidak ada suara yang terdeteksi.")
                continue

            print("Processing...")
            response_pcm = asyncio.run(process_turn(audio))
            if not response_pcm:
                print("Tidak ada respons.")
                continue

            print("Memutar respons...")
            play_pcm(p, response_pcm)
            print()
    finally:
        p.terminate()


if __name__ == "__main__":
    main()
