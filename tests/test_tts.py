"""Text-to-speech only test: text -> synthesize_voice -> WAV file (+ playback).

Induk: tts-test.py (dipindahkan dari root).
"""
from __future__ import annotations

import argparse
import asyncio
import io
import sys
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import synthesize_voice


def pcm_to_wav(pcm: bytes, sample_rate: int = 16000) -> bytes:
    """Wrap raw int16 mono PCM bytes into a WAV container (in-memory)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser(description="TTS-only test: text -> PCM WAV")
    parser.add_argument("text", help="Text to synthesize into speech")
    parser.add_argument(
        "--out",
        default="tts-test-output.wav",
        help="Output WAV file path (default: tts-test-output.wav)",
    )
    parser.add_argument(
        "--no-play",
        action="store_true",
        help="Skip audio playback (just save the WAV file)",
    )
    args = parser.parse_args()

    print(f"[TTS] Synthesizing: {args.text!r}")
    try:
        pcm = asyncio.run(synthesize_voice(args.text))
    except Exception as e:
        print(f"[TTS] ERROR: synthesize_voice raised: {e}")
        return 1

    if not pcm:
        print("[TTS] FAIL: empty PCM output (TTS produced no audio).")
        return 1

    wav_bytes = pcm_to_wav(pcm)
    with open(args.out, "wb") as f:
        f.write(wav_bytes)

    duration_s = len(pcm) / (2 * 16000)
    print(f"[TTS] OK: wrote {args.out} ({len(wav_bytes)} bytes, ~{duration_s:.2f}s audio)")

    if not args.no_play:
        try:
            import pygame

            pygame.mixer.init()
            pygame.mixer.music.load(io.BytesIO(wav_bytes), "wav")
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                pygame.time.Clock().tick(10)
            pygame.mixer.quit()
            print("[TTS] Playback finished.")
        except Exception as e:
            print(f"[TTS] Playback skipped (error: {e})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
