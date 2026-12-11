"""Test script: Text input -> RAG -> LLM -> TTS+RVC -> Audio playback via pygame."""
import asyncio
import pygame
from pipeline import retrieve_context, generate_response, synthesize_voice, init_all_models


async def process_text_to_audio(text: str) -> bytes:
    """Run RAG + LLM + TTS pipeline on input text."""
    context = retrieve_context(text)
    response = generate_response(text, context)
    if not response.strip():
        return b""
    pcm = await synthesize_voice(response)
    return pcm


def play_audio(pcm_bytes: bytes):
    """Play PCM audio via pygame."""
    pygame.mixer.init(frequency=16000, size=-16, channels=1)
    sound = pygame.mixer.Sound(buffer=pcm_bytes)
    sound.play()
    while pygame.mixer.get_busy():
        pygame.time.wait(100)


async def main():
    print("Initializing models...")
    await init_all_models()
    print("Ready. Type text to generate audio (Ctrl+C to exit).\n")

    while True:
        try:
            text = input("Input text: ").strip()
            if not text:
                continue

            print(f"Processing: {text}")
            pcm = await process_text_to_audio(text)

            if pcm:
                print("Playing audio...")
                play_audio(pcm)
                print("Done.\n")
            else:
                print("No audio generated.\n")

        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}\n")


if __name__ == "__main__":
    asyncio.run(main())