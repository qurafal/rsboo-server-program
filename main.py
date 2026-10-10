import asyncio
import os
import requests
import pygame
import edge_tts
from rvc_python.infer import RVCInference

# ==================== KONFIGURASI ====================
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:7b" 
VOICE = "id-ID-GadisNeural"

# File Temporer
TTS_AUDIO_FILE = "temp_edge_tts.wav"
RVC_AUDIO_FILE = "final_rvc_response.wav"

# Konfigurasi RVC
RVC_MODEL_PATH = "mi-test.pth" # Ganti dengan nama file modelmu
RVC_INDEX_PATH = ""               # Kosongkan jika tidak ada file .index
PITCH_SHIFT = 6                   # +4 sampai +8 untuk suara karakter yang lebih imut
DEVICE = "cuda:0"                 # Ubah ke "cpu" jika tidak ada GPU NVIDIA

# ==================== INISIALISASI RVC ====================
print("[System] Memuat model RVC ke memory...")
rvc = RVCInference(device=DEVICE)
if os.path.exists(RVC_MODEL_PATH):
    rvc.load_model(RVC_MODEL_PATH)
    rvc.set_params(
        f0method="pm",
        f0up_key=PITCH_SHIFT,
        index_path=RVC_INDEX_PATH if os.path.exists(RVC_INDEX_PATH) else "",
        index_rate=0.5
    )
else:
    print(f"[Warning] File model '{RVC_MODEL_PATH}' tidak ditemukan!")

# ==========================================================

def query_ollama(prompt):
    """Mengirim pesan ke Ollama"""
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "system": "Kamu adalah asisten virtual dengan suara karakter perempuan ceria. Gunakan bahasa Indonesia sehari-hari yang natural dan ramah, seperti berbicara dengan teman akrab. Gunakan tanda baca koma (,) untuk jeda napas, dan akhiri kalimat dengan tanda seru atau tanya agar intonasinya naik. Jangan gunakan kata gaul yang terkesan dipaksakan."
    }
    try:
        response = requests.post(OLLAMA_URL, json=payload)
        response.raise_for_status()
        return response.json().get("response", "")
    except Exception as e:
        return f"Waduh, koneksi ke Ollama terputus: {e}"

async def generate_speech(text, output_file):
    """Generate suara dasar"""
    communicate = edge_tts.Communicate(text, VOICE, rate = '+8%')
    await communicate.save(output_file)

def apply_rvc(input_wav, output_wav):
    """Konversi suara dasar ke suara karakter"""
    rvc.infer_file(input_wav, output_wav)

def play_audio(file_path):
    """Memutar audio"""
    pygame.mixer.init()
    pygame.mixer.music.load(file_path)
    pygame.mixer.music.play()
    while pygame.mixer.music.get_busy():
        pygame.time.Clock().tick(10)
    pygame.mixer.quit()

def main():
    print("\n=== AI Voice Assistant (Ollama + Edge TTS + RVC) ===")
    print("Ketik 'exit' untuk keluar.\n")
    
    while True:
        user_input = input("Anda: ")
        if user_input.lower() in ["exit", "keluar"]:
            print("Sampai jumpa!")
            break
        if not user_input.strip():
            continue

        print("\nAI sedang berpikir...")
        ai_response = query_ollama(user_input)
        print(f"AI: {ai_response}\n")

        print("[1/3] Generate suara dasar...")
        asyncio.run(generate_speech(ai_response, TTS_AUDIO_FILE))

        print("[2/3] Konversi RVC...")
        apply_rvc(TTS_AUDIO_FILE, RVC_AUDIO_FILE)

        print("[3/3] Memutar audio...\n")
        play_audio(RVC_AUDIO_FILE)

        # Hapus file temp agar folder rapi
        for f in [TTS_AUDIO_FILE, RVC_AUDIO_FILE]:
            if os.path.exists(f):
                try: os.remove(f)
                except: pass

if __name__ == "__main__":
    main()