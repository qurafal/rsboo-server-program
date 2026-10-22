# DEPRECATED: Replaced by laptop_test.py
# This file is kept for reference. Use laptop_test.py for local testing.
# It still uses the old Ollama-based pipeline and divergent config.
import asyncio
import os
import requests
import pygame
import edge_tts
import speech_recognition as sr
from rvc_python.infer import RVCInference

# ==================== KONFIGURASI ====================
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:7b"  # Atau 7b sesuai pilihanmu sebelumnya
VOICE = "id-ID-GadisNeural"

TTS_AUDIO_FILE = "temp_edge_tts.wav"
RVC_AUDIO_FILE = "final_rvc_response.wav"

RVC_MODEL_PATH = "karakterku.pth" 
RVC_INDEX_PATH = ""               
PITCH_SHIFT = 4                   
DEVICE = "cuda:0"                 

# ==================== INISIALISASI RVC ====================
print("[System] Memuat model RVC ke GPU...")
rvc = RVCInference(device=DEVICE)
if os.path.exists(RVC_MODEL_PATH):
    rvc.load_model(RVC_MODEL_PATH)
    rvc.set_params(
        f0method="pm", # Tetap gunakan pm atau rmvpe sesuai uji coba VRAM-mu
        f0up_key=PITCH_SHIFT,
        index_path=RVC_INDEX_PATH if os.path.exists(RVC_INDEX_PATH) else "",
        index_rate=0.5
    )
else:
    print(f"[Warning] File model '{RVC_MODEL_PATH}' tidak ditemukan!")

# ==================== FUNGSI STT (MIC) ====================
def listen_to_mic():
    """Mendengarkan suara dari microphone dan mengubahnya ke teks"""
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("\n🎤 [Mic Aktif] Silakan bicara... (Otomatis berhenti jika kamu diam)")
        # Menyesuaikan dengan suara bising latar belakang selama 0.5 detik
        recognizer.adjust_for_ambient_noise(source, duration=0.5)
        try:
            # Mendengarkan suara (timeout=5 detik nunggu orang ngomong, phrase_time_limit=15 detik ngomong)
            audio = recognizer.listen(source, timeout=5, phrase_time_limit=15)
            print("⏳ [Mic] Memproses suaramu...")
            text = recognizer.recognize_google(audio, language="id-ID")
            return text
        except sr.WaitTimeoutError:
            print("❌ [Mic] Tidak ada suara yang terdengar.")
            return ""
        except sr.UnknownValueError:
            print("❌ [Mic] Suara tidak jelas atau tidak dikenali.")
            return ""
        except Exception as e:
            print(f"❌ [Mic] Error STT: {e}")
            return ""

# ==================== FUNGSI LAINNYA ====================
def query_ollama(prompt):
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
    # Kecepatan sudah dinaikkan 15% sesuai permintaanmu sebelumnya
    communicate = edge_tts.Communicate(text, VOICE, rate='+15%')
    await communicate.save(output_file)

def apply_rvc(input_wav, output_wav):
    rvc.infer_file(input_wav, output_wav)

def play_audio(file_path):
    pygame.mixer.init()
    pygame.mixer.music.load(file_path)
    pygame.mixer.music.play()
    while pygame.mixer.music.get_busy():
        pygame.time.Clock().tick(10)
    pygame.mixer.quit()

def main():
    print("\n=== AI Voice Assistant (STT + Ollama + Edge TTS + RVC) ===")
    
    while True:
        print("-" * 50)
        print("⌨️  Ketik pesanmu lalu [ENTER]")
        print("🎙️  Atau KOSONGKAN dan tekan [ENTER] untuk bicara via Mic")
        print("❌ Ketik 'exit' untuk keluar.")
        
        user_input = input("\nPilihanmu: ")
        
        if user_input.lower() in ["exit", "keluar"]:
            print("Sampai jumpa!")
            break
            
        # Jika user hanya menekan Enter kosong, aktifkan Mic
        if not user_input.strip():
            user_input = listen_to_mic()
            # Jika STT gagal/kosong, ulangi loop
            if not user_input:
                continue
            print(f"Kamu (via Mic): {user_input}")

        print("\n🧠 AI sedang berpikir...")
        ai_response = query_ollama(user_input)
        print(f"AI: {ai_response}\n")

        print("[1/3] Generate suara dasar...")
        asyncio.run(generate_speech(ai_response, TTS_AUDIO_FILE))

        print("[2/3] Konversi RVC...")
        apply_rvc(TTS_AUDIO_FILE, RVC_AUDIO_FILE)

        print("[3/3] Memutar audio...\n")
        play_audio(RVC_AUDIO_FILE)

        for f in [TTS_AUDIO_FILE, RVC_AUDIO_FILE]:
            if os.path.exists(f):
                try: os.remove(f)
                except: pass

if __name__ == "__main__":
    main()