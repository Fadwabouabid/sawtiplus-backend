import os
import wave
import json
import time
from vosk import Model, KaldiRecognizer

# 📌 Chemin du modèle Vosk (ne pas charger au démarrage)
VOSK_MODEL_PATH = r"G:\SawtiPlus\SawtiPlus\vosk_model"

# 📌 On charge le modèle UNIQUEMENT quand nécessaire
vosk_model = None

def load_vosk_model():
    global vosk_model

    # Déjà chargé ?
    if vosk_model is not None:
        return vosk_model

    # Vérifier dossier
    if not os.path.isdir(VOSK_MODEL_PATH):
        raise RuntimeError(
            f"Le dossier du modèle Vosk n'existe pas : {VOSK_MODEL_PATH}"
        )

    print("🔄 Chargement du modèle Vosk (lazy load)...")
    vosk_model = Model(VOSK_MODEL_PATH)
    print("✅ Vosk prêt.")
    return vosk_model


def transcribe_vosk(file_path):
    model = load_vosk_model()

    wf = wave.open(file_path, "rb")

    if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != 16000:
        wf.close()
        raise ValueError("Le fichier WAV doit être mono 16kHz 16bits pour Vosk")

    rec = KaldiRecognizer(model, wf.getframerate())
    rec.SetWords(True)

    start = time.time()
    text = ""

    while True:
        data = wf.readframes(4000)
        if len(data) == 0:
            break
 
        if rec.AcceptWaveform(data):
            result = json.loads(rec.Result())
            text += " " + result.get("text", "")

    final_result = json.loads(rec.FinalResult())
    text += " " + final_result.get("text", "")

    duration = round(time.time() - start, 2)
    wf.close()

    return {
        "engine": "vosk",
        "text": text.strip(),
        "time_seconds": duration,
    }
