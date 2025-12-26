import whisper
import time

# Chargement du modèle au démarrage du serveur
# Tu peux changer "small" par "base", "medium", "large", etc.
print("🔄 Chargement du modèle Whisper...")
whisper_model = whisper.load_model("small")
print("✅ Whisper prêt.")

def transcribe_whisper(audio_path: str):
    """
    Transcription avec Whisper.
    """
    start = time.time()
    result = whisper_model.transcribe(audio_path)
    elapsed = round(time.time() - start, 2)

    return {
        "engine": "whisper-small",
        "text": result.get("text", "").strip(),
        "language": result.get("language", None),
        "time_seconds": elapsed
    }
