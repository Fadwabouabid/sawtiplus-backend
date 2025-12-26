import subprocess
import os

def convert_to_wav(input_file):
    """
    Convertit un fichier audio (mp3, etc) en wav mono 16kHz.
    Nécessite ffmpeg installé et disponible dans le PATH.
    """
    base, ext = os.path.splitext(input_file)
    output_file = base + "_16k.wav"

    cmd = [
        "ffmpeg", "-y",
        "-i", input_file,
        "-ac", "1",        # mono
        "-ar", "16000",    # 16 kHz
        output_file
    ]

    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    return output_file
