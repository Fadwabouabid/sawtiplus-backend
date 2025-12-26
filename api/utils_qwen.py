import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

tokenizer = None
model = None

def load_qwen():
    """
    Charger Qwen une seule fois (lazy loading)
    """
    global tokenizer, model

    if tokenizer is None or model is None:
        print("⏳ Chargement du modèle Qwen Arabic Summarizer...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            torch_dtype=torch.float32,
            device_map="cpu"     # Django tourne en CPU
        )
        print("🔥 Qwen chargé avec succès !")


def summarize_ar(text, max_tokens=200):
    """
    Résumer un texte arabe en plusieurs phrases
    """
    load_qwen()

    prompt = f"""
لخص النص التالي بشكل دقيق وواضح باللغة العربية في 3 إلى 5 جمل:

النص:
{text}

الملخص:
"""

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_tokens,
        temperature=0.2,
        top_p=0.9,
        do_sample=False
    )

    result = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Nettoyage
    if "الملخص:" in result:
        result = result.split("الملخص:")[1].strip()

    return result
