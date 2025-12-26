import os
import torch
from openai import OpenAI
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModel

# ============================================================
# 🔹 Initialisation du client OpenAI
# ============================================================

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# ============================================================
# 🔹 MODEL 1 : Classification AraBERT
# ============================================================

CLASSIFIER_MODEL_NAME = "aubmindlab/bert-base-arabertv2"

classifier_tokenizer = AutoTokenizer.from_pretrained(CLASSIFIER_MODEL_NAME)
classifier_model = AutoModelForSequenceClassification.from_pretrained(CLASSIFIER_MODEL_NAME)


def predict_multitask(text):
    """
    Classification simple avec AraBERT
    """
    inputs = classifier_tokenizer(text, return_tensors="pt", padding=True, truncation=True)

    with torch.no_grad():
        outputs = classifier_model(**inputs)

    logits = outputs.logits
    probs = torch.softmax(logits, dim=1)
    predicted_class = torch.argmax(probs, dim=1).item()

    return {
        "model": "AraBERT-Classifier",
        "text": text,
        "label": int(predicted_class),
        "confidence": float(probs[0][predicted_class])
    }


# ============================================================
# 🔹 MODEL 2 : Embedding AraBERT
# ============================================================

EMBED_MODEL_NAME = "aubmindlab/bert-base-arabertv2"

embed_tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL_NAME)
embed_model = AutoModel.from_pretrained(EMBED_MODEL_NAME)


def embed_arabert(text):
    """
    Embedding 768D
    """
    inputs = embed_tokenizer(text, return_tensors="pt", padding=True, truncation=True)

    with torch.no_grad():
        outputs = embed_model(**inputs)

    embedding = outputs.last_hidden_state.mean(dim=1).squeeze().tolist()

    return {
        "model": "AraBERT-Embedding",
        "embedding": embedding,
        "text": text
    }


# ============================================================
# 🔹 MODEL 3 : Analyse sémantique GPT-4o-mini (Multilingue + Darija)
# ============================================================

def analyse_semantique(texte):
    """
    Analyse sémantique multilingue :
    - si le texte est en arabe → réponse en arabe
    - si le texte est en darija → réponse en darija
    - si le texte est en français → réponse en français
    - si mélange → réponse dans la langue dominante détectée

    Output : JSON strictement valide + traduction française + reformulation en فصحى.
    """

    prompt = f"""
أنت مساعد متخصص في التحليل الدلالي متعدد اللغات (العربية الفصحى، الدارجة التونسية، الفرنسية، الإنجليزية).
You must auto-detect the language of the input text and respond accordingly.

🔍 **Règle principale :**
- Le JSON doit être rédigé DANS LA LANGUE DU TEXTE D’ENTRÉE.
  ✔️ Texte arabe → JSON en arabe  
  ✔️ Texte en darija → JSON en darija  
  ✔️ Texte français → JSON en français  
  ✔️ Texte mixte → JSON dans la langue dominante  

🔍 **Champs spéciaux :**
- "traduction_fr" : toujours en français
- "reformulation_ar" : toujours en arabe فصحى (msa)

النص للتحليل :
---
{texte}
---

⚠️ IMPORTANT :
- DO NOT output anything outside the JSON.
- JSON must be VALID and COMPLETE.
- All fields MUST be filled correctly.

Retourne UNIQUEMENT ce JSON rempli :

{{
  "theme": "<thème du texte>",
  "intention": "<but du texte>",
  "resume": "<résumé dans la LANGUE DU TEXTE>",
  "entites": ["<entité1>", "<entité2>"],
  "sentiment": "<sentiment général>",
  "emotions": ["<émotion1>", "<émotion2>"],
  "traduction_fr": "<traduction fidèle en français>",
  "reformulation_ar": "<reformulation en arabe فصحى>"
}}
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content
