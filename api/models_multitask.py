import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline

print("🔄 Chargement des modèles...")

# 1) SENTIMENT ANALYSIS (arabe possible avec model multilingual)
sentiment_model = pipeline(
    "sentiment-analysis",
    model="nlptown/bert-base-multilingual-uncased-sentiment"
)

# 2) ZERO-SHOT CLASSIFICATION (logique pour thème et auteur)
zero_shot = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli"
)

print("✔️ Modèles chargés.")


# ========================================================================
#  LISTES DE CANDIDATS
# ========================================================================

THEME_CANDIDATES = [
    "accident", "famille", "travail", "discussion", "emotion",
    "animal", "autre"
]

AUTHOR_CANDIDATES = [
    "narrateur", "personnage", "dialogue", "inconnu"
]


# ========================================================================
#  FONCTION PRINCIPALE
# ========================================================================

def predict_multitask(text: str):

    if not text or text.strip() == "":
        return {"error": "Texte vide"}

    # ============= 1) THEME ===================
    theme_result = zero_shot(
        text,
        THEME_CANDIDATES
    )
    theme = theme_result["labels"][0]

    # ============= 2) AUTEUR ==================
    author_result = zero_shot(
        text,
        AUTHOR_CANDIDATES
    )
    author = author_result["labels"][0]

    # ============= 3) SENTIMENT ================
    sent = sentiment_model(text)[0]
    sent_label = sent["label"]
    
    # Convert sentiment stars → positif / neutre / negatif
    if "1" in sent_label or "2" in sent_label:
        final_sent = "negatif"
    elif "3" in sent_label:
        final_sent = "neutre"
    else:
        final_sent = "positif"

    # ============= RÉSULTATS ===================
    return {
        "theme": theme,
        "author": author,
        "sentiment": final_sent
    }
