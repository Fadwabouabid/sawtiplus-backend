from django.test import TestCase

# Create your tests here.
# api/nlp_models.py

from openai import OpenAI
import os

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def analyse_semantique(texte):
    prompt = f"""
    Analyse sémantiquement le texte suivant et retourne un JSON structuré :

    Texte :
    ---
    {texte}
    ---

    Champs attendus :
    - theme
    - intention
    - resume
    - entites
    - sentiment
    - emotions
    - traduction_fr
    - reformulation_ar
    """

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content
