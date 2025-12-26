import os
import json
from django.conf import settings
from django.shortcuts import render

from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework import status

from .audio_utils import convert_to_wav
from .utils_whisper import transcribe_whisper
from .utils_vosk import transcribe_vosk
from .nlp_models import embed_arabert, analyse_semantique
from .models_multitask import predict_multitask
from .utils_llama import analyze_text_llama
from django.http import JsonResponse
from .utils_qwen import summarize_ar


# --------------------------------------------------
# Sauvegarde fichier uploaded
# --------------------------------------------------

def save_uploaded_file(file_obj):
    upload_dir = settings.MEDIA_ROOT
    os.makedirs(upload_dir, exist_ok=True)
    file_path = os.path.join(upload_dir, file_obj.name)

    with open(file_path, "wb+") as destination:
        for chunk in file_obj.chunks():
            destination.write(chunk)

    return file_path


# --------------------------------------------------
# API : WHISPER
# --------------------------------------------------

@api_view(["POST"])
def whisper_api(request):

    audio = request.FILES.get("audio")
    if not audio:
        return Response(
            {"error": "Aucun fichier audio fourni (clé 'audio')."},
            status=400
        )

    file_path = save_uploaded_file(audio)

    try:
        result = transcribe_whisper(file_path)
    except Exception as e:
        return Response({"error": str(e)}, status=500)

    return Response({
        "success": True,
        "engine": result["engine"],
        "text": result["text"],
        "language": result.get("language"),
        "time_seconds": result["time_seconds"],
    })


# --------------------------------------------------
# API : VOSK
# --------------------------------------------------

@api_view(["POST"])
def vosk_api(request):

    audio = request.FILES.get("audio")
    if not audio:
        return Response({"error": "Aucun fichier audio fourni."}, status=400)

    file_path = save_uploaded_file(audio)

    try:
        file_path = convert_to_wav(file_path)
    except Exception as e:
        return Response({"error": f"Erreur conversion WAV : {e}"}, status=500)

    try:
        result = transcribe_vosk(file_path)
    except Exception as e:
        return Response({"error": f"Erreur Vosk : {e}"}, status=500)

    return Response({
        "success": True,
        "engine": result["engine"],
        "text": result["text"],
        "time_seconds": result["time_seconds"],
    })


# --------------------------------------------------
# Pages HTML
# --------------------------------------------------

def upload_page(request):
    return render(request, "upload.html")


def analyze_page(request):
    return render(request, "analyze.html")


def test_multitask_page(request):
    return render(request, "test_multitask.html")


def semantic_demo(request):
    result = None
    if request.method == "POST":
        text = request.POST.get("text", "")
        result = analyse_semantique(text)
    return render(request, "semantic_demo.html", {"result": result})


# --------------------------------------------------
# API Analyse LLaMA
# --------------------------------------------------

@api_view(["POST"])
def analyze_api(request):

    text = request.data.get("text", "").strip()
    if text == "":
        return Response({"error": "Veuillez fournir 'text'."}, status=400)

    try:
        result = analyze_text_llama(text)
        return Response({"success": True, "analysis": result})
    except Exception as e:
        return Response({"error": f"Erreur analyse IA : {e}"}, status=500)


# --------------------------------------------------
# API MultiTask BERT
# --------------------------------------------------

@api_view(["POST"])
def predict_multitask_api(request):

    text = request.data.get("text", "").strip()
    if not text:
        return Response({"error": "Veuillez fournir 'text'."}, status=400)

    try:
        result = predict_multitask(text)
    except Exception as e:
        return Response({"error": f"Erreur modèle : {e}"}, status=500)

    return Response({
        "success": True,
        "model": "MultiTaskBERT",
        "input_text": text,
        "result": result
    })


# --------------------------------------------------
# API EMBEDDINGS ARABERT
# --------------------------------------------------

@api_view(["POST"])
def arabert_embedding_api(request):

    text = request.data.get("text", "").strip()
    if not text:
        return Response({"error": "Veuillez fournir 'text'."}, status=400)

    result = embed_arabert(text)
    return Response(result)


# --------------------------------------------------
# 🔥🔥 API JSON Analyse Sémantique (corrigée)
# --------------------------------------------------

@api_view(["POST"])
def semantic_api(request):

    text = request.data.get("text", "").strip()
    if not text:
        return Response({"error": "Veuillez fournir 'text'."}, status=400)

    try:
        raw_result = analyse_semantique(text)  # string JSON

        try:
            # convertir le string JSON en objet Python
            parsed = json.loads(raw_result)
        except Exception:
            # si jamais pas JSON valide, renvoyer brut
            parsed = raw_result

        return Response({
            "success": True,
            "result": parsed
        }, status=200)

    except Exception as e:
        return Response({"error": str(e)}, status=500)


# --------------------------------------------------
# QWEN Résumé
# --------------------------------------------------

def summarize_qwen_page(request):
    summary = None

    if request.method == "POST":
        text = request.POST.get("text", "").strip()
        if text:
            summary = summarize_ar(text)

    return render(request, "summarize_qwen.html", {"summary": summary})


def summarize_qwen_api(request):

    if request.method != "POST":
        return JsonResponse({"error": "Use POST with 'text' field"}, status=400)

    text = request.POST.get("text", "").strip()
    if not text:
        return JsonResponse({"error": "Missing 'text' field"}, status=400)

    summary = summarize_ar(text)
    return JsonResponse({"summary": summary})
#ajouter des BASE 
#Création de compte (REGISTER)
from django.contrib.auth.models import User
from rest_framework.decorators import api_view
from rest_framework.response import Response

@api_view(['POST'])
def register(request):
    username = request.data.get("email")   # on utilise email comme username
    email = request.data.get("email")
    password = request.data.get("password")

    if not email or not password:
        return Response({"error": "Champs manquants"}, status=400)

    if User.objects.filter(username=username).exists():
        return Response({"error": "Compte déjà existant"}, status=400)

    user = User.objects.create_user(
        username=username,
        email=email,
        password=password
    )

    return Response({"message": "Compte créé avec succès"}, status=201)

#Connexion (LOGIN)
from django.contrib.auth import authenticate
from rest_framework.decorators import api_view
from rest_framework.response import Response

@api_view(['POST'])
def login(request):
    email = request.data.get("email")
    password = request.data.get("password")

    user = authenticate(username=email, password=password)

    if user is None:
        return Response({"error": "Email ou mot de passe incorrect"}, status=401)

    return Response({
        "message": "Connexion réussie",
        "username": user.username
    })


@api_view(['POST'])
def update_profile(request):
    email = request.data.get("email")
    first_name = request.data.get("firstName", "")
    last_name = request.data.get("lastName", "")
    new_email = request.data.get("newEmail", email)

    user = User.objects.filter(email=email).first()
    if not user:
        return Response({"error": "Utilisateur introuvable"}, status=404)

    user.first_name = first_name
    user.last_name = last_name
    user.email = new_email
    user.username = new_email  # IMPORTANT si username=email
    user.save()

    return Response({"message": "Profil mis à jour avec succès"})

from django.contrib.auth.hashers import check_password

@api_view(['POST'])
def change_password(request):
    email = request.data.get("email")
    old_password = request.data.get("oldPassword")
    new_password = request.data.get("newPassword")

    user = User.objects.filter(email=email).first()
    if not user:
        return Response({"error": "Utilisateur introuvable"}, status=404)

    if not user.check_password(old_password):
        return Response({"error": "Ancien mot de passe incorrect"}, status=400)

    user.set_password(new_password)  # HASH DJANGO
    user.save()

    return Response({"message": "Mot de passe modifié avec succès"})
