from django.urls import path
from .views import register, login
from .views import (
    whisper_api, 
    vosk_api, 
    upload_page, 
    analyze_api,
    analyze_page,
    semantic_demo,
    semantic_api,     # 🔥 API JSON analyse sémantique
    summarize_qwen_api,
    summarize_qwen_page,
    predict_multitask_api,
    test_multitask_page,
    update_profile,
    change_password,

)

urlpatterns = [
    # ---------------------------
    # 🔹 Pages HTML
    # ---------------------------
    path('', upload_page, name='upload_page'),
    path('upload/', upload_page, name='upload_page'),
    path('upload_page/', upload_page, name='upload_page'),

    path("analyze_page/", analyze_page, name="analyze_page"),
    path("semantic-demo/", semantic_demo, name="semantic_demo"),
    path("summarize/", summarize_qwen_page, name="summarize_page"),
    path("test/multitask/", test_multitask_page, name="test_multitask"),

    # ---------------------------
    # 🔹 APIs Audio (Whisper / Vosk)
    # ---------------------------
    path('transcribe/whisper/', whisper_api, name='whisper_api'),
    path('transcribe/vosk/', vosk_api, name='vosk_api'),

    # ---------------------------
    # 🔹 API Analyse LLaMA
    # ---------------------------
    path("analyze/", analyze_api, name="analyze_api"),

    # ---------------------------
    # 🔹 API Analyse Sémantique
    # ---------------------------
    path("semantic/api/", semantic_api, name="semantic_api"),  # 🔥 ajout important

    # ---------------------------
    # 🔹 QWEN Résumé (JSON)
    # ---------------------------
    path('summarize/qwen/', summarize_qwen_api, name='summarize_qwen'),

    # ---------------------------
    # 🔹 MultiTask BERT
    # ---------------------------test


    
    path("predict/multitask/", predict_multitask_api, name="predict_multitask"),
    # login+creation
    path("register/", register),
    path("login/", login),
    path("update-profile/", update_profile),
    path("change-password/", change_password),
]
