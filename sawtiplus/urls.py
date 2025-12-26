from django.contrib import admin
from django.urls import path, include
from django.conf import settings
from django.conf.urls.static import static
from api.views import semantic_api

urlpatterns = [
    path('admin/', admin.site.urls),
    path('api/', include('api.urls')),  # 🔥 routes app API

    # 🔥 API JSON Analyse Sémantique
    path("semantic/api/", semantic_api, name="semantic_api"),
]

if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
