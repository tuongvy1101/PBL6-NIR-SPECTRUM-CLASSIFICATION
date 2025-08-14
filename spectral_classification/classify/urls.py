from django.urls import path
from .views import classify_spectrum

urlpatterns = [
    path('classify/', classify_spectrum, name='classify_spectrum'),
]
