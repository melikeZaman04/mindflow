from django.urls import path
from . import views

urlpatterns = [
    # Sayfalar
    path('', views.home, name='home'),
    path('journal/', views.journal, name='journal'),
    path('analytics/', views.analytics, name='analytics'),
    path('resources/', views.resources, name='resources'),
    
    # API endpoints - Django doğrudan (FastAPI yok)
    path('api/analyze/', views.api_analyze, name='api_analyze'),
    path('api/journals/', views.api_journals, name='api_journals'),
    path('api/summary/', views.api_summary, name='api_summary'),
    path('api/model-info/', views.api_model_info, name='api_model_info'),
]
