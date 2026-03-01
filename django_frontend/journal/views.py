from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.db.models import Count
from django.db.models.functions import TruncDate
from datetime import datetime, timedelta
import json

from .models import JournalEntry, AnalysisLog
from .nlp_service import analyze_text, get_model_info


def home(request):
    """Ana sayfa"""
    return render(request, 'home.html')


def journal(request):
    """Günlük yazma sayfası"""
    return render(request, 'journal.html')


def analytics(request):
    """Analiz sayfası"""
    return render(request, 'analytics.html')


def resources(request):
    """Yardım kaynakları sayfası"""
    return render(request, 'resources.html')


# ============================================================
# API ENDPOINTS - Doğrudan Django ile
# ============================================================

@csrf_exempt
def api_analyze(request):
    """
    Metin analizi - NLP modeli ile
    POST: {"text": "metin"}
    """
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            text = data.get('text', '').strip()
            
            if not text:
                return JsonResponse({'error': 'Metin gerekli'}, status=400)
            
            # NLP analizi yap
            result = analyze_text(text)
            
            # Analiz loguna kaydet (opsiyonel)
            if result.get('predicted_class_label'):
                AnalysisLog.objects.create(
                    text=text[:500],  # İlk 500 karakter
                    predicted_class_label=result['predicted_class_label'],
                    confidence=result['confidence'],
                    probabilities_json=json.dumps(result['probabilities'])
                )
            
            return JsonResponse(result)
            
        except json.JSONDecodeError:
            return JsonResponse({'error': 'Geçersiz JSON'}, status=400)
        except Exception as e:
            return JsonResponse({'error': str(e)}, status=500)
    
    return JsonResponse({'error': 'Method not allowed'}, status=405)


@csrf_exempt
def api_journals(request):
    """
    Günlük CRUD işlemleri
    GET: Tüm günlükleri listele
    POST: Yeni günlük ekle ve analiz et
    """
    if request.method == 'GET':
        try:
            entries = JournalEntry.objects.all()[:50]  # Son 50 kayıt
            
            data = [{
                'id': entry.id,
                'text': entry.text,
                'entry_date': entry.entry_date.isoformat(),
                'created_at': entry.created_at.isoformat(),
                'predicted_class_id': entry.predicted_class_id,
                'predicted_class_label': entry.predicted_class_label,
                'predicted_class_name_tr': entry.predicted_class_name_tr,
                'confidence': entry.confidence,
                'probabilities': entry.probabilities,
                'risk_level': entry.get_risk_level(),
                'recommendation': entry.get_recommendation()
            } for entry in entries]
            
            return JsonResponse(data, safe=False)
            
        except Exception as e:
            return JsonResponse({'error': str(e)}, status=500)
    
    elif request.method == 'POST':
        try:
            data = json.loads(request.body)
            text = data.get('text', '').strip()
            
            if not text:
                return JsonResponse({'error': 'Metin gerekli'}, status=400)
            
            # NLP analizi yap
            analysis = analyze_text(text)
            
            # Veritabanına kaydet
            entry = JournalEntry.objects.create(
                text=text,
                predicted_class_id=analysis.get('predicted_class_id'),
                predicted_class_label=analysis.get('predicted_class_label'),
                predicted_class_name_tr=analysis.get('predicted_class_name_tr'),
                confidence=analysis.get('confidence'),
                probabilities_json=json.dumps(analysis.get('probabilities', {}))
            )
            
            return JsonResponse({
                'id': entry.id,
                'text': entry.text,
                'entry_date': entry.entry_date.isoformat(),
                'created_at': entry.created_at.isoformat(),
                'predicted_class_id': entry.predicted_class_id,
                'predicted_class_label': entry.predicted_class_label,
                'predicted_class_name_tr': entry.predicted_class_name_tr,
                'confidence': entry.confidence,
                'probabilities': entry.probabilities,
                'risk_level': entry.get_risk_level(),
                'recommendation': entry.get_recommendation(),
                'message': 'Günlük kaydedildi ve analiz edildi'
            })
            
        except json.JSONDecodeError:
            return JsonResponse({'error': 'Geçersiz JSON'}, status=400)
        except Exception as e:
            return JsonResponse({'error': str(e)}, status=500)
    
    return JsonResponse({'error': 'Method not allowed'}, status=405)


def api_summary(request):
    """
    Belirli dönem için özet istatistikler
    GET: ?period_days=30
    """
    if request.method == 'GET':
        try:
            period_days = int(request.GET.get('period_days', 30))
            start_date = datetime.now().date() - timedelta(days=period_days)
            
            entries = JournalEntry.objects.filter(entry_date__gte=start_date)
            
            # Sınıf dağılımı
            class_distribution = dict(
                entries.values('predicted_class_label')
                .annotate(count=Count('id'))
                .values_list('predicted_class_label', 'count')
            )
            
            # Günlük trend
            daily_trend = list(
                entries.annotate(date=TruncDate('entry_date'))
                .values('date')
                .annotate(count=Count('id'))
                .order_by('date')
                .values('date', 'count')
            )
            
            # Ortalama güven skoru
            avg_confidence = entries.exclude(confidence__isnull=True).values_list('confidence', flat=True)
            avg_conf = sum(avg_confidence) / len(avg_confidence) if avg_confidence else 0
            
            return JsonResponse({
                'period_days': period_days,
                'total_entries': entries.count(),
                'class_distribution': class_distribution,
                'daily_trend': [
                    {'date': item['date'].isoformat(), 'count': item['count']}
                    for item in daily_trend
                ],
                'average_confidence': round(avg_conf, 2),
                'risk_summary': {
                    'high': entries.filter(predicted_class_label__in=['depresyon', 'bipolar'], confidence__gte=80).count(),
                    'medium': entries.filter(predicted_class_label__in=['anksiyete', 'stres']).count(),
                    'low': entries.filter(predicted_class_label='normal').count()
                }
            })
            
        except Exception as e:
            return JsonResponse({'error': str(e)}, status=500)
    
    return JsonResponse({'error': 'Method not allowed'}, status=405)


def api_model_info(request):
    """Model bilgilerini döndür"""
    if request.method == 'GET':
        return JsonResponse(get_model_info())
    return JsonResponse({'error': 'Method not allowed'}, status=405)
