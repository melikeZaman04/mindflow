from django.db import models
import json


class JournalEntry(models.Model):
    """Günlük girişi modeli - kullanıcı metni ve NLP analiz sonuçları"""
    
    # Kullanıcı girişi
    text = models.TextField(verbose_name="Günlük Metni")
    entry_date = models.DateField(auto_now_add=True, verbose_name="Giriş Tarihi")
    created_at = models.DateTimeField(auto_now_add=True, verbose_name="Oluşturulma Zamanı")
    
    # NLP Analiz Sonuçları
    predicted_class_id = models.IntegerField(
        null=True, blank=True,
        verbose_name="Tahmin Edilen Sınıf ID",
        help_text="0=anksiyete, 1=bipolar, 2=depresyon, 3=normal, 4=stres"
    )
    predicted_class_label = models.CharField(
        max_length=50, null=True, blank=True,
        verbose_name="Tahmin Edilen Sınıf (İngilizce)"
    )
    predicted_class_name_tr = models.CharField(
        max_length=50, null=True, blank=True,
        verbose_name="Tahmin Edilen Sınıf (Türkçe)"
    )
    confidence = models.FloatField(
        null=True, blank=True,
        verbose_name="Güven Skoru (%)"
    )
    
    # Tüm sınıfların olasılıkları (JSON olarak)
    probabilities_json = models.TextField(
        null=True, blank=True,
        verbose_name="Tüm Olasılıklar (JSON)"
    )
    
    class Meta:
        verbose_name = "Günlük Girişi"
        verbose_name_plural = "Günlük Girişleri"
        ordering = ['-created_at']
    
    def __str__(self):
        return f"{self.entry_date} - {self.predicted_class_name_tr or 'Analiz Edilmedi'}"
    
    @property
    def probabilities(self):
        """JSON olasılıklarını dict olarak döndür"""
        if self.probabilities_json:
            return json.loads(self.probabilities_json)
        return {}
    
    @probabilities.setter
    def probabilities(self, value):
        """Dict olasılıklarını JSON olarak kaydet"""
        self.probabilities_json = json.dumps(value, ensure_ascii=False)
    
    def get_risk_level(self):
        """Risk seviyesini döndür"""
        if self.predicted_class_label in ['depresyon', 'bipolar']:
            if self.confidence and self.confidence > 80:
                return 'high'
            return 'medium'
        elif self.predicted_class_label in ['anksiyete', 'stres']:
            return 'medium'
        return 'low'
    
    def get_recommendation(self):
        """Sınıfa göre öneri döndür"""
        recommendations = {
            'depresyon': 'Profesyonel destek almanızı öneririz. Bir psikolog veya psikiyatrist ile görüşmeyi düşünebilirsiniz.',
            'anksiyete': 'Nefes egzersizleri ve meditasyon yardımcı olabilir. Belirtiler devam ederse profesyonel destek alın.',
            'stres': 'Düzenli egzersiz ve uyku önemli. Stres yönetimi teknikleri öğrenmeyi düşünün.',
            'bipolar': 'Bu belirtiler önemli olabilir. Lütfen bir ruh sağlığı uzmanına danışın.',
            'normal': 'Durumunuz dengeli görünüyor. Sağlıklı alışkanlıklarınızı sürdürün.'
        }
        return recommendations.get(self.predicted_class_label, '')


class AnalysisLog(models.Model):
    """Sadece analiz yapılan metinler için log (günlüğe kaydetmeden)"""
    
    text = models.TextField(verbose_name="Analiz Edilen Metin")
    predicted_class_label = models.CharField(max_length=50, verbose_name="Tahmin")
    confidence = models.FloatField(verbose_name="Güven Skoru")
    probabilities_json = models.TextField(verbose_name="Olasılıklar")
    analyzed_at = models.DateTimeField(auto_now_add=True, verbose_name="Analiz Zamanı")
    
    class Meta:
        verbose_name = "Analiz Logu"
        verbose_name_plural = "Analiz Logları"
        ordering = ['-analyzed_at']
    
    def __str__(self):
        return f"{self.analyzed_at} - {self.predicted_class_label}"
