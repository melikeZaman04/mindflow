#!/usr/bin/env python3
"""
5-Sınıf Mood Classification için Hibrit Veri Stratejisi

PROBLEM:
- Kaggle verisi: Ürün/film yorumları (domain mismatch)
- Mood verisi: Sadece 25 örnek (çok az)

ÇÖZÜM: Multi-aşamalı hibrit yaklaşım

Aşama 1: Sentiment Model (Kaggle 49K) → Türkçe duygu anlama kapasitesi
Aşama 2: Sentetik Veri Üretimi → GPT/Template ile 5-sınıf veri üret
Aşama 3: Transfer + Fine-tune → Sentiment model + sentetik veri
Aşama 4: Kural Bazlı Güçlendirme → Anahtar kelime skorları ekle
"""

import pandas as pd
import random
from pathlib import Path

# =============================================================================
# AŞAMA 2: Sentetik Veri Üretimi - Template Bazlı
# =============================================================================

# Her sınıf için şablon cümleler ve varyasyonlar
TEMPLATES = {
    'depresyon': {
        'base_sentences': [
            "Bugün {zaman} hiçbir şey yapmak istemedim",
            "Kendimi {his} hissediyorum",
            "Hiçbir şeyden {eylem} artık",
            "{zaman} yataktan kalkmak çok zor geldi",
            "Eskisi gibi {aktivite} yapamıyorum",
            "Her şey {durum} geliyor",
            "İnsanlarla {iletisim} istemiyorum",
            "Gelecek hakkında {gelecek}",
            "Sanki içimde {ic_dunya}",
            "Günler {gunler}",
        ],
        'fillers': {
            'zaman': ['sabah', 'bütün gün', 'yine', 'gene', 'bu aralar'],
            'his': ['değersiz', 'boş', 'anlamsız', 'yorgun', 'bitkin', 'tükenmiş', 'çökmüş'],
            'eylem': ['zevk almıyorum', 'keyif almıyorum', 'mutlu olamıyorum', 'heyecanlanmıyorum'],
            'aktivite': ['sevdiğim şeyleri', 'hobilerimi', 'arkadaşlarımla görüşmeyi', 'dışarı çıkmayı'],
            'durum': ['anlamsız', 'boş', 'gereksiz', 'zor', 'ağır'],
            'iletisim': ['konuşmak', 'görüşmek', 'bir arada olmak', 'sohbet etmek'],
            'gelecek': ['umudum yok', 'hiçbir şey düşünemiyorum', 'karanlık görünüyor', 'endişeliyim'],
            'ic_dunya': ['bir boşluk var', 'karanlık var', 'ağırlık var', 'hiçlik var'],
            'gunler': ['birbirinin aynısı geçiyor', 'çok ağır geçiyor', 'anlamsız geçiyor'],
        }
    },
    'anksiyete': {
        'base_sentences': [
            "{olay} düşününce {belirti}",
            "Sürekli {endise} diye düşünüyorum",
            "{zaman} {fiziksel}",
            "Her an {korku} gibi hissediyorum",
            "{durum} bile beni {tepki}",
            "Kafam sürekli {kafa}",
            "Uyumadan önce {gece}",
            "{sosyal} çok zorlanıyorum",
            "Kontrol edemediğim {kontrol}",
            "{genel} hissediyorum kendimi",
        ],
        'fillers': {
            'olay': ['Yarınki toplantıyı', 'Sınavı', 'İş görüşmesini', 'Sunumu', 'O konuşmayı'],
            'belirti': ['kalbim çarpıyor', 'ellerim titriyor', 'nefesim daralıyor', 'midem bulanıyor'],
            'endise': ['ya kötü bir şey olursa', 'ya başaramazsam', 'ya yanlış yaparsam', 'ya beğenilmezsem'],
            'zaman': ['Bu aralar', 'Son günlerde', 'Sürekli', 'Her gün'],
            'fiziksel': ['çok gerginim', 'huzursuzum', 'rahat edemiyorum', 'yerinde duramıyorum'],
            'korku': ['kötü bir haber alacakmışım', 'bir şey olacakmış', 'felaket gelecekmiş'],
            'durum': ['Küçük bir sorun', 'Ufak bir aksilik', 'Basit bir karar', 'Belirsizlik'],
            'tepki': ['çok kaygılandırıyor', 'panik yapıyor', 'endişelendiriyor', 'tedirgin ediyor'],
            'kafa': ['senaryolar kuruyor', 'endişelerle dolu', 'durmuyor', 'kötü düşüncelerle dolu'],
            'gece': ['düşünceler dönüp duruyor', 'uyuyamıyorum', 'kafam susmuyuor', 'endişeleniyorum'],
            'sosyal': ['İnsanların arasında', 'Topluluk önünde', 'Yeni insanlarla tanışırken'],
            'kontrol': ['düşüncelerim var', 'korkularım var', 'endişelerim var'],
            'genel': ['Tedirgin', 'Huzursuz', 'Gergin', 'Kaygılı'],
        }
    },
    'stres': {
        'base_sentences': [
            "{durum} yüzünden {belirti}",
            "Yapılacak {isler} ve {sonuc}",
            "{zaman} kendimi {his} hissediyorum",
            "Her şey {tempo}",
            "{sorumluluk} altında eziliyorum",
            "Dinlenmeye {dinlenme}",
            "{bedensel} çok {siklik}",
            "İş/okul {is_okul}",
            "{zaman_baskisi} yetişmiyor",
            "Sürekli {surekli}",
        ],
        'fillers': {
            'durum': ['İş yoğunluğu', 'Sınav haftası', 'Teslim tarihleri', 'Proje baskısı', 'Sorumluluklar'],
            'belirti': ['çok gerildim', 'başım ağrıyor', 'uyuyamıyorum', 'çok yoruldum', 'bunaldım'],
            'isler': ['çok iş var', 'bir sürü şey birikti', 'yapılması gereken tonla şey var'],
            'sonuc': ['yetişemiyorum', 'bunalıyorum', 'altından kalkamıyorum', 'başım dönüyor'],
            'zaman': ['Son günlerde', 'Bu aralar', 'Bu hafta', 'Bugün'],
            'his': ['tükenmiş', 'bitkin', 'yorgun', 'baskı altında', 'bunalmış'],
            'tempo': ['çok hızlı gidiyor', 'kontrolden çıkıyor', 'üst üste geliyor', 'yoğun'],
            'sorumluluk': ['Beklentiler', 'İşler', 'Görevler', 'Talepler'],
            'dinlenme': ['vakit bulamıyorum', 'fırsat yok', 'zaman yok', 'imkan yok'],
            'bedensel': ['Başım', 'Omuzlarım', 'Sırtım', 'Kaslarım'],
            'siklik': ['ağrıyor', 'gergin', 'tutuk', 'kasılmış'],
            'is_okul': ['beni çok zorluyor', 'baskı yapıyor', 'bunaltıyor', 'yıpratıyor'],
            'zaman_baskisi': ['Hiçbir şeye', 'İşlere', 'Zamanım', 'Gün'],
            'surekli': ['koşturuyorum', 'bir şeyler yetiştirmeye çalışıyorum', 'acele ediyorum'],
        }
    },
    'bipolar': {
        'base_sentences': [
            "{zaman1} {yuksek}, {zaman2} {dusuk}",
            "Bir gün {enerji_yuksek}, ertesi gün {enerji_dusuk}",
            "Duygularım {duygu_degisim}",
            "Bazen kendimi {bazen_yuksek}, bazen {bazen_dusuk}",
            "{donem1} dönemlerim ve {donem2} dönemlerim oluyor",
            "Mod değişimlerim {mod}",
            "Aynı gün içinde {ayni_gun}",
            "Planlar yapıyorum {plan}, sonra {sonra}",
            "Enerjim {enerji}",
            "{genel}",
        ],
        'fillers': {
            'zaman1': ['Dün', 'Geçen hafta', 'Bazen', 'Bir gün'],
            'zaman2': ['bugün', 'şimdi', 'bazen', 'ertesi gün'],
            'yuksek': ['çok enerjiktim', 'harikydım', 'her şeyi yapabilirdim', 'uçuyordum'],
            'dusuk': ['hiç enerjim yok', 'çok kötüyüm', 'yataktan kalkamıyorum', 'çöküntüdeyim'],
            'enerji_yuksek': ['sabaha kadar uyumadan çalıştım', 'inanılmaz enerjiktim', 'dünyayı fethedebilirdim'],
            'enerji_dusuk': ['hiçbir şey yapamıyorum', 'yerinden kalkamıyorum', 'enerji sıfır'],
            'duygu_degisim': ['sürekli değişiyor', 'bir uçtan diğerine gidiyor', 'kontrol edemiyorum', 'inişli çıkışlı'],
            'bazen_yuksek': ['dünyanın en güçlü insanı gibi', 'çok mutlu', 'aşırı enerjik', 'her şeyi başarabilecekmişim gibi'],
            'bazen_dusuk': ['hiçbir şeye gücüm yok', 'çok kötü', 'tamamen çökmüş', 'hiçbir şey istemiyorum'],
            'donem1': ['Çok enerjik', 'Çok mutlu', 'Çok aktif', 'Coşkulu'],
            'donem2': ['çok düşük', 'çökkün', 'hiç enerjisiz', 'depresif'],
            'mod': ['çok ani', 'beklenmedik', 'kontrol dışı', 'açıklanamaz'],
            'ayni_gun': ['hem çok mutlu hem çok üzgün olabiliyorum', 'zıt duygular yaşıyorum', 'uçlarda geziyorum'],
            'plan': ['büyük hayallerle', 'heyecanla', 'inanılmaz motivasyonla'],
            'sonra': ['hiçbirini yapmak istemiyorum', 'hepsi anlamsız geliyor', 'enerjim kalmıyor'],
            'enerji': ['çok değişken', 'tahmin edilemez', 'bir gün yüksek bir gün sıfır'],
            'genel': ['Duygusal dalgalanmalarım çok yoğun', 'Mod değişimlerim aşırı', 'İnişlerim çıkışlarım çok sert'],
        }
    },
    'normal': {
        'base_sentences': [
            "Bugün {aktivite} ve kendimi {his} hissediyorum",
            "Günüm {gun} geçti",
            "{zaman} {yapilan} yaptım",
            "Genel olarak {genel}",
            "{sosyal} ve {sonuc}",
            "Normal bir gündü, {normal}",
            "Kendimi {denge} hissediyorum",
            "{olumlu} ve {devam}",
            "Bugün {bugün}",
            "{sıradan}",
        ],
        'fillers': {
            'aktivite': ['biraz çalıştım', 'yürüyüş yaptım', 'kitap okudum', 'dinlendim', 'arkadaşlarla görüştüm'],
            'his': ['iyi', 'normal', 'dengeli', 'sakin', 'rahat'],
            'gun': ['güzel', 'sakin', 'normal', 'olağan', 'standart'],
            'zaman': ['Sabah', 'Öğleden sonra', 'Bugün', 'Bu hafta'],
            'yapilan': ['işlerimi', 'derslerimi', 'ev işlerini', 'planladıklarımı'],
            'genel': ['iyiyim', 'bir sorun yok', 'her şey yolunda', 'dengeli hissediyorum'],
            'sosyal': ['Arkadaşlarla görüştüm', 'Ailemle konuştum', 'Sevdiklerimle zaman geçirdim'],
            'sonuc': ['moralim yerine geldi', 'iyi hissettim', 'keyifli oldu', 'güzeldi'],
            'normal': ['özel bir şey olmadı', 'her şey olması gerektiği gibiydi', 'standart tempoda geçti'],
            'denge': ['dengeli', 'sakin', 'huzurlu', 'kontrollü', 'stabil'],
            'olumlu': ['Güzel şeyler oldu', 'Verimli geçti', 'Keyifli bir gündü'],
            'devam': ['böyle devam ederse iyi', 'memnunum', 'şükrediyorum'],
            'bugün': ['her şey yolundaydı', 'güzel geçti', 'verimli geçti', 'sakin geçti'],
            'sıradan': ['Sıradan bir gündü ama iyi hissediyorum', 'Olağan akışında her şey', 'Rutin ama huzurluyum'],
        }
    }
}

def generate_sentence(mood_class: str) -> str:
    """Şablondan rastgele cümle üret."""
    template_data = TEMPLATES[mood_class]
    
    # Rastgele bir base sentence seç
    base = random.choice(template_data['base_sentences'])
    
    # Placeholder'ları doldur
    for key, values in template_data['fillers'].items():
        placeholder = '{' + key + '}'
        if placeholder in base:
            base = base.replace(placeholder, random.choice(values), 1)
    
    return base

def generate_dataset(samples_per_class: int = 200) -> pd.DataFrame:
    """Her sınıf için sentetik veri üret."""
    data = []
    
    for mood_class in TEMPLATES.keys():
        for _ in range(samples_per_class):
            text = generate_sentence(mood_class)
            data.append({
                'text': text,
                'label_5class': mood_class,
                'source': 'synthetic_template'
            })
    
    return pd.DataFrame(data)

if __name__ == "__main__":
    print("="*60)
    print("SENTETİK VERİ ÜRETİMİ")
    print("="*60)
    
    # Her sınıf için 200 örnek üret
    df = generate_dataset(samples_per_class=200)
    
    print(f"\n📊 Üretilen veri:")
    print(df['label_5class'].value_counts())
    
    print("\n📝 Örnek cümleler:")
    for mood in TEMPLATES.keys():
        print(f"\n🏷️ {mood.upper()}:")
        samples = df[df['label_5class'] == mood].sample(3)['text'].tolist()
        for s in samples:
            print(f"   - {s}")
    
    # Kaydet
    output_path = Path("data/synthetic_mood_dataset.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\n✅ Veri kaydedildi: {output_path}")
    print(f"   Toplam: {len(df)} örnek")
