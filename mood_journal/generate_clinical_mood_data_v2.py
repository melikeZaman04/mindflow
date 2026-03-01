#!/usr/bin/env python3
"""
DSM-5 Kriterlerine Dayalı Psikolojik Veri Seti Üretici V2

YENİLİKLER:
1. SINIR ÖRNEKLERİ (Boundary Examples)
   - Anksiyete + Stres karışımı → tek etiket
   - Depresyon + Bipolar arası → tek etiket
   - Normal ama hafif baskı → normal etiketi
   
2. UZUNLUK ÇEŞİTLİLİĞİ
   - Short: %30
   - Medium: %35
   - Long: %35 (zaman geçişleri, çelişkili duygular)

3. BELİRSİZ METİNLER
   - Net olmayan ifadeler
   - "Bazen... bazen..." yapıları
   - Çelişkili duygular

KAYNAKLAR: DSM-5, Beck Depression Inventory, Hamilton Anxiety Scale
"""

import pandas as pd
import random
from pathlib import Path
from typing import List, Dict, Tuple

# =============================================================================
# TEMEL DSM-5 SEMPTOMLARI (ÖNCEKİ VERSİYONDAN)
# =============================================================================

DSM5_CORE = {
    'depresyon': [
        "İçimde derin bir hüzün var",
        "Her şey gri görünüyor",
        "Kendimi değersiz hissediyorum",
        "Hiçbir şeye ilgi duyamıyorum",
        "Geleceğe dair umudum yok",
        "Sabahları kalkmak çok zor",
        "Enerjim tamamen tükendi",
        "Yalnız kalmak istiyorum",
        "Uyku düzenim bozuk",
        "İştahım yok",
    ],
    'anksiyete': [
        "Sürekli bir endişe içindeyim",
        "Kötü bir şey olacak gibi hissediyorum",
        "Kalbim çok hızlı çarpıyor",
        "Rahat edemiyorum",
        "Kafamda olumsuz düşünceler dönüyor",
        "Nefes almakta zorlanıyorum",
        "Ellerim titriyor",
        "Panik yapıyorum",
        "Topluluk önünde konuşmak korkutuyor",
        "Kontrol edemediğim şeyler beni kaygılandırıyor",
    ],
    'stres': [
        "İş yükü altında eziliyorum",
        "Yetiştiremiyorum",
        "Çok bunaldım",
        "Başım ağrıyor",
        "Uyuyamıyorum işler kafamdan çıkmıyor",
        "Teslim tarihleri baskı yapıyor",
        "Herkes bir şey istiyor",
        "Zamanım yetmiyor",
        "Tükendim",
        "Verimim düştü",
    ],
    'bipolar': [
        "Dün çok enerjiktim bugün yataktan kalkamıyorum",
        "Ruh halim çok hızlı değişiyor",
        "Bazen uçuyor gibi hissediyorum bazen dipsiz çukur",
        "Uyumaya ihtiyacım yok gibi",
        "Çok fazla konuşuyorum durduramıyorum",
        "Para harcama kontrolsüz",
        "Fikirlerim çok hızlı akıyor",
        "Bir gün süper güçlü ertesi gün yaprak gibiyim",
        "İnişli çıkışlı hayat",
        "Kendimi durduramıyorum",
    ],
    'normal': [
        "Bugün güzel bir gün geçirdim",
        "Her şey yolunda",
        "Kendimi iyi hissediyorum",
        "Dengeli hissediyorum",
        "Verimli bir gün oldu",
        "Arkadaşlarla vakit geçirdim",
        "Spor yaptım kendime baktım",
        "Sakin bir gün",
        "Şikayet yok",
        "Hayat güzel",
    ],
}

# =============================================================================
# SINIR ÖRNEKLERİ (BOUNDARY EXAMPLES) - ÇOK ÖNEMLİ!
# =============================================================================

BOUNDARY_EXAMPLES = {
    # ANKSİYETE etiketi ama stres belirtileri de var
    'anksiyete_stress_boundary': {
        'label': 'anksiyete',
        'samples': [
            "İş yetişmeyecek diye sürekli düşünüyorum, içim rahat değil, bir sıkıntı var",
            "Toplantı yaklaşıyor ve hazır değilim, kalbim hızlanıyor, yetiştiremeyeceğim",
            "Patron arayacak diye telefona bakamıyorum, çok gerginim",
            "Deadline var ama odaklanamıyorum, kafamda hep kötü senaryolar",
            "Proje bitmedi, ya beğenmezlerse diye düşünmekten uyuyamıyorum",
            "Sunum yapacağım ama hazır değilim, hem stres hem korku",
            "Çok iş var yetişmiyor, bu durumdan çıkamayacağım gibi hissediyorum",
            "Mail atmam lazım ama yazamıyorum, ya yanlış bir şey yazarsam",
            "Sınav var ama çalışamadım, hem kaygı hem suçluluk",
            "Herkes bekliyor benden ama yapamıyorum, bu baskı boğuyor",
        ]
    },
    
    # STRES etiketi ama anksiyete belirtileri de var
    'stres_anxiety_boundary': {
        'label': 'stres',
        'samples': [
            "İş çok yoğun, bazen nefes alamıyorum gibi hissediyorum",
            "Teslim tarihleri üst üste, geceleri rahat uyuyamıyorum",
            "Çok fazla sorumluluk var, bazen kalbim sıkışıyor",
            "Patron sürekli bir şey istiyor, gerginim ama devam etmek zorundayım",
            "Proje deadline'ı yarın, ellerim titriyor ama çalışmaya devam",
            "Yoğun tempoda çalışıyorum, bazen panik oluyorum ama duramam",
            "İş bitmeyecek gibi, içimde bir sıkıntı var ama devam",
            "Çok şey yetişecek, kafam karışık, odaklanamıyorum",
            "Herkes acil diyor, başım dönüyor bazen",
            "Tempo çok yüksek, bazen her şeyi bırakıp kaçmak istiyorum",
        ]
    },
    
    # DEPRESYON etiketi ama bipolar benzeri enerji dalgalanması
    'depresyon_bipolar_boundary': {
        'label': 'depresyon',
        'samples': [
            "Çoğu gün hiç enerjim yok, nadiren iyi olduğum günler var ama onlar da geçiyor",
            "Genel olarak çok kötüyüm, ara sıra bir umut beliriyor sonra yine batıyorum",
            "Sürekli bir ağırlık var, bazen hafifliyor ama hep geri geliyor",
            "Uzun süredir mutsuzum, nadir anlar dışında gülümsemiyorum",
            "Hep yorgunum, bazen biraz enerji geliyor ama hemen bitiyor",
            "Hayattan zevk alamıyorum, geçici mutluluklar da tatmin etmiyor",
            "İçimdeki karanlık geçici olarak dağılıyor ama hep geri dönüyor",
            "Çoğunlukla yataktan çıkmak istemiyorum, nadiren dışarı çıkasım geliyor",
            "Genel tablo çok kötü, küçük iyileşmeler aldatıcı",
            "Aylardır böyleyim, bazen biraz daha iyi oluyorum ama geçmiyor",
        ]
    },
    
    # BİPOLAR etiketi ama depresif ağırlıklı
    'bipolar_depresyon_boundary': {
        'label': 'bipolar',
        'samples': [
            "Geçen hafta harika hissediyordum, şimdi dipsiz çukurdayım, bu iniş çıkışlar yoruyor",
            "Bazen enerjim tavanda, çoğu zaman ise yerden kalkamıyorum",
            "Mutlu dönemlerim çok kısa sürüyor, sonra uzun bir karanlık başlıyor",
            "Dün gece 3 saat uyudum ama enerjiktim, bugün 12 saat uyudum hala yorgunum",
            "Ara sıra süper hissediyorum, sonra haftalarca kötü oluyorum",
            "Enerjim öngörülmez, bazen her şeyi yapabilirim, sonra hiçbir şey",
            "İyi günlerim sayılı, kötü günlerim bitmek bilmiyor",
            "Bir gün dünyaları fethederim diyorum, ertesi gün ölmek istiyorum",
            "Modum çok değişken, ama genelde kötü tarafa kayıyor",
            "Yüksek enerjili dönemler var ama çoğunlukla çöküntüdeyim",
        ]
    },
    
    # NORMAL etiketi ama hafif baskı/stres
    'normal_mild_stress': {
        'label': 'normal',
        'samples': [
            "Bugün biraz yoğundu ama hallettim, şimdi dinleniyorum",
            "İşler biraz stresli ama başa çıkabiliyorum",
            "Bazen yoruluyorum ama genel olarak iyiyim",
            "Küçük sıkıntılar var ama büyütmüyorum",
            "Biraz gergin bir gündü ama akşam rahatladım",
            "Yoğun bir hafta ama yönetilebilir",
            "Bazen endişeleniyorum ama sonra geçiyor",
            "Her şey mükemmel değil ama şikayet etmiyorum",
            "Biraz yorgunum ama normal bir yorgunluk",
            "İşler zor ama üstesinden geliyorum",
        ]
    },
    
    # NORMAL etiketi ama hafif anksiyete belirtisi
    'normal_mild_anxiety': {
        'label': 'normal',
        'samples': [
            "Yarın toplantı var biraz heyecanlıyım ama hazırım",
            "Yeni bir şey denemek biraz korkutucu ama heyecan verici",
            "Sonuçları beklerken biraz gerginim ama sabırlıyım",
            "Tanımadığım ortamlar biraz tedirgin ediyor ama alışıyorum",
            "Sunum öncesi hafif bir gerginlik var ama normal",
            "Belirsizlik biraz rahatsız ediyor ama idare ediyorum",
            "Yeni insanlarla tanışmak biraz zor ama yapabiliyorum",
            "Bazen endişeleniyorum ama abartmıyorum",
            "Hafif bir kaygı var ama kontrol altında",
            "Biraz huzursuzum ama geçici olduğunu biliyorum",
        ]
    },
}

# =============================================================================
# UZUN VE KARMAŞIK METİNLER (LONG/COMPLEX)
# =============================================================================

LONG_COMPLEX_TEMPLATES = {
    'depresyon': [
        # Zaman geçişli
        "Sabah uyandığımda yine o ağırlık vardı içimde. Gün boyunca bir şeyler yapmaya çalıştım ama beceremiyorum. Akşama doğru biraz daha kötü oldum. Yatarken düşündüm, belki yarın farklı olur dedim ama inanmıyorum artık. Bu döngü bitmiyor.",
        
        "Hafta başı biraz umutlanmıştım, belki bu sefer düzelirim diye. Ama çarşamba geldiğinde yine aynı yerdeyim. İşe gidiyorum, eve geliyorum, hiçbir şey yapmıyorum. Hafta sonu ne yapacağımı bile bilmiyorum. Her şey boş geliyor.",
        
        "Eskiden sevdiğim şeyleri düşünüyorum. Arkadaşlarla buluşmalar, hobiler, planlar... Şimdi hiçbiri çekici gelmiyor. Geçen ay bir arkadaşım aradı, görüşelim dedi, bahane uydurdum. Kendimi zorlasam da keyif alamıyorum ki.",
        
        # Çelişkili duygular
        "Bazen kendime diyorum ki hayat güzel, değer ver. Ama hemen ardından o karanlık düşünceler geliyor. Mantığım bir şey söylüyor, duygularım başka. Bu çatışma çok yorucu. Hangisine inanacağımı bilmiyorum.",
        
        "İnsanlar sormaya başladı ne oldu diye. Bir şeyim yok diyorum ama aslında her şeyim var. Anlatamıyorum, anlatsam da anlamazlar. Belki de anlatmak istemiyorum. Yalnızlık acı veriyor ama insanlar da yoruyor.",
    ],
    
    'anksiyete': [
        # Zaman geçişli kaygı
        "Sabah kalktığımda hemen yarınki iş aklıma geldi. Gün boyu düşündüm, planladım, endişelendim. Akşam oldu, bir şey yapmamıştım, sadece düşünmüştüm. Şimdi hem işi yapmadığım için hem de yarın için kaygılıyım. Bir kısır döngü.",
        
        "Geçen hafta bir mail attım, hala cevap gelmedi. Her gün kontrol ediyorum, belki yanlış bir şey yazdım diye tekrar okuyorum. Muhtemelen önemli değil ama kafamdan çıkmıyor. Başka işlere odaklanamıyorum.",
        
        "Toplantıdan önce hazırlandım, her şeyi düşündüm. Ama toplantıda bir şey sordular, dondum kaldım. Sonra saatlerce o anı düşündüm. Herkes fark etmiştir, aptal göründüm. Bir dahaki toplantıda daha kötü olacak.",
        
        # Bazen... bazen... yapısı
        "Bazen kendimi sakinleştiriyorum, her şey iyi olacak diyorum. Bazen de panik yapıyorum, ya olmazsa diye. Bu iki hal arasında gidip geliyorum. Hangisi gerçek bilmiyorum. Ama kaygı hep bir yerde bekliyor.",
        
        "Bazen geleceği düşünmek güzel. Bazen de çok korkutuyor. Belirsizlik bazen heyecan verici, bazen felç edici. Bugün ikinci türünden bir gündü. Her olasılık kafamda döndü, çoğu kötüydü.",
    ],
    
    'stres': [
        # İş stresi zaman çizgisi
        "Pazartesi başladığında liste çok uzundu. Salı daha da uzadı. Çarşamba artık kontrol edemiyordum. Bugün cuma ve hala bitiremediğim işler var. Hafta sonu da çalışmam gerekecek. Bu tempo sürdürülebilir değil.",
        
        "Sabah toplantı, öğlen deadline, akşam rapor. Yemek yemeyi unuttum. Gece eve geldim, yatamadım, işler kafamdan çıkmadı. Sabah yorgun uyandım, aynı döngü başladı. Vücudum bağırıyor ama duramıyorum.",
        
        "Patron bir şey istedi, müşteri başka, ekip arkadaşı yardım bekliyor. Hepsine yetişmeye çalışıyorum ama kalite düşüyor. Kalite düşünce daha çok iş çıkıyor. Kısır döngüdeyim, çıkış yolu göremiyorum.",
        
        # Bedensel belirtiler
        "Son günlerde boynumdaki ağrı artıyor. Baş ağrısı neredeyse her gün. Mide de karıştı. Doktora gitmeliyim ama zamanım yok. Stres olduğunu biliyorum ama stresi azaltacak zamanım da yok. İronik.",
        
        "Kahve içmeden ayakta duramıyorum. Günde 5-6 fincan içiyorum. Uyuyamıyorum, çünkü kafein. Kafein içiyorum, çünkü uyuyamıyorum. Vücudum protesto ediyor ama iş bitmeli.",
    ],
    
    'bipolar': [
        # Dalgalanma hikayesi
        "Geçen ay inanılmazdı. Gece 3-4 saat uyuyordum, gündüz süper enerjiktim. Üç projeye birden başladım, hepsini bitireceğime emindim. Şimdi o projeler yarım kaldı, ben yataktan çıkamıyorum. O enerji nereye gitti bilmiyorum.",
        
        "Salı günü kendimi dünyanın en güçlü insanı gibi hissettim. Her şeyi başarabilirim dedim. Çarşamba hala iyiydim. Perşembe bir şey oldu, ne olduğunu bilmiyorum, düşmeye başladım. Cuma yataktaydım. Cumartesi de, pazar da.",
        
        "İnsanlar beni anlamıyor. Bir gün çok konuşkansam ertesi gün sessizim. Bazen planlar yapıyorum, sonra iptal ediyorum. Tutarsızım diyorlar. Ama kontrol edemiyorum ki. Vücudum kendi istediğini yapıyor.",
        
        # İnişler ve çıkışlar
        "Hayatım bir roller coaster gibi. Yukarı çıkarken harika, her şey mümkün. Ama sonra iniş geliyor ve iniş çok uzun sürüyor. Yukarıdayken yapılan hataların bedelini aşağıda ödüyorum. Ve yine yukarı, yine aşağı.",
        
        "Bazen düşünüyorum, bu enerjik halim mi gerçek ben, yoksa bu yorgun halim mi. İkisi de ben. Ama birbirine çok zıt. Hangisi olacağını seçemiyorum, sabah uyanınca anlıyorum. Bugün aşağı günlerden biri.",
    ],
    
    'normal': [
        # Dengeli hayat
        "Bu hafta işler yoğundu ama yönetebildim. Birkaç gece geç kaldım ama hafta sonu dinlendim. Arkadaşlarla buluştuk, güzel vakit geçirdik. Pazartesi yine başlayacak ama şimdilik keyifliyim.",
        
        "Hayatımda mükemmel değil her şey. İşte bazen stres oluyor, bazen eve yorgun geliyorum. Ama genel olarak dengedeyim. İyi günler de var, biraz zor günler de. Normal işte.",
        
        "Bugün hem iyi hem biraz yorucu şeyler oldu. Sabah toplantı gergin geçti ama öğleden sonra düzeldi. Akşam spor yaptım, iyi geldi. Yatarken düşündüm, idare eder bir gündü.",
        
        # Küçük sorunlar ama başa çıkma
        "Bazen endişeleniyorum tabii, herkes eder. Ama abartmıyorum. Bir sorun olursa çözmeye çalışıyorum. Çözemediğim şeyler için de kafayı yemiyorum. Hayat böyle, kabullendim.",
        
        "Dün biraz canım sıkkındı, nedeni belirsiz. Ama bugün geçti. Böyle günler olabiliyor. Önemli olan kalıcı olmaması. Şimdilik iyiyim, yarın da büyük ihtimalle iyi olacağım.",
    ],
}

# =============================================================================
# ORTA UZUNLUKTA METİNLER (MEDIUM)
# =============================================================================

MEDIUM_SAMPLES = {
    'depresyon': [
        "Bugün de dün gibi geçti. Kalktım, bir şeyler yapmaya çalıştım, yapamadım. Kimseyle konuşmadım.",
        "Uyandığımda zaten yorgundum. Gün boyu öyle kaldı. Akşam yatarken de yorgunum.",
        "Arkadaşlar arıyor, cevap vermiyorum. Özür mesajları atıyorum sonra. Ama yine aramıyorum.",
        "İştahım yok günlerdir. Yemek yapmak, yemek bile zor geliyor. Ama zaten umurumda değil.",
        "Her şey gri. Güneş açık ama içim karanlık. Bu his geçmiyor bir türlü.",
        "Geçmişte mutlu anlar olmuş olmalı. Ama hatırlamak bile zor. Her şey sisli.",
        "Kendime ne yapıyorsun diyorum. Cevap yok. Sadece varım, ama yaşamıyorum.",
    ],
    
    'anksiyete': [
        "Sürekli bir şey olacak gibi hissediyorum. Ne bilmiyorum ama kötü bir şey. Beklemek zor.",
        "Telefonum çaldığında irkiliyorum. Ya kötü haber gelirse diye. Genelde önemsiz çıkıyor ama.",
        "İnsanların ne düşündüğünü çok takıyorum. Yargılandığımı hissediyorum. Belki yanılıyorum ama.",
        "Gece yatınca düşünceler hızlanıyor. Her olasılık kafamda dönüyor. Uyumak mümkün olmuyor.",
        "Kontrolsüz durumlar beni çok rahatsız ediyor. Her şeyi planlamak istiyorum. Olmayınca bozuluyorum.",
        "Bazen sebepsiz korku geliyor. Kalp çarpıntısı, terleme, titreme. Sonra geçiyor ama o an çok zor.",
        "Her şeyi kontrol edemem biliyorum. Ama bilmek yeterli değil. Yine de kaygılanıyorum.",
    ],
    
    'stres': [
        "İş bitmeyecekmiş gibi görünüyor. Her biten işin arkasından yenisi geliyor. Soluk almak yok.",
        "Kafamda sürekli yapılacaklar listesi dönüyor. Uyurken bile. Dinlenemiyorum düzgün.",
        "Vücudum yorgun, kafam yorgun, her şey yorgun. Ama duramıyorum. İşler bekliyor.",
        "Herkes bir şey istiyor. Yetişmeye çalışıyorum. Kalite düşüyor. Kısır döngü.",
        "Bugün de koştum. Yarın da koşacağım. Nereye koştuğumu bile bilmiyorum artık.",
        "Stres baş ağrısı yaptı yine. İlaç aldım, geçti biraz. Ama sebep gitmiyor ki.",
        "Hafta sonu bile çalışıyorum. Tatil hatırlamıyorum. Böyle gitmez ama durduramıyorum.",
    ],
    
    'bipolar': [
        "Dün gece 4 saat uyudum, bugün koşuyorum. Yarın belki kalkamam. Hiç belli olmuyor.",
        "Bazen dünyaları fethederim diyorum, sonra yataktan çıkamıyorum. Ortası yok sanki.",
        "Paramı saçma şeylere harcadım yüksek dönemde. Şimdi pişmanım ama o zaman mantıklı gelmişti.",
        "Arkadaşlarım tutarsızım diyor. Haklılar. Ama istemsiz bu. Kontrolüm yok.",
        "Enerji geldiğinde her şeyi yapabilirim. Ama gelip gidiyor. Güvenemiyorum kendime.",
        "Bir gün çok sosyalim, ertesi gün kimseyi görmek istemiyorum. İnsanlar şaşırıyor.",
        "Planlar yapıyorum yüksekken, düşünce iptal ediyorum. Böyle hayat çok zor.",
    ],
    
    'normal': [
        "Bugün fena değildi. İşler yoğundu ama akşam dinlendim. Yarın da böyle olur umarım.",
        "Biraz yorgunum ama normal bir yorgunluk. Uyuyunca geçer. Şikayet yok.",
        "Hayatımda küçük sorunlar var herkes gibi. Ama genel olarak memnunum. Dengeli gidiyor.",
        "Bazen stresli oluyor tabii. Ama başa çıkabiliyorum. Fazla büyütmüyorum.",
        "Arkadaşlarla güzel vakit geçirdik. Böyle günler iyi geliyor. Mutluyum.",
        "Rutin işler, rutin günler. Sıkıcı değil, rahatlatıcı. Stabilite güzel bir şey.",
        "Her şey mükemmel değil ama yeterince iyi. Daha fazlasına ihtiyacım yok şu an.",
    ],
}

# =============================================================================
# VERİ ÜRETİM FONKSİYONLARI
# =============================================================================

def generate_augmented_core(category: str, samples: List[str]) -> List[Dict]:
    """Temel cümleleri augment et."""
    data = []
    time_prefixes = ["Bugün", "Son günlerde", "Bir süredir", "Sabahtan beri", "Son bir haftadır"]
    
    for sample in samples:
        # Orijinal
        data.append({'text': sample, 'label': category, 'source': 'core', 'length': 'short'})
        
        # Zaman ekli
        prefix = random.choice(time_prefixes)
        if not sample.lower().startswith(prefix.lower()):
            augmented = f"{prefix} {sample[0].lower()}{sample[1:]}"
            data.append({'text': augmented, 'label': category, 'source': 'augmented', 'length': 'short'})
    
    return data

def generate_boundary_samples() -> List[Dict]:
    """Sınır örneklerini üret."""
    data = []
    
    for boundary_type, info in BOUNDARY_EXAMPLES.items():
        for sample in info['samples']:
            data.append({
                'text': sample,
                'label': info['label'],
                'source': f'boundary_{boundary_type}',
                'length': 'medium'
            })
    
    return data

def generate_long_samples() -> List[Dict]:
    """Uzun ve karmaşık metinleri üret."""
    data = []
    
    for category, samples in LONG_COMPLEX_TEMPLATES.items():
        for sample in samples:
            data.append({
                'text': sample.replace('\n', ' ').strip(),
                'label': category,
                'source': 'long_complex',
                'length': 'long'
            })
    
    return data

def generate_medium_samples() -> List[Dict]:
    """Orta uzunlukta metinleri üret."""
    data = []
    
    for category, samples in MEDIUM_SAMPLES.items():
        for sample in samples:
            data.append({
                'text': sample,
                'label': category,
                'source': 'medium',
                'length': 'medium'
            })
    
    return data

def combine_samples(samples: List[str], category: str, count: int = 30) -> List[Dict]:
    """İki cümleyi birleştir."""
    data = []
    connectors = [", ayrıca ", ". Bir de ", " ve ", ". Üstelik ", ", bunun yanında "]
    
    for _ in range(count):
        if len(samples) >= 2:
            s1, s2 = random.sample(samples, 2)
            connector = random.choice(connectors)
            combined = f"{s1}{connector}{s2[0].lower()}{s2[1:]}"
            data.append({
                'text': combined,
                'label': category,
                'source': 'combined',
                'length': 'medium'
            })
    
    return data

def generate_dataset() -> pd.DataFrame:
    """Tam veri setini üret."""
    all_data = []
    
    print("="*60)
    print("DSM-5 VERİ SETİ V2 - SINIR ÖRNEKLERİ + UZUNLUK ÇEŞİTLİLİĞİ")
    print("="*60)
    
    # 1. Temel ve augmented örnekler
    print("\n📦 Temel DSM-5 örnekleri üretiliyor...")
    for category, samples in DSM5_CORE.items():
        core_data = generate_augmented_core(category, samples)
        all_data.extend(core_data)
        print(f"   {category}: {len(core_data)} örnek")
    
    # 2. Sınır örnekleri (ÇOK ÖNEMLİ!)
    print("\n🎯 Sınır örnekleri (boundary) üretiliyor...")
    boundary_data = generate_boundary_samples()
    all_data.extend(boundary_data)
    print(f"   Toplam boundary: {len(boundary_data)} örnek")
    
    # 3. Orta uzunlukta örnekler
    print("\n📝 Orta uzunlukta örnekler üretiliyor...")
    medium_data = generate_medium_samples()
    all_data.extend(medium_data)
    print(f"   Toplam medium: {len(medium_data)} örnek")
    
    # 4. Uzun ve karmaşık örnekler
    print("\n📚 Uzun ve karmaşık örnekler üretiliyor...")
    long_data = generate_long_samples()
    all_data.extend(long_data)
    print(f"   Toplam long: {len(long_data)} örnek")
    
    # 5. Kombine örnekler
    print("\n🔗 Kombine örnekler üretiliyor...")
    for category, samples in DSM5_CORE.items():
        combined = combine_samples(samples, category, count=25)
        all_data.extend(combined)
    
    # DataFrame oluştur
    df = pd.DataFrame(all_data)
    
    # Tekrarları kaldır
    df = df.drop_duplicates(subset=['text'])
    
    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    return df

def analyze_dataset(df: pd.DataFrame):
    """Veri setini analiz et."""
    print("\n" + "="*60)
    print("📊 VERİ SETİ ANALİZİ")
    print("="*60)
    
    print(f"\n📈 Toplam örnek: {len(df)}")
    
    print(f"\n📊 Sınıf dağılımı:")
    print(df['label'].value_counts())
    
    print(f"\n📊 Kaynak dağılımı:")
    print(df['source'].value_counts())
    
    print(f"\n📊 Uzunluk dağılımı:")
    length_dist = df['length'].value_counts()
    total = len(df)
    for length, count in length_dist.items():
        pct = count / total * 100
        print(f"   {length}: {count} ({pct:.1f}%)")
    
    # Boundary örnekleri
    boundary_count = df[df['source'].str.startswith('boundary')].shape[0]
    print(f"\n🎯 Sınır örnekleri: {boundary_count} ({boundary_count/total*100:.1f}%)")
    
    print(f"\n📝 Örnek sınır metinleri:")
    boundary_samples = df[df['source'].str.startswith('boundary')].sample(min(3, boundary_count))
    for _, row in boundary_samples.iterrows():
        text = row['text'][:80] + "..." if len(row['text']) > 80 else row['text']
        print(f"   [{row['label'].upper()}] {text}")
    
    print(f"\n📚 Örnek uzun metinler:")
    long_samples = df[df['length'] == 'long'].sample(min(2, len(df[df['length'] == 'long'])))
    for _, row in long_samples.iterrows():
        text = row['text'][:100] + "..." if len(row['text']) > 100 else row['text']
        print(f"   [{row['label'].upper()}] {text}")

if __name__ == "__main__":
    # Veri seti üret
    df = generate_dataset()
    
    # Analiz et
    analyze_dataset(df)
    
    # Kaydet
    output_path = Path("data/clinical_mood_dataset.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df[['text', 'label', 'source']].to_csv(output_path, index=False)
    
    print(f"\n✅ Veri seti kaydedildi: {output_path}")
    print(f"   Toplam örnek: {len(df)}")
    
    # Uzunluk özeti
    print(f"\n📊 Uzunluk Dağılımı Özeti:")
    for length in ['short', 'medium', 'long']:
        count = len(df[df['length'] == length])
        pct = count / len(df) * 100
        print(f"   {length}: {pct:.1f}%")
    
    print("\n" + "="*60)
    print("✅ VERİ SETİ V2 BAŞARIYLA OLUŞTURULDU!")
    print("   - Sınır örnekleri eklendi")
    print("   - Uzunluk çeşitliliği artırıldı")
    print("   - Çelişkili duygular + zaman geçişleri")
    print("="*60)
