#!/usr/bin/env python3
"""
DSM-5 Birleşik Veri Seti Üretici V3

V1 (1384 örnek) + V2 Boundary Examples = Zengin Veri Seti

Özellikler:
1. V1'den tüm temel DSM-5 verileri
2. V2'den sınır örnekleri (boundary examples)
3. Artırılmış uzun metinler
4. Çelişkili duygular ve zaman geçişleri
"""

import pandas as pd
import random
from pathlib import Path

# =============================================================================
# SINIR ÖRNEKLERİ (V2'den)
# =============================================================================

BOUNDARY_EXAMPLES = {
    # ANKSİYETE etiketi ama stres belirtileri de var
    'anksiyete_stress': {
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
            "İşler yoğun ve ben yetemiyorum, bu düşünce kafamdan çıkmıyor",
            "Her şeyi zamanında yapmam lazım ama yapamam diye korkuyorum",
            "Sorumluluklar artıyor, başaramazsam ne olacak diye düşünüyorum",
            "Beklentiler çok yüksek, karşılayamazsam diye endişeleniyorum",
            "Yoğun iş temposu var, bazen nefes alamıyorum, sıkışıyorum",
        ]
    },
    
    # STRES etiketi ama anksiyete belirtileri de var
    'stres_anxiety': {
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
            "Yoğunluk had safhada, gerginlik boyun ağrısı yapıyor",
            "İşler bitiyor bitecek derken yenisi geliyor, yoruldum",
            "Zaman baskısı çok fazla, geceleri uyuyamıyorum düşünmekten",
            "Yetişmeyecek diye koşturuyorum ama koşmak da yoruyor",
            "Baskı altında çalışıyorum, bazen kontrolü kaybedeceğim gibi oluyor",
        ]
    },
    
    # DEPRESYON etiketi ama bipolar benzeri enerji dalgalanması
    'depresyon_bipolar': {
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
            "Karanlık günler çok, aydınlık günler sayılı, ama aydınlıklar da soluk",
            "Çukurdan çıkıyorum sandığımda geri düşüyorum, umudum tükeniyor",
            "Bazen eski halimi hatırlıyorum, o bile umutsuzluk veriyor",
            "Nadiren kendimi biraz daha iyi hissediyorum, ama bu geçici oluyor hep",
            "Enerji dalgalanmaları var ama genelde dipte oluyorum",
        ]
    },
    
    # BİPOLAR etiketi ama depresif ağırlıklı
    'bipolar_depresyon': {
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
            "Ruh halim sinüs eğrisi gibi, tepe noktaları kısa, dipler uzun",
            "Bazen her şeyi yapmak istiyorum, çoğu zaman hiçbir şey",
            "Zirvedeyken durdurulamıyorum, ama zirve kısa sürüyor",
            "İniş çıkışlı bir hayat yaşıyorum, inişler daha uzun",
            "Bazen süper güçlerim var gibi, sonra her şey beni yeniyor",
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
            "Biraz stres var ama hayatın parçası bu",
            "Zor günler oluyor ama atlatıyorum",
            "Her şeyi yapamıyorum ama olsun, önceliklendiriyorum",
            "Yoruldum bugün ama uyuyunca geçer",
            "Biraz bunaldım ama geçici, biliyorum",
        ]
    },
    
    # NORMAL etiketi ama hafif anksiyete belirtisi
    'normal_mild_anxiety': {
        'label': 'normal',
        'samples': [
            "Yarın toplantı var biraz heyecanlıyım ama hazırım",
            "Yeni bir şey denemek biraz korkutuyor ama heyecan verici",
            "Sonuçları beklerken biraz gerginim ama sabırlıyım",
            "Tanımadığım ortamlar biraz tedirgin ediyor ama alışıyorum",
            "Sunum öncesi hafif bir gerginlik var ama normal",
            "Belirsizlik biraz rahatsız ediyor ama idare ediyorum",
            "Yeni insanlarla tanışmak biraz zor ama yapabiliyorum",
            "Bazen endişeleniyorum ama abartmıyorum",
            "Hafif bir kaygı var ama kontrol altında",
            "Biraz huzursuzum ama geçici olduğunu biliyorum",
            "Yeni iş heyecanı var, biraz da korku ama güzel bir his",
            "Değişiklikler tedirgin ediyor biraz ama adapte olacağım",
            "Bazen gelecek endişesi oluyor ama planlarım var",
            "Bilinmeyen biraz ürkütücü ama merak da var",
            "Hafif gerginlik hissediyorum ama normalin içinde",
        ]
    },
}

# =============================================================================
# UZUN KARMAŞIK METİNLER
# =============================================================================

LONG_COMPLEX = {
    'depresyon': [
        "Sabah uyandığımda yine o ağırlık vardı içimde. Gün boyunca bir şeyler yapmaya çalıştım ama beceremiyorum. Akşama doğru biraz daha kötü oldum. Yatarken düşündüm, belki yarın farklı olur dedim ama inanmıyorum artık. Bu döngü bitmiyor.",
        "Hafta başı biraz umutlanmıştım, belki bu sefer düzelirim diye. Ama çarşamba geldiğinde yine aynı yerdeyim. İşe gidiyorum, eve geliyorum, hiçbir şey yapmıyorum. Hafta sonu ne yapacağımı bile bilmiyorum. Her şey boş geliyor.",
        "Eskiden sevdiğim şeyleri düşünüyorum. Arkadaşlarla buluşmalar, hobiler, planlar... Şimdi hiçbiri çekici gelmiyor. Geçen ay bir arkadaşım aradı, görüşelim dedi, bahane uydurdum. Kendimi zorlasam da keyif alamıyorum ki.",
        "Bazen kendime diyorum ki hayat güzel, değer ver. Ama hemen ardından o karanlık düşünceler geliyor. Mantığım bir şey söylüyor, duygularım başka. Bu çatışma çok yorucu. Hangisine inanacağımı bilmiyorum.",
        "İnsanlar sormaya başladı ne oldu diye. Bir şeyim yok diyorum ama aslında her şeyim var. Anlatamıyorum, anlatsam da anlamazlar. Belki de anlatmak istemiyorum. Yalnızlık acı veriyor ama insanlar da yoruyor.",
        "Haftalardır aynı rutinde devam ediyorum. Sabah kalk, bir şekilde gün geç, gece uyu. Uyumak bile zor bazen. Hayatın bir amacı var mıydı eskiden? Vardı sanırım ama hatırlamak zor. Her şey silik, gri, anlamsız.",
        "Ailem arıyor bazen. İyiyim diyorum. Aslında değilim. Onları üzmek istemiyorum. Ama bu yalan söylemek yoruyor. Gerçeği söylesem de bir şey değişmeyecek. Kimse bu karanlığı anlayamaz.",
    ],
    
    'anksiyete': [
        "Sabah kalktığımda hemen yarınki iş aklıma geldi. Gün boyu düşündüm, planladım, endişelendim. Akşam oldu, bir şey yapmamıştım, sadece düşünmüştüm. Şimdi hem işi yapmadığım için hem de yarın için kaygılıyım. Bir kısır döngü.",
        "Geçen hafta bir mail attım, hala cevap gelmedi. Her gün kontrol ediyorum, belki yanlış bir şey yazdım diye tekrar okuyorum. Muhtemelen önemli değil ama kafamdan çıkmıyor. Başka işlere odaklanamıyorum.",
        "Toplantıdan önce hazırlandım, her şeyi düşündüm. Ama toplantıda bir şey sordular, dondum kaldım. Sonra saatlerce o anı düşündüm. Herkes fark etmiştir, aptal göründüm. Bir dahaki toplantıda daha kötü olacak.",
        "Bazen kendimi sakinleştiriyorum, her şey iyi olacak diyorum. Bazen de panik yapıyorum, ya olmazsa diye. Bu iki hal arasında gidip geliyorum. Hangisi gerçek bilmiyorum. Ama kaygı hep bir yerde bekliyor.",
        "Bazen geleceği düşünmek güzel. Bazen de çok korkutuyor. Belirsizlik bazen heyecan verici, bazen felç edici. Bugün ikinci türünden bir gündü. Her olasılık kafamda döndü, çoğu kötüydü.",
        "Dün gece yine uyuyamadım. Yarın olacakları düşündüm. Ya bir şey ters giderse? Ya hazır değilsem? Ya herkes beni yargılarsa? Kafam durmadı. Sabaha yorgun uyandım ama kaygı dinlenmedi.",
        "İnsanlar bana neden bu kadar endişeleniyorsun diyor. Keşke bilsem. Durduramıyorum. Mantık bir şey söylüyor ama duygular başka. Ve duygular her zaman kazanıyor.",
    ],
    
    'stres': [
        "Pazartesi başladığında liste çok uzundu. Salı daha da uzadı. Çarşamba artık kontrol edemiyordum. Bugün cuma ve hala bitiremediğim işler var. Hafta sonu da çalışmam gerekecek. Bu tempo sürdürülebilir değil.",
        "Sabah toplantı, öğlen deadline, akşam rapor. Yemek yemeyi unuttum. Gece eve geldim, yatamadım, işler kafamdan çıkmadı. Sabah yorgun uyandım, aynı döngü başladı. Vücudum bağırıyor ama duramıyorum.",
        "Patron bir şey istedi, müşteri başka, ekip arkadaşı yardım bekliyor. Hepsine yetişmeye çalışıyorum ama kalite düşüyor. Kalite düşünce daha çok iş çıkıyor. Kısır döngüdeyim, çıkış yolu göremiyorum.",
        "Son günlerde boynumdaki ağrı artıyor. Baş ağrısı neredeyse her gün. Mide de karıştı. Doktora gitmeliyim ama zamanım yok. Stres olduğunu biliyorum ama stresi azaltacak zamanım da yok. İronik.",
        "Kahve içmeden ayakta duramıyorum. Günde 5-6 fincan içiyorum. Uyuyamıyorum, çünkü kafein. Kafein içiyorum, çünkü uyuyamıyorum. Vücudum protesto ediyor ama iş bitmeli.",
        "Hafta sonu bile kafam rahat değil. Eve iş getiriyorum. Tatil planı yapamıyorum çünkü iş var. Ama bu tempoda devam edersem çökeceğim. Bir şey değişmeli ama neyi nasıl değiştireceğimi bilmiyorum.",
        "Herkes bir şey bekliyor benden. Evde, işte, sosyal hayatta. Her yerde sorumluluk. Bazen bırakıp gitsem diyorum ama gidemiyorum. Sıkıştım kaldım, nefes alamıyorum.",
    ],
    
    'bipolar': [
        "Geçen ay inanılmazdı. Gece 3-4 saat uyuyordum, gündüz süper enerjiktim. Üç projeye birden başladım, hepsini bitireceğime emindim. Şimdi o projeler yarım kaldı, ben yataktan çıkamıyorum. O enerji nereye gitti bilmiyorum.",
        "Salı günü kendimi dünyanın en güçlü insanı gibi hissettim. Her şeyi başarabilirim dedim. Çarşamba hala iyiydim. Perşembe bir şey oldu, ne olduğunu bilmiyorum, düşmeye başladım. Cuma yataktaydım. Cumartesi de, pazar da.",
        "İnsanlar beni anlamıyor. Bir gün çok konuşkansam ertesi gün sessizim. Bazen planlar yapıyorum, sonra iptal ediyorum. Tutarsızım diyorlar. Ama kontrol edemiyorum ki. Vücudum kendi istediğini yapıyor.",
        "Hayatım bir roller coaster gibi. Yukarı çıkarken harika, her şey mümkün. Ama sonra iniş geliyor ve iniş çok uzun sürüyor. Yukarıdayken yapılan hataların bedelini aşağıda ödüyorum. Ve yine yukarı, yine aşağı.",
        "Bazen düşünüyorum, bu enerjik halim mi gerçek ben, yoksa bu yorgun halim mi. İkisi de ben. Ama birbirine çok zıt. Hangisi olacağını seçemiyorum, sabah uyanınca anlıyorum. Bugün aşağı günlerden biri.",
        "Geçen ay çok para harcadım. O an mantıklı geldi. Şimdi pişmanım ama o zaman durduramadım. Bu tür şeyler hep oluyor. Yükselirken kontrol kaybolur, düşerken pişmanlık gelir.",
        "Bazen dünyayı kucaklayacak enerjim var. Herkesle konuşurum, planlar yaparım, coşarım. Sonra bir hafta kimseyi görmek istemem. Bu iki uç arasında denge yok. Orta yol nerede bilmiyorum.",
    ],
    
    'normal': [
        "Bu hafta işler yoğundu ama yönetebildim. Birkaç gece geç kaldım ama hafta sonu dinlendim. Arkadaşlarla buluştuk, güzel vakit geçirdik. Pazartesi yine başlayacak ama şimdilik keyifliyim.",
        "Hayatımda mükemmel değil her şey. İşte bazen stres oluyor, bazen eve yorgun geliyorum. Ama genel olarak dengedeyim. İyi günler de var, biraz zor günler de. Normal işte.",
        "Bugün hem iyi hem biraz yorucu şeyler oldu. Sabah toplantı gergin geçti ama öğleden sonra düzeldi. Akşam spor yaptım, iyi geldi. Yatarken düşündüm, idare eder bir gündü.",
        "Bazen endişeleniyorum tabii, herkes eder. Ama abartmıyorum. Bir sorun olursa çözmeye çalışıyorum. Çözemediğim şeyler için de kafayı yemiyorum. Hayat böyle, kabullendim.",
        "Dün biraz canım sıkkındı, nedeni belirsiz. Ama bugün geçti. Böyle günler olabiliyor. Önemli olan kalıcı olmaması. Şimdilik iyiyim, yarın da büyük ihtimalle iyi olacağım.",
        "İş hayatı zorluyor bazen ama dengede tutmaya çalışıyorum. Hobilerime zaman ayırıyorum, arkadaşlarla görüşüyorum. Her şeyi yapamıyorum ama olsun, yapabildiğim kadar.",
        "Hayattan beklentilerim gerçekçi. Mükemmel olmak zorunda değil. İyi günler oluyor, zor günler oluyor. Zor günlerde de yarın daha iyi olacağını biliyorum. Bu beni rahatlatıyor.",
    ],
}

# =============================================================================
# BİRLEŞTİRME FONKSİYONU
# =============================================================================

def generate_combined_dataset():
    """V1 ve V2 verilerini birleştir."""
    
    print("="*60)
    print("DSM-5 BİRLEŞİK VERİ SETİ V3")
    print("="*60)
    
    all_data = []
    
    # 1. V1 verisini yükle (generate_clinical_mood_data.py'den)
    print("\n📦 V1 temel veri seti yükleniyor...")
    import subprocess
    subprocess.run(['python', 'generate_clinical_mood_data.py'], capture_output=True)
    
    try:
        df_v1 = pd.read_csv('data/clinical_mood_dataset.csv')
        print(f"   V1 yüklendi: {len(df_v1)} örnek")
        
        for _, row in df_v1.iterrows():
            all_data.append({
                'text': row['text'],
                'label': row['label'],
                'source': row.get('source', 'v1_base'),
                'length': 'short' if len(str(row['text'])) < 80 else 'medium' if len(str(row['text'])) < 200 else 'long'
            })
    except Exception as e:
        print(f"   V1 yüklenemedi: {e}")
    
    # 2. Sınır örnekleri ekle
    print("\n🎯 Sınır örnekleri ekleniyor...")
    boundary_count = 0
    for boundary_type, info in BOUNDARY_EXAMPLES.items():
        for sample in info['samples']:
            all_data.append({
                'text': sample,
                'label': info['label'],
                'source': f'boundary_{boundary_type}',
                'length': 'medium'
            })
            boundary_count += 1
    print(f"   Boundary: {boundary_count} örnek")
    
    # 3. Uzun karmaşık metinler ekle
    print("\n📚 Uzun karmaşık metinler ekleniyor...")
    long_count = 0
    for category, samples in LONG_COMPLEX.items():
        for sample in samples:
            all_data.append({
                'text': sample.replace('\n', ' ').strip(),
                'label': category,
                'source': 'long_complex',
                'length': 'long'
            })
            long_count += 1
    print(f"   Long: {long_count} örnek")
    
    # DataFrame oluştur
    df = pd.DataFrame(all_data)
    
    # Tekrarları kaldır
    before = len(df)
    df = df.drop_duplicates(subset=['text'])
    after = len(df)
    print(f"\n🧹 Tekrar temizliği: {before} → {after} ({before-after} tekrar)")
    
    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    return df

def analyze_and_save(df: pd.DataFrame):
    """Analiz et ve kaydet."""
    
    print("\n" + "="*60)
    print("📊 VERİ SETİ ANALİZİ")
    print("="*60)
    
    print(f"\n📈 Toplam örnek: {len(df)}")
    
    print(f"\n📊 Sınıf dağılımı:")
    print(df['label'].value_counts())
    
    print(f"\n📊 Uzunluk dağılımı:")
    length_dist = df['length'].value_counts()
    total = len(df)
    for length in ['short', 'medium', 'long']:
        count = length_dist.get(length, 0)
        pct = count / total * 100
        print(f"   {length}: {count} ({pct:.1f}%)")
    
    # Boundary örnekleri
    boundary_count = df[df['source'].str.contains('boundary', na=False)].shape[0]
    print(f"\n🎯 Sınır örnekleri: {boundary_count} ({boundary_count/total*100:.1f}%)")
    
    # Kaydet
    output_path = Path("data/clinical_mood_dataset.csv")
    df[['text', 'label', 'source']].to_csv(output_path, index=False)
    
    print(f"\n✅ Veri seti kaydedildi: {output_path}")
    print(f"   Toplam örnek: {len(df)}")

if __name__ == "__main__":
    df = generate_combined_dataset()
    analyze_and_save(df)
    
    print("\n" + "="*60)
    print("✅ BİRLEŞİK VERİ SETİ V3 TAMAMLANDI!")
    print("="*60)
