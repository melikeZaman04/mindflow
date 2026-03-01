#!/usr/bin/env python3
"""
DSM-5 Kriterlerine Dayalı Psikolojik Veri Seti Üretici

KAYNAKLAR:
1. DSM-5 (Diagnostic and Statistical Manual of Mental Disorders, 5th Edition)
2. Beck Depression Inventory (BDI)
3. Hamilton Anxiety Rating Scale (HAM-A)
4. Perceived Stress Scale (PSS)
5. Mood Disorder Questionnaire (MDQ) - Bipolar

Bu veri seti EĞİTİM AMAÇLIDIR, klinik teşhis için KULLANILMAMALIDIR.
"""

import pandas as pd
import random
from pathlib import Path
from typing import List, Dict, Tuple

# =============================================================================
# DSM-5 KRİTERLERİNE DAYALI ŞABLONLAR
# =============================================================================

DSM5_CRITERIA = {
    'depresyon': {
        'core_symptoms': [
            "Bugün içimde derin bir hüzün var, hiçbir şey bu karanlığı dağıtamıyor",
            "Sabahları uyandığımda yoğun bir üzüntü hissediyorum, gün boyu devam ediyor",
            "Her şey gri görünüyor, içimde sürekli bir ağırlık var",
            "Kendimi son derece mutsuz hissediyorum, bu his günlerdir geçmiyor",
            "İçimdeki bu boşluk hissi dayanılmaz boyutlara ulaştı",
            "Eskiden sevdiğim hiçbir şey artık bana zevk vermiyor",
            "Hobilerimi tamamen bıraktım, artık ilgimi çekmiyor",
            "Arkadaşlarımla görüşmek bile istemiyorum, eskisi gibi keyif almıyorum",
            "Yemek yemek bile anlamsız geliyor, tadı yok hiçbir şeyin",
            "Müzik dinlemek, film izlemek, hiçbir şey mutlu etmiyor",
        ],
        'cognitive_symptoms': [
            "Kendimi tamamen değersiz hissediyorum, kimsenin umurunda değilim",
            "Her şey benim hatam gibi geliyor, sürekli kendimi suçluyorum",
            "Başkalarına yük olduğumu düşünüyorum, olmasam daha iyi",
            "Hiçbir şeyi başaramıyorum, tam bir başarısızım",
            "Geçmişte yaptığım hatalar kafamdan çıkmıyor, kendimi affedemiyorum",
            "Düşüncelerimi toparlayamıyorum, konsantre olamıyorum",
            "Basit kararlar bile vermekte zorlanıyorum",
            "Okuduğumu anlayamıyorum, zihnim sürekli dağılıyor",
            "İşe odaklanamıyorum, verimim çok düştü",
            "Hafızam çok zayıfladı, her şeyi unutuyorum",
            "Geleceğe dair hiçbir umudum kalmadı",
            "Hayatımın düzeleceğine inanmıyorum artık",
            "Yarınlar için hiçbir planım yok, anlamsız geliyor",
            "Bu durumdan hiç çıkamayacakmışım gibi hissediyorum",
            "İleride güzel günler göreceğimi düşünemiyorum",
        ],
        'physical_symptoms': [
            "Geceleri saatlerce uyuyamıyorum, sabaha kadar düşünüyorum",
            "Çok erken uyanıyorum ve bir daha uyuyamıyorum",
            "Günde 12 saatten fazla uyuyorum ama hâlâ yorgunum",
            "Uyku düzenim tamamen bozuldu, gece gündüz karıştı",
            "Kabuslar görüyorum, uyumaktan korkuyorum",
            "Sabah yataktan kalkmak için saatlerce mücadele ediyorum",
            "Hareket etmek bile çok zor geliyor, vücudum ağır",
            "Her şeyi ağır çekimde yapıyorum, enerjim yok",
            "Oturup kalkmak bile yoruyor beni",
            "Evden çıkmak için kendimi zorluyorum ama yapamıyorum",
            "Sabah kalktığımda bile bitkin hissediyorum",
            "En basit işler bile beni çok yoruyor",
            "Enerjim tamamen tükendi, hiçbir şey yapamıyorum",
            "Sürekli bir yorgunluk hissi var, dinlensem de geçmiyor",
            "Vücudum kurşun gibi ağır, kımıldamak istemiyorum",
        ],
        'behavioral_symptoms': [
            "Kimseyle konuşmak istemiyorum, yalnız kalmak istiyorum",
            "Telefonlara cevap vermiyorum, mesajları okumuyorum",
            "İnsanlardan kaçıyorum, sosyal ortamlardan uzak duruyorum",
            "Ailemle bile görüşmek istemiyorum, onları da üzüyorum",
            "Evden çıkmıyorum günlerdir, dışarısı çok zor geliyor",
            "Günlerdir duş almadım, umurumda değil",
            "Yemek yemeyi unutuyorum, iştahım yok zaten",
            "Kendime bakmak anlamsız geliyor",
            "Dış görünüşüm umurumda değil artık",
            "Temizlik, düzen hiçbir şey yapamıyorum",
        ],
    },
    
    'anksiyete': {
        'core_symptoms': [
            "Sürekli bir şeylerin kötü gideceği hissine kapılıyorum",
            "Geleceğe dair yoğun bir endişe içindeyim, rahat edemiyorum",
            "Kafamda sürekli olumsuz senaryolar dönüyor, duramıyorum",
            "Her an kötü bir haber alacakmış gibi hissediyorum",
            "Belirsizlik beni çok kaygılandırıyor, her şeyi kontrol etmek istiyorum",
            "Endişelerimi durduramıyorum, kafam hiç susmuyorum",
            "Kaygılarım kontrolden çıktı, başa çıkamıyorum",
            "Ne kadar uğraşsam da sakinleşemiyorum",
            "Düşüncelerim spirale giriyor, çıkamıyorum",
            "Mantıklı düşünmeye çalışıyorum ama kaygı galip geliyor",
        ],
        'physical_symptoms': [
            "Yerinde duramıyorum, sürekli bir tedirginlik var",
            "İçimde bir sıkıntı var, rahat edemiyorum",
            "Oturamıyorum, sürekli hareket etmem gerekiyor",
            "Bir felaket olacakmış gibi hissediyorum",
            "Huzursuzluktan uyuyamıyorum",
            "Kaygı beni çok yoruyor, enerjim tükeniyor",
            "Sürekli gergin olmaktan bitkin düşüyorum",
            "Stres beni fiziksel olarak da çok etkiliyor",
            "Kaygı yüzünden hiçbir şeye odaklanamıyorum",
            "Zihnimde sürekli endişeler dönüyor, iş yapamıyorum",
            "Kafam başka yerde, burada değilim sanki",
            "Çok çabuk sinirleniyorum, tahammülüm kalmadı",
            "En küçük şeyde patlıyorum, kendimi kontrol edemiyorum",
            "Gerginlikten çevremdekilere de kötü davranıyorum",
            "Omuzlarım ve boynum çok gergin, ağrıyor",
            "Çenem kasılıyor, dişlerimi sıkıyorum",
            "Vücudum sürekli gergin, gevşeyemiyorum",
            "Düşünceler yüzünden uyuyamıyorum",
            "Gece kaygıyla uyanıyorum, ter içindeyim",
            "Uyumadan önce kafam durmuyor, saatlerce düşünüyorum",
        ],
        'panic_symptoms': [
            "Aniden kalbim çok hızlı çarpmaya başladı, ölüyorum sandım",
            "Nefes alamıyorum, boğuluyormuşum gibi hissediyorum",
            "Göğsümde sıkışma var, kalp krizi geçiriyorum sandım",
            "Ellerim titriyor, terliyorum, çok kötü hissediyorum",
            "Her an bayılacakmışım gibi hissediyorum",
            "Kontrolü kaybediyorum, deliriyorum sanki",
            "Aniden çok yoğun bir korku sardı beni, sebepsiz",
            "Vücudum uyuşuyor, his kaybı yaşıyorum",
        ],
        'social_anxiety': [
            "İnsanların önünde konuşmak beni çok korkutuyor",
            "Topluluk içinde yargılanacağımdan çok korkuyorum",
            "Tanımadığım insanlarla konuşmak panik yapıyor",
            "Herkesin beni izlediğini, eleştirdiğini hissediyorum",
            "Sosyal ortamlarda kendimi çok garip hissediyorum",
        ],
    },
    
    'stres': {
        'work_academic_stress': [
            "İş yükü altında eziliyorum, başa çıkamıyorum",
            "Teslim tarihleri yetişmiyor, panik içindeyim",
            "Patron sürekli baskı yapıyor, dayanamıyorum",
            "Çok fazla sorumluluk var, altından kalkamıyorum",
            "Her gün yeni görevler ekleniyor, bunalıyorum",
            "Performans beklentileri çok yüksek, yetemiyorum",
            "Deadline'lar üst üste geldi, nefes alamıyorum",
            "İşte sürekli bir koşuşturma, duramıyorum",
            "Herkes bir şey istiyor, parçalanacağım",
            "Verimim düştü, yetiştiremiyorum, stres artıyor",
        ],
        'time_pressure': [
            "Zamanım hiç yetmiyor, sürekli gecikiyorum",
            "Her şey acil, öncelik belirleyemiyorum",
            "Gün 24 saat yetmiyor, yapılacaklar bitmiyor",
            "Sürekli bir şeylere yetişmeye çalışıyorum",
            "Zaman akıp gidiyor, hiçbir şey yapamıyorum",
        ],
        'physical_stress_symptoms': [
            "Stres baş ağrısı çok şiddetli, ilaç bile kesmiyor",
            "Midem sürekli bulanıyor, yiyemiyorum",
            "Geceleri uyuyamıyorum, işler kafamdan çıkmıyor",
            "Çok fazla kahve içiyorum, yoksa ayakta duramıyorum",
            "Stres yüzünden kilo aldım",
            "Bağışıklığım düştü, sürekli hastalanıyorum",
            "Kaslarım çok gergin, sırtım ağrıyor",
        ],
        'emotional_stress': [
            "Her şey çok fazla geliyor, bunalıyorum",
            "Stres yüzünden ailemle kavga ediyorum",
            "Sabrım tükendi, en küçük şeyde patlıyorum",
            "Kendime zaman ayıramıyorum, tükeniyorum",
            "Stres altında düzgün düşünemiyorum",
            "Her şeyi aynı anda yapmaya çalışıyorum, karmaşa",
            "Dinlenmeye vakit yok, sürekli çalışmak zorundayım",
        ],
        'burnout': [
            "Tamamen tükendim, devam edemiyorum",
            "İşten soğudum, motivasyonum sıfır",
            "Her sabah kalkmak işkence, gitmek istemiyorum",
            "Yaptığım işin anlamını sorgulamaya başladım",
            "Fiziksel ve mental olarak bitkin düştüm",
        ],
    },
    
    'bipolar': {
        'mood_swings': [
            "Dün dünyaların en mutlu insanıydım, bugün dipsiz bir çukurdayım",
            "Ruh halim çok hızlı değişiyor, kendim bile şaşırıyorum",
            "Sabah çok enerjikken akşam yıkılıyorum",
            "Bazen günlerce çok mutlu oluyorum, sonra ani bir düşüş",
            "Duygularım bir roller coaster gibi, kontrol edemiyorum",
            "Bir gün her şeyi yapabileceğimi hissediyorum, ertesi gün yaprak gibi",
            "Modum saatler içinde bile değişebiliyor",
            "İnişli çıkışlı bir hayat yaşıyorum, dengesizim",
        ],
        'manic_symptoms': [
            "Son günlerde enerjim inanılmaz yüksek, uyumaya ihtiyacım yok",
            "Çok fazla konuşuyorum, düşüncelerim çok hızlı akıyor",
            "Kendimi çok özel ve güçlü hissediyorum, her şeyi başarabilirim",
            "Para harcama kontrolsüz, alışveriş yapma dürtüsü çok yoğun",
            "Birden çok projeye başladım, hepsini bitireceğim",
            "Uyku 3-4 saat yetiyor, enerjim bitmiyor",
            "Fikirlerim çok hızlı geliyor, yetişemiyorum",
            "Riskli davranışlar sergiliyorum, sonuçları düşünmüyorum",
            "Kendimi durduramıyorum, sürekli bir şeyler yapmalıyım",
            "Çevremdekiler beni sakinleştirmeye çalışıyor ama dinlemiyorum",
        ],
        'depressive_episodes': [
            "Haftalardır çok enerjiktim, şimdi yerden kalkamıyorum",
            "O kadar iyi hissediyordum ki, bu düşüş daha da zor",
            "Manik dönemden sonra çöküş çok ağır oluyor",
            "Bir ay önce uçuyordum, şimdi en derin çukurdayım",
            "Yükseldikten sonra düşüş her seferinde daha zor",
        ],
        'mixed_states': [
            "Aynı anda hem çok enerjik hem çok mutsuzum",
            "Ağlarken bile içimde bir huzursuzluk, durgunluk yok",
            "Kafam çok hızlı çalışıyor ama içim karanlık",
            "Uykusuzum ama yorgunum, enerjik ama umutsuzum",
        ],
    },
    
    'normal': {
        'positive_emotions': [
            "Bugün kendimi gayet iyi hissediyorum, her şey yolunda",
            "Güne güzel başladım, motivasyonum yerinde",
            "Genel olarak mutluyum, hayatımdan memnunum",
            "Dengeli ve sakin hissediyorum kendimi",
            "Bugün verimli bir gün geçirdim, kendimle barışığım",
            "Küçük şeylere bile sevinebiliyorum, şükrediyorum",
            "Arkadaşlarımla güzel vakit geçirdim, keyfim yerinde",
            "Hobilerimle ilgilenmeye zaman bulabildim, çok iyi geldi",
            "Egzersiz yaptım, kendimi enerjik hissediyorum",
            "Ailemle güzel bir yemek yedik, huzurluyum",
        ],
        'neutral_emotions': [
            "Bugün normal bir gündü, iniş çıkış olmadan geçti",
            "Rutin işlerimi hallettim, her şey standart",
            "Ne çok mutlu ne çok üzgün, ortada bir yerdeyim",
            "Günlük işlerimi yaptım, akşam dinlendim",
            "Sakin bir gün geçti, özel bir durum olmadı",
            "Her zamanki gibi bir gündü, şikayet yok",
            "İşler yolunda gidiyor, stabil hissediyorum",
            "Normal tempoda bir gün, dengeli geçti",
        ],
        'coping_well': [
            "Biraz stresli bir dönem ama idare edebiliyorum",
            "Zorluklar var ama üstesinden geliyorum",
            "Bazen kaygılanıyorum ama kontrol altında",
            "Yorucu bir hafta oldu ama dinlenince düzeliyor",
            "Bazı günler zor oluyor ama genel olarak iyiyim",
            "Problemler var ama çözüm odaklı düşünebiliyorum",
            "Hayatın iniş çıkışları normal, başa çıkabiliyorum",
        ],
        'self_care': [
            "Bugün kendime zaman ayırdım, çok iyi geldi",
            "Erken yattım, sabah dinlenmiş uyandım",
            "Sağlıklı beslendim, spor yaptım, kendime baktım",
            "Meditasyon yaptım, zihnim çok rahatladı",
            "Doğada yürüyüş yaptım, kafam çok açıldı",
            "Kitap okudum, kendimi geliştirdim",
        ],
    },
}

# Zaman ifadeleri
TIME_EXPRESSIONS = [
    "Bugün", "Bu sabah", "Bu akşam", "Son birkaç gündür", "Son zamanlarda",
    "Son bir haftadır", "Geçen haftadan beri", "Uzun süredir", "Bir süredir",
    "Bu aralar", "Son dönemde", "Günlerdir", "Haftalardır", "Bir aydır",
]

# Yoğunluk ifadeleri
INTENSITY_WORDS = {
    'high': ["çok", "aşırı", "son derece", "inanılmaz", "fazlasıyla", "oldukça"],
    'medium': ["biraz", "bazen", "ara sıra", "zaman zaman", "kısmen"],
    'low': ["hafif", "birazcık", "nadiren", "pek", "çok değil ama"],
}

# Bağlaçlar
CONNECTORS = [
    ", ", ". ", " ve ", " ama ", " fakat ", " çünkü ", " oysa ", 
    " üstelik ", " ayrıca ", " bunun yanında ", " hatta ",
]

def augment_sentence(sentence: str, intensity: str = 'high') -> List[str]:
    """Cümleyi zaman ve yoğunluk ifadeleriyle çeşitlendir."""
    variations = [sentence]
    
    for time_expr in random.sample(TIME_EXPRESSIONS, min(3, len(TIME_EXPRESSIONS))):
        if not sentence.lower().startswith(time_expr.lower()):
            variations.append(f"{time_expr} {sentence[0].lower()}{sentence[1:]}")
    
    return variations

def combine_sentences(sentences: List[str], count: int = 50) -> List[str]:
    """İki cümleyi birleştirerek uzun ifadeler oluştur."""
    combined = []
    for i in range(min(count, len(sentences))):
        if len(sentences) >= 2:
            s1, s2 = random.sample(sentences, 2)
            connector = random.choice(CONNECTORS)
            combined.append(f"{s1}{connector}{s2[0].lower()}{s2[1:]}")
    return combined

# Günlük şablonları
JOURNAL_TEMPLATES = {
    'depresyon': [
        "Bugün yine o karanlık bulut üzerimde. {s1}. Eskiden mutlu olduğum şeyleri düşününce içim daha da kararıyor. {s2}. Kimseyle konuşmak istemiyorum. {s3}.",
        "Son bir haftadır her şey çok ağır geliyor. {s1}. İşe gitmek için kendimi zorluyorum ama orada da verimli olamıyorum. {s2}. Bu döngüden çıkamıyorum. {s3}.",
    ],
    'anksiyete': [
        "Sabahtan beri içimde bir sıkıntı var, duramıyorum. {s1}. Yarınki toplantıyı düşündükçe kalbim hızlanıyor. {s2}. Ya bir şey yanlış giderse diye kafam durmaksızın çalışıyor. {s3}.",
        "Bugün panik atak geçirdim sanırım. {s1}. Bir anda nefesim kesildi, kalbim çok hızlı attı. {s2}. Şimdi biraz daha iyiyim ama hala tedirginim. {s3}.",
    ],
    'stres': [
        "İş yükü altında eziliyorum. {s1}. Teslim tarihleri birbirini kovalıyor, hiçbirine yetişemiyorum. {s2}. Bu tempoda devam edemeyeceğim. {s3}.",
        "Bugün ofiste çok çalıştım ama yarına yetişmesi gereken iş hala bitmedi. {s1}. Evde de rahat edemiyorum, kafam sürekli işte. {s2}. Ne zaman biter bu. {s3}.",
    ],
    'bipolar': [
        "Son birkaç gün çok gariptim. {s1}. Önceki hafta sanki süper güçlerim varmış gibi hissediyordum, şimdi derin bir çukurdayım. {s2}. Bu iniş çıkışlar beni bitiriyor. {s3}.",
        "Dün gece çok az uyudum ama hiç yorgun değilim. {s1}. Kafamda binlerce fikir var, hepsini hayata geçirmek istiyorum. {s2}. Ama geçen ay yerden kalkamıyordum. {s3}.",
    ],
    'normal': [
        "Bugün güzel bir gün geçirdim. {s1}. İşte verimli oldum, akşam arkadaşlarla buluştuk. {s2}. Hayat bazen zorlaşıyor ama genel olarak iyiyim. {s3}.",
        "Normal bir gündü, şikayet yok. {s1}. Sabah spor yaptım, gün boyu enerjik hissettim. {s2}. Akşam kitap okuyorum, huzurluyum. {s3}.",
    ],
}

def generate_dataset(samples_per_category: int = 400) -> pd.DataFrame:
    """DSM-5 kriterlerine dayalı veri seti üret."""
    
    data = []
    
    for category, symptom_groups in DSM5_CRITERIA.items():
        print(f"🔄 {category.upper()} verisi üretiliyor...")
        
        all_sentences = []
        
        # Tüm semptom gruplarından cümleleri topla
        for group_name, sentences in symptom_groups.items():
            all_sentences.extend(sentences)
        
        # 1. Temel cümleleri ekle
        for sentence in all_sentences:
            data.append({
                'text': sentence,
                'label': category,
                'source': 'dsm5_base',
                'length': 'short'
            })
        
        # 2. Augmented versiyonlar
        for sentence in all_sentences:
            augmented = augment_sentence(sentence, 
                                        intensity='high' if category != 'normal' else 'medium')
            for aug_sent in augmented[:2]:
                data.append({
                    'text': aug_sent,
                    'label': category,
                    'source': 'dsm5_augmented',
                    'length': 'short'
                })
        
        # 3. Kombine cümleler
        combined = combine_sentences(all_sentences, count=40)
        for comb_sent in combined:
            data.append({
                'text': comb_sent,
                'label': category,
                'source': 'dsm5_combined',
                'length': 'medium'
            })
        
        # 4. Günlük şablonları
        if category in JOURNAL_TEMPLATES:
            for template in JOURNAL_TEMPLATES[category]:
                for _ in range(15):
                    if len(all_sentences) >= 3:
                        symptoms = random.sample(all_sentences, 3)
                        filled = template.format(s1=symptoms[0], s2=symptoms[1], s3=symptoms[2])
                        data.append({
                            'text': filled.replace("\n", " ").strip(),
                            'label': category,
                            'source': 'journal_template',
                            'length': 'long'
                        })
    
    df = pd.DataFrame(data)
    
    # Tekrarları kaldır
    df = df.drop_duplicates(subset=['text'])
    
    # Her kategoride dengeli örnek
    balanced_data = []
    for category in DSM5_CRITERIA.keys():
        cat_data = df[df['label'] == category]
        if len(cat_data) >= samples_per_category:
            balanced_data.append(cat_data.sample(samples_per_category, random_state=42))
        else:
            balanced_data.append(cat_data)
            shortfall = samples_per_category - len(cat_data)
            if shortfall > 0 and len(cat_data) > 0:
                extra = cat_data.sample(min(shortfall, len(cat_data)), replace=True, random_state=42)
                balanced_data.append(extra)
    
    final_df = pd.concat(balanced_data, ignore_index=True)
    final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    return final_df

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
    print(df['length'].value_counts())
    
    df['text_length'] = df['text'].str.len()
    print(f"\n📊 Ortalama metin uzunluğu (karakter):")
    for label in sorted(df['label'].unique()):
        avg_len = df[df['label'] == label]['text_length'].mean()
        print(f"   {label}: {avg_len:.0f}")
    
    print(f"\n📝 Örnek metinler:")
    for label in sorted(df['label'].unique()):
        print(f"\n   {label.upper()}:")
        samples = df[df['label'] == label].sample(min(2, len(df[df['label'] == label])))['text'].values
        for s in samples:
            text = s[:100] + "..." if len(s) > 100 else s
            print(f"      • {text}")

if __name__ == "__main__":
    print("="*60)
    print("DSM-5 KRİTERLERİNE DAYALI VERİ SETİ ÜRETİCİ")
    print("="*60)
    
    # Veri seti üret
    df = generate_dataset(samples_per_category=400)
    
    # Analiz et
    analyze_dataset(df)
    
    # Kaydet
    output_path = Path("data/clinical_mood_dataset.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df[['text', 'label', 'source']].to_csv(output_path, index=False)
    
    print(f"\n✅ Veri seti kaydedildi: {output_path}")
    print(f"   Toplam örnek: {len(df)}")
    
    print("\n" + "="*60)
    print("✅ VERİ SETİ BAŞARIYLA OLUŞTURULDU!")
    print("="*60)
