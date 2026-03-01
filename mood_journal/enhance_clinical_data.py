#!/usr/bin/env python3
"""
Clinical veri setini geliştirme scripti.

1. Normal sınıfına "zorlaştırılmış" örnekler ekle
2. Borderline kolonu ekle (zor vakalar için)
3. Mevcut örnekleri gözden geçir

Amaç: Gerçek dünya genellemesini artırmak
"""

import pandas as pd
from pathlib import Path

# Mevcut veriyi yükle
df = pd.read_csv('data/clinical_mood_dataset.csv')
print(f"Mevcut veri: {len(df)} örnek")
print(f"Dağılım:\n{df['label'].value_counts()}")

# Borderline kolonu ekle (varsayılan: False)
df['borderline'] = False
df['borderline_note'] = ''

# ============================================================
# 1. ZORLAŞTIRILMIŞ NORMAL ÖRNEKLERİ
# ============================================================
# Gerçek hayattaki "sağlıklı" insanlar: bazen yorgun, bazen stresli
# ama klinik düzeyde değil

hardened_normal_examples = [
    # Yorgun ama işlevsel
    ("Bugün çok yorgunum ama arkadaşlarımla buluşmak iyi geldi.", False, ""),
    ("Uyku düzenim bozuldu, biraz halsizim ama idare ediyorum.", False, ""),
    ("Son günlerde enerjim düşük ama işlerimi halledebiliyorum.", False, ""),
    ("Yorucu bir hafta oldu, dinlenmeye ihtiyacım var ama kötü değilim.", False, ""),
    ("Geceleri geç yatıyorum, sabahları zor kalkıyorum ama hayat devam.", False, ""),
    ("Biraz bitkin hissediyorum ama hafta sonu dinlenirim.", False, ""),
    ("Yorgunluktan bazen odaklanamıyorum ama geçici bu.", False, ""),
    
    # Stres var ama yönetilebilir  
    ("İşim yoğun ama molalar verince toparlıyorum.", False, ""),
    ("Deadlinelar yaklaşıyor, stresli ama başa çıkabiliyorum.", False, ""),
    ("Proje baskısı var ama adım adım ilerliyorum.", False, ""),
    ("Bazen işten bunalıyorum ama hafta sonu resetleniyor.", False, ""),
    ("Yoğun tempo var ama yönetilebilir düzeyde.", False, ""),
    ("Sınavlar yaklaşıyor, biraz gerginim ama hazırım.", False, ""),
    ("İş stresi var ama akşam spor yapınca atıyorum.", False, ""),
    ("Bugün çok iş vardı, yoruldum ama tatmin oldum.", False, ""),
    
    # Ufak kaygı ama işlevsellik yerinde
    ("Sunumdan önce geriliyorum ama sonunda iyi hissediyorum.", False, ""),
    ("Yeni insanlarla tanışırken biraz tedirginim ama açılıyorum.", False, ""),
    ("Bazen yarın ne olacak diye düşünüyorum ama takılmıyorum.", False, ""),
    ("Toplantılardan önce hafif heyecanlanıyorum, normal.", False, ""),
    ("Belirsizlik biraz rahatsız ediyor ama hayat böyle.", False, ""),
    ("Ara sıra endişeleniyorum ama kontrol altında.", False, ""),
    ("Telefon çaldığında bazen gerginleşiyorum ama geçiyor.", False, ""),
    
    # Üzgün ama depresyon değil
    ("Arkadaşımla tartıştık, üzgünüm ama geçer.", False, ""),
    ("Bugün modum düşük ama yarın daha iyi olur.", False, ""),
    ("Haberler beni üzdü ama hayata devam.", False, ""),
    ("Bazen yalnız hissediyorum ama sosyalleşince geçiyor.", False, ""),
    ("Nostaljik bir gün, biraz hüzünlüyüm ama kötü değil.", False, ""),
    ("İşler istediğim gibi gitmedi, hayal kırıklığı var ama önemli değil.", False, ""),
    
    # Karışık duygular ama dengeli
    ("Hem heyecanlı hem tedirginim, yeni işe başlıyorum.", False, ""),
    ("Bugün inişli çıkışlı geçti ama sonuç olarak iyiyim.", False, ""),
    ("Bazen motivasyonum düşüyor ama toparlanıyorum.", False, ""),
    ("Hafta ortası slump yaşadım ama cuma kendime geldim.", False, ""),
    ("Bazı günler daha zor ama genel olarak iyiyim.", False, ""),
    
    # Fiziksel şikayetler ama mental sağlıklı
    ("Başım ağrıyor ama ruh halim iyi.", False, ""),
    ("Mevsim geçişi, biraz halsizim ama normal.", False, ""),
    ("Uyku bozukluğu var ama mental olarak iyiyim.", False, ""),
    ("Grip geçiriyorum, yorgunum ama moralliyim.", False, ""),
]

# ============================================================
# 2. BORDERLINE ÖRNEKLER (Sınır vakalar)
# ============================================================
# Bu örnekler zor - birden fazla sınıfa ait olabilir
# Tek etiket veriyoruz ama borderline=True işaretliyoruz

borderline_examples = [
    # Normal-Anksiyete sınırı
    ("Toplantıdan önce kalbim hızlanıyor, ellerim titriyor ama sonra geçiyor.", 
     "normal", True, "normal-anksiyete sınırı, fizyolojik tepki var ama geçici"),
    ("Sürekli bir şeyleri unutacağım diye kontrol ediyorum ama hayatımı etkilemiyor.", 
     "normal", True, "normal-anksiyete sınırı, hafif obsesif eğilim"),
    ("Kalabalıkta bazen bunalıyorum ama kendimi zorlayınca geçiyor.", 
     "normal", True, "normal-anksiyete sınırı, sosyal rahatsızlık var"),
    
    # Normal-Stres sınırı
    ("İş yükü çok fazla, bazen nefes almakta zorlanıyorum ama hafta sonu düzeliyor.", 
     "stres", True, "stres-normal sınırı, yoğun ama yönetilebilir"),
    ("Sürekli koşturuyorum, dinlenmeye vakit yok ama şikayet etmiyorum.", 
     "stres", True, "stres-normal sınırı, kronikleşme riski"),
    ("Deadlinelar beni ezdiriyor ama işimi seviyorum.", 
     "normal", True, "normal-stres sınırı, iş-yaşam dengesi sorunu"),
    
    # Normal-Depresyon sınırı  
    ("Son zamanlarda eskisi kadar zevk almıyorum ama hayat devam ediyor.", 
     "normal", True, "normal-depresyon sınırı, anhedoni belirtisi olabilir"),
    ("Bazen 'ne anlamı var' diye düşünüyorum ama geçiyor.", 
     "normal", True, "normal-depresyon sınırı, varoluşsal sorgulama"),
    ("Sosyalleşmek istemiyorum ama zorlanınca gidiyorum ve iyi oluyor.", 
     "normal", True, "normal-depresyon sınırı, sosyal geri çekilme eğilimi"),
    
    # Stres-Depresyon sınırı
    ("Enerjim tükendi, hiçbir şey yapmak istemiyorum, işler birikti.", 
     "depresyon", True, "depresyon-stres sınırı, tükenmişlik olabilir"),
    ("Her gün aynı, monotonluk bunaltıyor, çıkış yolu göremiyorum.", 
     "depresyon", True, "depresyon-stres sınırı, kronik stres→depresyon"),
    ("Sürekli yorgunum ama uyuyamıyorum, kafa dinlenmiyor.", 
     "stres", True, "stres-depresyon sınırı, uyku bozukluğu"),
    
    # Stres-Anksiyete sınırı
    ("Sürekli bir şeyler olacak diye bekliyorum, rahat edemiyorum.", 
     "anksiyete", True, "anksiyete-stres sınırı, kronik gerginlik"),
    ("Her şeyi kontrol etmem lazım, yoksa bir şeyler ters gider.", 
     "anksiyete", True, "anksiyete-stres sınırı, kontrol ihtiyacı"),
    ("Yetişmeyecek diye panik yapıyorum, kalbim çarpıyor.", 
     "stres", True, "stres-anksiyete sınırı, deadline anksiyetesi"),
    
    # Anksiyete-Depresyon sınırı
    ("Sürekli endişeleniyorum ve bu beni tüketiyor, artık yoruldum.", 
     "anksiyete", True, "anksiyete-depresyon sınırı, anksiyete→tükenmişlik"),
    ("Bir şeyler kötü olacak diye bekliyorum, umudum azalıyor.", 
     "depresyon", True, "depresyon-anksiyete sınırı, umutsuzluk + kaygı"),
    ("Karar veremiyorum, her seçenek yanlış gibi, felç olmuş gibiyim.", 
     "anksiyete", True, "anksiyete-depresyon sınırı, karar verme zorluğu"),
    
    # Bipolar sınır vakaları
    ("Bazen çok enerjik ve üretken oluyorum, bazen de hiç istemiyorum.", 
     "bipolar", True, "bipolar sınırı, mood swing var ama hafif"),
    ("Bir gün her şeyi yapabilirim diyorum, ertesi gün motivasyonum sıfır.", 
     "bipolar", True, "bipolar sınırı, enerji dalgalanması"),
    ("Geceler yaratıcılığım patlıyor, gündüz çöküyorum.", 
     "bipolar", True, "bipolar sınırı, diurnal ritm bozukluğu"),
]

# ============================================================
# 3. MEVCUT VERİYİ GÜNCELLE
# ============================================================

# Zorlaştırılmış normal örnekleri ekle
new_normal_rows = []
for text, borderline, note in hardened_normal_examples:
    new_normal_rows.append({
        'text': text,
        'label': 'normal',
        'source': 'hardened_normal',
        'borderline': borderline,
        'borderline_note': note
    })

# Borderline örnekleri ekle
new_borderline_rows = []
for text, label, borderline, note in borderline_examples:
    new_borderline_rows.append({
        'text': text,
        'label': label,
        'source': 'borderline_cases',
        'borderline': borderline,
        'borderline_note': note
    })

# Yeni DataFrame'leri oluştur
df_new_normal = pd.DataFrame(new_normal_rows)
df_new_borderline = pd.DataFrame(new_borderline_rows)

# Birleştir
df_enhanced = pd.concat([df, df_new_normal, df_new_borderline], ignore_index=True)

print(f"\n{'='*60}")
print("VERİ SETİ GÜNCELLEMESİ")
print('='*60)
print(f"Eski veri: {len(df)} örnek")
print(f"Yeni normal: {len(df_new_normal)} örnek")
print(f"Yeni borderline: {len(df_new_borderline)} örnek")
print(f"Toplam yeni: {len(df_enhanced)} örnek")
print(f"\nYeni dağılım:")
print(df_enhanced['label'].value_counts())
print(f"\nBorderline örnekler: {df_enhanced['borderline'].sum()}")
print(f"\nKaynak dağılımı:")
print(df_enhanced['source'].value_counts())

# Kaydet
output_path = Path('data/clinical_mood_dataset_v2.csv')
df_enhanced.to_csv(output_path, index=False)
print(f"\n✅ Yeni veri seti kaydedildi: {output_path}")

# Eski veriyi yedekle
backup_path = Path('data/clinical_mood_dataset_backup.csv')
df.to_csv(backup_path, index=False)
print(f"✅ Eski veri yedeklendi: {backup_path}")

# Borderline örnekleri göster
print(f"\n{'='*60}")
print("BORDERLINE ÖRNEKLER ÖZETI")
print('='*60)
borderline_df = df_enhanced[df_enhanced['borderline'] == True]
for _, row in borderline_df.iterrows():
    print(f"\n[{row['label'].upper()}] {row['text'][:60]}...")
    print(f"   Not: {row['borderline_note']}")
