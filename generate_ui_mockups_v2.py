"""
MindFlow Kullanıcı Arayüzü Profesyonel Görseller
Akademik rapor için emoji-free, profesyonel UI görselleri
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, Polygon
import numpy as np
import os

# Font ayarları
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 10

# Renk paleti
COLORS = {
    'primary': '#667eea',
    'secondary': '#764ba2',
    'success': '#4ade80',
    'warning': '#fbbf24',
    'danger': '#f87171',
    'info': '#38bdf8',
    'dark': '#1e1b4b',
    'light': '#f8fafc',
    'bg': '#0f0c29',
    'card': '#1a1a2e',
    'normal': '#4ade80',
    'stres': '#fbbf24',
    'anksiyete': '#f97316',
    'depresyon': '#f87171',
    'bipolar': '#a855f7'
}

def draw_glass_card(ax, x, y, width, height, alpha=0.15, color='white'):
    """Glass morphism kartı çiz"""
    card = FancyBboxPatch((x, y), width, height,
                          boxstyle="round,pad=0.01,rounding_size=0.02",
                          facecolor=color, alpha=alpha,
                          edgecolor='white', linewidth=0.8)
    ax.add_patch(card)
    return card

def draw_button(ax, x, y, width, height, text, color='primary'):
    """Buton çiz"""
    btn = FancyBboxPatch((x, y), width, height,
                         boxstyle="round,pad=0.005,rounding_size=0.015",
                         facecolor=COLORS[color], alpha=0.85,
                         edgecolor='white', linewidth=0.5)
    ax.add_patch(btn)
    ax.text(x + width/2, y + height/2, text, ha='center', va='center',
            fontsize=9, color='white', fontweight='bold')

def draw_icon_circle(ax, x, y, radius, color, icon_text):
    """Yuvarlak ikon çiz"""
    circle = Circle((x, y), radius, facecolor=color, alpha=0.3, 
                   edgecolor=color, linewidth=1.5)
    ax.add_patch(circle)
    ax.text(x, y, icon_text, ha='center', va='center', 
           fontsize=12, color='white', fontweight='bold')

def create_home_page_v2():
    """Ana Sayfa - Profesyonel Versiyon"""
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    ax.set_facecolor(COLORS['bg'])
    fig.patch.set_facecolor(COLORS['bg'])
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    
    # Başlık
    ax.text(0.5, 0.96, 'MindFlow - Ana Sayfa Arayüzü', fontsize=16, 
           color='white', fontweight='bold', ha='center', 
           bbox=dict(boxstyle='round', facecolor=COLORS['primary'], alpha=0.3))
    
    # Header/Navigation Bar
    header = FancyBboxPatch((0.02, 0.88), 0.96, 0.05,
                            boxstyle="round,pad=0.005",
                            facecolor='white', alpha=0.1,
                            edgecolor='white', linewidth=0.5)
    ax.add_patch(header)
    
    # Logo
    ax.text(0.06, 0.905, 'MindFlow', fontsize=14, color='white', 
            fontweight='bold', va='center')
    ax.text(0.06, 0.895, 'Ruh Sagligi Gunlugu', fontsize=7, color='white', 
            alpha=0.6, va='top')
    
    # Nav links
    nav_items = ['Ana Sayfa', 'Gunluk', 'Analiz', 'Kaynaklar']
    for i, item in enumerate(nav_items):
        x = 0.55 + i * 0.11
        ax.text(x, 0.905, item, fontsize=9, color='white', 
                alpha=0.9 if i == 0 else 0.6, va='center', fontweight='bold' if i == 0 else 'normal')
    
    # Hero Section - Sol taraf
    ax.text(0.08, 0.78, 'Duygularini Anla,', fontsize=26, color='white', 
            fontweight='bold')
    ax.text(0.08, 0.71, 'Kendini Kesfet', fontsize=26, color='#a78bfa', 
            fontweight='bold')
    
    # Alt metin
    ax.text(0.08, 0.62, 'MindFlow ile gunluk duygularini kaydet,', 
            fontsize=11, color='white', alpha=0.85)
    ax.text(0.08, 0.58, 'yapay zeka destekli analizlerle ruh sagligini takip et.', 
            fontsize=11, color='white', alpha=0.85)
    ax.text(0.08, 0.54, 'Zihinsel saglik yolculugunda yaninda olalim.', 
            fontsize=11, color='white', alpha=0.85)
    
    # CTA Butonları
    draw_button(ax, 0.08, 0.44, 0.15, 0.05, 'Gunluk Yaz', 'primary')
    draw_button(ax, 0.25, 0.44, 0.15, 0.05, 'Analizleri Gor', 'secondary')
    
    # Hero Visual - Sağ taraf
    # Ana daire
    center = (0.72, 0.62)
    
    # Dış halkalar
    for r, alpha in [(0.18, 0.08), (0.14, 0.12), (0.10, 0.18)]:
        circle = Circle(center, r, facecolor=COLORS['primary'], alpha=alpha,
                       edgecolor='white', linewidth=0.5)
        ax.add_patch(circle)
    
    # Merkez ikon
    ax.text(center[0], center[1], 'AI', fontsize=28, color='white', 
           fontweight='bold', ha='center', va='center')
    ax.text(center[0], center[1] - 0.04, 'NLP', fontsize=12, color='white', 
           alpha=0.7, ha='center', va='center')
    
    # Çevredeki ikonlar (mood indicators)
    mood_positions = [
        (0.58, 0.72, '+', COLORS['success']),
        (0.60, 0.52, 'O', COLORS['warning']),
        (0.82, 0.75, '!', COLORS['info']),
        (0.86, 0.55, '*', COLORS['secondary']),
    ]
    for x, y, symbol, color in mood_positions:
        circle = Circle((x, y), 0.025, facecolor=color, alpha=0.6)
        ax.add_patch(circle)
        ax.text(x, y, symbol, fontsize=14, color='white', ha='center', va='center')
    
    # Features Section
    ax.text(0.5, 0.36, 'Neden MindFlow?', fontsize=16, color='white', 
            fontweight='bold', ha='center')
    ax.text(0.5, 0.33, 'Ruh sagliginizi takip etmenin en akilli yolu', 
            fontsize=10, color='white', alpha=0.7, ha='center')
    
    # Feature kartları
    features = [
        ('AI', 'Yapay Zeka Analizi', 'Turkce NLP modeli', COLORS['primary']),
        ('>', 'Detayli Raporlar', 'Haftalik/Aylik takip', COLORS['success']),
        ('S', 'Gizlilik Oncelikli', 'Sifreli veri saklama', COLORS['danger']),
        ('*', 'Kisisel Oneriler', 'AI destekli tavsiyeler', COLORS['warning']),
        ('H', 'Gecmis Takibi', 'Kolay erisim', COLORS['info']),
        ('+', 'Profesyonel Destek', 'Yardim kaynaklari', COLORS['secondary']),
    ]
    
    for i, (icon, title, desc, color) in enumerate(features):
        row = i // 3
        col = i % 3
        x = 0.08 + col * 0.30
        y = 0.14 - row * 0.14
        
        draw_glass_card(ax, x, y, 0.27, 0.12)
        
        # İkon dairesi
        circle = Circle((x + 0.05, y + 0.06), 0.025, facecolor=color, alpha=0.5)
        ax.add_patch(circle)
        ax.text(x + 0.05, y + 0.06, icon, fontsize=11, color='white', 
               ha='center', va='center', fontweight='bold')
        
        ax.text(x + 0.10, y + 0.075, title, fontsize=10, color='white', 
                fontweight='bold')
        ax.text(x + 0.10, y + 0.04, desc, fontsize=8, color='white', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig('outputs/ui_mockups/home_page_professional.png', dpi=200, 
                facecolor=fig.get_facecolor(), bbox_inches='tight')
    plt.close()
    print("  [OK] Ana Sayfa - home_page_professional.png")

def create_journal_page_v2():
    """Günlük Sayfası - Profesyonel Versiyon"""
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    ax.set_facecolor(COLORS['bg'])
    fig.patch.set_facecolor(COLORS['bg'])
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    
    # Başlık
    ax.text(0.5, 0.96, 'MindFlow - Gunluk Yazma Arayuzu', fontsize=16, 
           color='white', fontweight='bold', ha='center',
           bbox=dict(boxstyle='round', facecolor=COLORS['primary'], alpha=0.3))
    
    # Header
    header = FancyBboxPatch((0.02, 0.88), 0.96, 0.05,
                            boxstyle="round,pad=0.005",
                            facecolor='white', alpha=0.1,
                            edgecolor='white', linewidth=0.5)
    ax.add_patch(header)
    ax.text(0.06, 0.905, 'MindFlow', fontsize=14, color='white', 
            fontweight='bold', va='center')
    
    # Page Title
    ax.text(0.35, 0.82, 'Gunluk Yaz', fontsize=18, color='white', 
            fontweight='bold')
    ax.text(0.35, 0.79, 'Duygularinizi yazin, yapay zeka ile analiz edin', 
            fontsize=10, color='white', alpha=0.7)
    
    # Form Kartı
    draw_glass_card(ax, 0.08, 0.22, 0.48, 0.54)
    
    # Tarih alanı
    ax.text(0.11, 0.72, 'Tarih', fontsize=10, color='white', fontweight='bold')
    date_field = FancyBboxPatch((0.11, 0.66), 0.18, 0.045,
                                boxstyle="round,pad=0.003",
                                facecolor='white', alpha=0.08,
                                edgecolor='white', linewidth=0.5)
    ax.add_patch(date_field)
    ax.text(0.13, 0.68, '05/01/2026', fontsize=9, color='white', alpha=0.8)
    
    # Metin alanı
    ax.text(0.11, 0.62, 'Bugun nasil hissediyorsunuz?', fontsize=10, 
            color='white', fontweight='bold')
    text_area = FancyBboxPatch((0.11, 0.38), 0.42, 0.22,
                               boxstyle="round,pad=0.003",
                               facecolor='white', alpha=0.06,
                               edgecolor='white', linewidth=0.5)
    ax.add_patch(text_area)
    
    # Örnek metin
    sample_text = [
        'Bugun kendimi cok yorgun hissediyorum.',
        'Is stresi beni cok etkiliyor ve surekli',
        'endiseli hissediyorum. Toplantilarda',
        'odaklanmakta zorluk cekiyorum...'
    ]
    for i, line in enumerate(sample_text):
        ax.text(0.13, 0.56 - i * 0.04, line, fontsize=9, color='white', alpha=0.7)
    
    # Mood seçici
    ax.text(0.11, 0.35, 'Bugunku Ruh Haliniz', fontsize=10, 
            color='white', fontweight='bold')
    
    moods = [('Cok Iyi', '+', COLORS['success']), 
             ('Iyi', '>', COLORS['info']),
             ('Normal', 'O', COLORS['warning']),
             ('Kotu', '-', COLORS['danger']),
             ('Cok Kotu', 'X', COLORS['bipolar'])]
    
    for i, (label, symbol, color) in enumerate(moods):
        x = 0.11 + i * 0.085
        is_selected = i == 3  # "Kötü" seçili
        
        alpha = 0.4 if is_selected else 0.12
        mood_box = FancyBboxPatch((x, 0.265), 0.075, 0.07,
                                  boxstyle="round,pad=0.003",
                                  facecolor=color if is_selected else 'white', 
                                  alpha=alpha,
                                  edgecolor=color if is_selected else 'white', 
                                  linewidth=1.5 if is_selected else 0.5)
        ax.add_patch(mood_box)
        ax.text(x + 0.0375, 0.315, symbol, fontsize=16, ha='center', 
               va='center', color='white', fontweight='bold')
        ax.text(x + 0.0375, 0.275, label, fontsize=6, color='white', 
                ha='center', alpha=0.8)
    
    # Submit butonu
    draw_button(ax, 0.11, 0.23, 0.42, 0.04, 'Kaydet ve Analiz Et', 'primary')
    
    # Analiz Sonucu Kartı
    draw_glass_card(ax, 0.60, 0.22, 0.34, 0.54)
    ax.text(0.77, 0.72, 'Analiz Sonucu', fontsize=14, color='white', 
            fontweight='bold', ha='center')
    
    # Tespit edilen duygu
    ax.text(0.77, 0.66, 'Tespit Edilen Duygu:', fontsize=10, color='white', 
            alpha=0.7, ha='center')
    
    # Duygu sonuç kutusu
    result_box = FancyBboxPatch((0.67, 0.52), 0.20, 0.10,
                                boxstyle="round,pad=0.008",
                                facecolor=COLORS['anksiyete'], alpha=0.25,
                                edgecolor=COLORS['anksiyete'], linewidth=2)
    ax.add_patch(result_box)
    ax.text(0.77, 0.58, 'ANKSIYETE', fontsize=14, color='white', 
            fontweight='bold', ha='center')
    ax.text(0.77, 0.54, 'Kaygi ve Endise', fontsize=9, color='white', 
            alpha=0.8, ha='center')
    
    # Güven skoru
    ax.text(0.77, 0.48, 'Guven Skoru', fontsize=10, color='white', 
           alpha=0.7, ha='center')
    
    # Progress bar
    bar_bg = FancyBboxPatch((0.64, 0.44), 0.26, 0.025,
                            boxstyle="round,pad=0.002",
                            facecolor='white', alpha=0.1)
    ax.add_patch(bar_bg)
    bar_fill = FancyBboxPatch((0.64, 0.44), 0.26 * 0.87, 0.025,
                              boxstyle="round,pad=0.002",
                              facecolor=COLORS['anksiyete'], alpha=0.8)
    ax.add_patch(bar_fill)
    ax.text(0.91, 0.452, '%87', fontsize=9, color='white', fontweight='bold')
    
    # Şiddet seviyesi
    ax.text(0.77, 0.40, 'Siddet Seviyesi:', fontsize=10, color='white', 
            alpha=0.7, ha='center')
    
    severity_box = FancyBboxPatch((0.69, 0.35), 0.16, 0.04,
                                  boxstyle="round,pad=0.004",
                                  facecolor=COLORS['warning'], alpha=0.3,
                                  edgecolor=COLORS['warning'], linewidth=1.5)
    ax.add_patch(severity_box)
    ax.text(0.77, 0.37, 'ORTA', fontsize=11, color='white', 
            fontweight='bold', ha='center')
    
    # Öneri
    ax.text(0.64, 0.31, 'Oneri:', fontsize=10, color='white', fontweight='bold')
    recommendations = [
        'Derin nefes egzersizleri ve',
        'kisa yuruyusler yapmanizi',
        'oneriyoruz. Stres azaltici',
        'aktiviteler faydali olabilir.'
    ]
    for i, line in enumerate(recommendations):
        ax.text(0.64, 0.27 - i * 0.03, line, fontsize=8, color='white', alpha=0.8)
    
    # Son günlükler bölümü
    ax.text(0.08, 0.17, 'Son Gunlukleriniz', fontsize=12, color='white', 
            fontweight='bold')
    
    entries = [
        ('04/01/2026', 'Bugun guzel bir gun gecirdim...', 'Normal', COLORS['success']),
        ('03/01/2026', 'Cok stresli bir toplanti vardi...', 'Stres', COLORS['stres']),
        ('02/01/2026', 'Ailemle vakit gecirdim...', 'Normal', COLORS['success']),
    ]
    
    for i, (date, preview, mood, color) in enumerate(entries):
        y = 0.12 - i * 0.04
        draw_glass_card(ax, 0.08, y, 0.86, 0.035)
        ax.text(0.10, y + 0.017, date, fontsize=8, color='white', fontweight='bold')
        ax.text(0.20, y + 0.017, preview, fontsize=8, color='white', alpha=0.7)
        
        # Mood badge
        badge = FancyBboxPatch((0.82, y + 0.005), 0.08, 0.025,
                              boxstyle="round,pad=0.002",
                              facecolor=color, alpha=0.3)
        ax.add_patch(badge)
        ax.text(0.86, y + 0.017, mood, fontsize=7, color=color, 
               ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('outputs/ui_mockups/journal_page_professional.png', dpi=200, 
                facecolor=fig.get_facecolor(), bbox_inches='tight')
    plt.close()
    print("  [OK] Gunluk Sayfasi - journal_page_professional.png")

def create_analytics_page_v2():
    """Analiz Sayfası - Profesyonel Versiyon"""
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    ax.set_facecolor(COLORS['bg'])
    fig.patch.set_facecolor(COLORS['bg'])
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    
    # Başlık
    ax.text(0.5, 0.96, 'MindFlow - Analiz Paneli', fontsize=16, 
           color='white', fontweight='bold', ha='center',
           bbox=dict(boxstyle='round', facecolor=COLORS['primary'], alpha=0.3))
    
    # Header
    header = FancyBboxPatch((0.02, 0.88), 0.96, 0.05,
                            boxstyle="round,pad=0.005",
                            facecolor='white', alpha=0.1,
                            edgecolor='white', linewidth=0.5)
    ax.add_patch(header)
    ax.text(0.06, 0.905, 'MindFlow', fontsize=14, color='white', 
            fontweight='bold', va='center')
    
    # Page Title
    ax.text(0.5, 0.82, 'Duygusal Analiz', fontsize=18, color='white', 
            fontweight='bold', ha='center')
    ax.text(0.5, 0.79, 'Son 30 gunluk ruh sagligi ozeti', 
            fontsize=10, color='white', alpha=0.7, ha='center')
    
    # Stats kartları
    stats = [
        ('24', 'Toplam Gunluk', COLORS['primary']),
        ('30', 'Gun Araligi', COLORS['info']),
        ('Normal', 'Baskin Duygu', COLORS['success']),
        ('%72', 'Pozitif Oran', COLORS['secondary']),
    ]
    
    for i, (value, label, color) in enumerate(stats):
        x = 0.08 + i * 0.23
        draw_glass_card(ax, x, 0.66, 0.20, 0.10)
        
        # Değer
        ax.text(x + 0.10, 0.73, value, fontsize=20, color='white', 
                fontweight='bold', ha='center')
        ax.text(x + 0.10, 0.68, label, fontsize=9, color='white', 
                alpha=0.7, ha='center')
        
        # Alt çizgi
        line = FancyBboxPatch((x + 0.02, 0.665), 0.16, 0.003,
                             boxstyle="round", facecolor=color, alpha=0.8)
        ax.add_patch(line)
    
    # Duygu Dağılımı Chart
    draw_glass_card(ax, 0.08, 0.24, 0.52, 0.38)
    ax.text(0.11, 0.58, 'Duygu Dagilimi', fontsize=13, color='white', 
            fontweight='bold')
    
    # Bar chart
    moods_data = [
        ('Normal', 0.45, COLORS['normal']),
        ('Stres', 0.25, COLORS['stres']),
        ('Anksiyete', 0.15, COLORS['anksiyete']),
        ('Depresyon', 0.10, COLORS['depresyon']),
        ('Bipolar', 0.05, COLORS['bipolar']),
    ]
    
    for i, (label, value, color) in enumerate(moods_data):
        x = 0.14 + i * 0.09
        bar_height = value * 0.24
        
        bar = FancyBboxPatch((x, 0.28), 0.07, bar_height,
                             boxstyle="round,pad=0.002",
                             facecolor=color, alpha=0.8)
        ax.add_patch(bar)
        
        # Yüzde değeri
        ax.text(x + 0.035, 0.28 + bar_height + 0.015, f'%{int(value*100)}', 
                fontsize=9, color='white', ha='center', fontweight='bold')
        
        # Label (rotated)
        ax.text(x + 0.035, 0.26, label, fontsize=7, color='white', 
                ha='center', alpha=0.8)
    
    # Legend kartı
    draw_glass_card(ax, 0.64, 0.24, 0.30, 0.38)
    ax.text(0.67, 0.58, 'Duygu Siniflari', fontsize=13, color='white', 
            fontweight='bold')
    
    legend_items = [
        ('Normal', 'Dengeli duygusal durum', COLORS['normal']),
        ('Stres', 'Stres ve tukenmislik', COLORS['stres']),
        ('Anksiyete', 'Kaygi ve endise', COLORS['anksiyete']),
        ('Depresyon', 'Depresif duygu durumu', COLORS['depresyon']),
        ('Bipolar', 'Duygudurumu dalgalanmasi', COLORS['bipolar']),
    ]
    
    for i, (name, desc, color) in enumerate(legend_items):
        y = 0.52 - i * 0.055
        
        # Renk göstergesi
        indicator = Circle((0.69, y), 0.012, facecolor=color, alpha=0.9)
        ax.add_patch(indicator)
        
        ax.text(0.72, y + 0.005, name, fontsize=9, color='white', 
                fontweight='bold', va='center')
        ax.text(0.72, y - 0.015, desc, fontsize=7, color='white', 
                alpha=0.6, va='center')
    
    # Haftalık Trend
    draw_glass_card(ax, 0.08, 0.03, 0.86, 0.18)
    ax.text(0.11, 0.18, 'Haftalik Duygu Trendi', fontsize=13, color='white', 
            fontweight='bold')
    
    # Line chart
    days = ['Pzt', 'Sal', 'Car', 'Per', 'Cum', 'Cmt', 'Paz']
    values = [0.7, 0.5, 0.6, 0.4, 0.8, 0.9, 0.75]
    
    # Arka plan çizgileri
    for y_val in [0.06, 0.09, 0.12, 0.15]:
        ax.plot([0.15, 0.88], [y_val, y_val], color='white', 
               linewidth=0.3, alpha=0.2)
    
    # Data points ve çizgi
    x_positions = []
    y_positions = []
    
    for i in range(len(days)):
        x = 0.18 + i * 0.10
        y = 0.06 + values[i] * 0.09
        x_positions.append(x)
        y_positions.append(y)
        
        # Gün etiketi
        ax.text(x, 0.045, days[i], fontsize=8, color='white', 
                alpha=0.7, ha='center')
        
        # Data point
        circle = Circle((x, y), 0.008, facecolor=COLORS['primary'], 
                        edgecolor='white', linewidth=1.5)
        ax.add_patch(circle)
    
    # Çizgi
    ax.plot(x_positions, y_positions, color=COLORS['primary'], 
           linewidth=2.5, alpha=0.8)
    
    # Y-axis labels
    ax.text(0.12, 0.15, 'Iyi', fontsize=7, color='white', alpha=0.6)
    ax.text(0.12, 0.09, 'Orta', fontsize=7, color='white', alpha=0.6)
    ax.text(0.12, 0.06, 'Kotu', fontsize=7, color='white', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig('outputs/ui_mockups/analytics_page_professional.png', dpi=200, 
                facecolor=fig.get_facecolor(), bbox_inches='tight')
    plt.close()
    print("  [OK] Analiz Sayfasi - analytics_page_professional.png")

def create_system_architecture_v2():
    """Sistem Mimarisi Diyagramı"""
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    ax.set_facecolor(COLORS['bg'])
    fig.patch.set_facecolor(COLORS['bg'])
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    
    # Başlık
    ax.text(0.5, 0.95, 'MindFlow Sistem Mimarisi', fontsize=18, color='white', 
            fontweight='bold', ha='center')
    
    # ========== USER LAYER ==========
    user_box = FancyBboxPatch((0.35, 0.82), 0.30, 0.08,
                              boxstyle="round,pad=0.008",
                              facecolor=COLORS['info'], alpha=0.25,
                              edgecolor=COLORS['info'], linewidth=2)
    ax.add_patch(user_box)
    ax.text(0.50, 0.87, 'KULLANICI', fontsize=12, color='white', 
            fontweight='bold', ha='center')
    ax.text(0.50, 0.84, 'Web Tarayici (Chrome, Firefox, Safari)', 
            fontsize=9, color='white', alpha=0.8, ha='center')
    
    # Ok
    ax.annotate('', xy=(0.50, 0.74), xytext=(0.50, 0.82),
                arrowprops=dict(arrowstyle='-|>', color='white', lw=2))
    ax.text(0.52, 0.78, 'HTTP/HTTPS', fontsize=8, color='white', alpha=0.6)
    
    # ========== FRONTEND LAYER ==========
    frontend_box = FancyBboxPatch((0.15, 0.58), 0.70, 0.14,
                                  boxstyle="round,pad=0.008",
                                  facecolor=COLORS['primary'], alpha=0.2,
                                  edgecolor=COLORS['primary'], linewidth=2)
    ax.add_patch(frontend_box)
    ax.text(0.50, 0.70, 'FRONTEND KATMANI', fontsize=12, color='white', 
            fontweight='bold', ha='center')
    
    # Frontend bileşenleri
    fe_components = [
        ('HTML5/CSS3', 'Sayfa yapisi\nve stillendirme'),
        ('JavaScript', 'Dinamik\netkile simler'),
        ('Chart.js', 'Grafik\ngoruntuleme'),
        ('Bootstrap 5', 'Responsive\ntasarim'),
    ]
    
    for i, (name, desc) in enumerate(fe_components):
        x = 0.20 + i * 0.17
        comp_box = FancyBboxPatch((x, 0.59), 0.14, 0.08,
                                  boxstyle="round,pad=0.004",
                                  facecolor='white', alpha=0.15)
        ax.add_patch(comp_box)
        ax.text(x + 0.07, 0.655, name, fontsize=8, color='white', 
               fontweight='bold', ha='center')
        ax.text(x + 0.07, 0.61, desc, fontsize=6, color='white', 
               alpha=0.7, ha='center')
    
    # Ok
    ax.annotate('', xy=(0.50, 0.48), xytext=(0.50, 0.58),
                arrowprops=dict(arrowstyle='-|>', color='white', lw=2))
    ax.text(0.52, 0.53, 'REST API', fontsize=8, color='white', alpha=0.6)
    
    # ========== BACKEND LAYER ==========
    backend_box = FancyBboxPatch((0.10, 0.28), 0.80, 0.18,
                                 boxstyle="round,pad=0.008",
                                 facecolor=COLORS['secondary'], alpha=0.2,
                                 edgecolor=COLORS['secondary'], linewidth=2)
    ax.add_patch(backend_box)
    ax.text(0.50, 0.44, 'BACKEND KATMANI (Django 4.2)', fontsize=12, color='white', 
            fontweight='bold', ha='center')
    
    # Backend bileşenleri
    be_components = [
        ('Views', 'HTTP istekleri\nisleyici'),
        ('NLP Service', 'Duygu analizi\nservisi'),
        ('Models', 'Veri modelleri\nve ORM'),
        ('URLs', 'URL yonlendirme\nve routing'),
    ]
    
    for i, (name, desc) in enumerate(be_components):
        x = 0.15 + i * 0.18
        comp_box = FancyBboxPatch((x, 0.30), 0.15, 0.10,
                                  boxstyle="round,pad=0.004",
                                  facecolor='white', alpha=0.15)
        ax.add_patch(comp_box)
        ax.text(x + 0.075, 0.375, name, fontsize=9, color='white', 
               fontweight='bold', ha='center')
        ax.text(x + 0.075, 0.33, desc, fontsize=6, color='white', 
               alpha=0.7, ha='center')
    
    # Oklar (Database ve NLP)
    ax.annotate('', xy=(0.30, 0.18), xytext=(0.30, 0.28),
                arrowprops=dict(arrowstyle='-|>', color='white', lw=2))
    ax.annotate('', xy=(0.70, 0.18), xytext=(0.70, 0.28),
                arrowprops=dict(arrowstyle='-|>', color='white', lw=2))
    
    # ========== DATA LAYER ==========
    # Database
    db_box = FancyBboxPatch((0.12, 0.04), 0.30, 0.12,
                            boxstyle="round,pad=0.008",
                            facecolor=COLORS['success'], alpha=0.2,
                            edgecolor=COLORS['success'], linewidth=2)
    ax.add_patch(db_box)
    ax.text(0.27, 0.13, 'VERITABANI', fontsize=11, color='white', 
            fontweight='bold', ha='center')
    ax.text(0.27, 0.095, 'SQLite3', fontsize=9, color='white', 
            alpha=0.8, ha='center')
    ax.text(0.27, 0.06, 'Kullanici gunlukleri, analiz sonuclari', 
            fontsize=7, color='white', alpha=0.6, ha='center')
    
    # NLP Model
    nlp_box = FancyBboxPatch((0.52, 0.04), 0.36, 0.12,
                             boxstyle="round,pad=0.008",
                             facecolor=COLORS['warning'], alpha=0.2,
                             edgecolor=COLORS['warning'], linewidth=2)
    ax.add_patch(nlp_box)
    ax.text(0.70, 0.13, 'NLP MODELI', fontsize=11, color='white', 
            fontweight='bold', ha='center')
    ax.text(0.70, 0.095, 'DistilBERT-Turkish (Fine-tuned)', fontsize=9, 
            color='white', alpha=0.8, ha='center')
    ax.text(0.70, 0.06, '5 Sinif Mood + 3 Sinif Severity', 
            fontsize=7, color='white', alpha=0.6, ha='center')
    
    plt.tight_layout()
    plt.savefig('outputs/ui_mockups/system_architecture.png', dpi=200, 
                facecolor=fig.get_facecolor(), bbox_inches='tight')
    plt.close()
    print("  [OK] Sistem Mimarisi - system_architecture.png")

def create_nlp_pipeline_v2():
    """NLP Pipeline Diyagramı"""
    fig, ax = plt.subplots(1, 1, figsize=(16, 8))
    ax.set_facecolor(COLORS['bg'])
    fig.patch.set_facecolor(COLORS['bg'])
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    
    # Başlık
    ax.text(0.5, 0.92, 'NLP Duygu Analizi Pipeline', fontsize=18, color='white', 
            fontweight='bold', ha='center')
    
    # Pipeline aşamaları
    stages = [
        ('1', 'METIN GIRISI', 
         '"Bugun cok stresli\nbir gun gecirdim,\nsanki her sey\nust uste geldi..."', 
         COLORS['info']),
        ('2', 'TOKENIZASYON', 
         'Token ID\'lerine\ncevirme:\n[101, 2045, 3402,\n1478, 5673, ...]', 
         COLORS['primary']),
        ('3', 'DISTILBERT', 
         'Turkce dil modeli\nile embedding:\n768 boyutlu\nvektor', 
         COLORS['secondary']),
        ('4', 'SINIFLANDIRMA', 
         'Multi-task head:\n- Mood (5 sinif)\n- Severity (3 sinif)', 
         COLORS['warning']),
        ('5', 'SONUC', 
         'Mood: Stres\nGuven: %87\nSiddet: Orta\nOneri: ...', 
         COLORS['success']),
    ]
    
    for i, (num, title, desc, color) in enumerate(stages):
        x = 0.06 + i * 0.185
        
        # Aşama kutusu
        stage_box = FancyBboxPatch((x, 0.35), 0.16, 0.42,
                                   boxstyle="round,pad=0.008",
                                   facecolor=color, alpha=0.15,
                                   edgecolor=color, linewidth=2)
        ax.add_patch(stage_box)
        
        # Numara dairesi
        circle = Circle((x + 0.08, 0.72), 0.03, facecolor=color, alpha=0.6)
        ax.add_patch(circle)
        ax.text(x + 0.08, 0.72, num, fontsize=14, ha='center', va='center',
               color='white', fontweight='bold')
        
        # Başlık
        ax.text(x + 0.08, 0.64, title, fontsize=10, color='white', 
                fontweight='bold', ha='center')
        
        # Açıklama
        lines = desc.split('\n')
        for j, line in enumerate(lines):
            ax.text(x + 0.08, 0.56 - j * 0.045, line, fontsize=8, 
                   color='white', alpha=0.85, ha='center')
        
        # Oklar
        if i < len(stages) - 1:
            ax.annotate('', xy=(x + 0.19, 0.56), xytext=(x + 0.16, 0.56),
                       arrowprops=dict(arrowstyle='-|>', color='white', lw=2))
    
    # Alt bilgi - Model özellikleri
    ax.text(0.5, 0.25, 'Model Teknik Ozellikleri', fontsize=14, color='white', 
            fontweight='bold', ha='center')
    
    specs_box = FancyBboxPatch((0.15, 0.06), 0.70, 0.15,
                               boxstyle="round,pad=0.008",
                               facecolor='white', alpha=0.08,
                               edgecolor='white', linewidth=0.5)
    ax.add_patch(specs_box)
    
    specs = [
        ('Temel Model:', 'dbmdz/distilbert-base-turkish-cased'),
        ('Duygu Siniflari:', 'Normal, Stres, Anksiyete, Depresyon, Bipolar'),
        ('Siddet Seviyeleri:', 'Dusuk, Orta, Yuksek'),
        ('Performans:', 'Mood %85.14 F1  |  Severity %83.33 F1'),
    ]
    
    for i, (key, value) in enumerate(specs):
        y = 0.17 - i * 0.03
        ax.text(0.20, y, key, fontsize=9, color='white', fontweight='bold')
        ax.text(0.38, y, value, fontsize=9, color='white', alpha=0.85)
    
    plt.tight_layout()
    plt.savefig('outputs/ui_mockups/nlp_pipeline.png', dpi=200, 
                facecolor=fig.get_facecolor(), bbox_inches='tight')
    plt.close()
    print("  [OK] NLP Pipeline - nlp_pipeline.png")

def create_user_flow_diagram():
    """Kullanıcı Akış Diyagramı"""
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    ax.set_facecolor(COLORS['bg'])
    fig.patch.set_facecolor(COLORS['bg'])
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    
    # Başlık
    ax.text(0.5, 0.95, 'Kullanici Akis Diyagrami', fontsize=18, color='white', 
            fontweight='bold', ha='center')
    
    # Akış adımları
    steps = [
        (0.15, 0.78, 'Ana Sayfa', 'Kullanici uygulamaya\ngiris yapar', COLORS['info']),
        (0.45, 0.78, 'Gunluk Yazma', 'Duygularini ve\ndeneyimlerini yazar', COLORS['primary']),
        (0.75, 0.78, 'Mood Secimi', 'Ruh halini\nsecer (istege bagli)', COLORS['secondary']),
        (0.75, 0.50, 'NLP Analizi', 'AI metin analizi\nve siniflandirma', COLORS['warning']),
        (0.45, 0.50, 'Sonuc Gosterimi', 'Duygu, guven skoru\nve oneriler', COLORS['danger']),
        (0.15, 0.50, 'Veri Kaydi', 'Veritabanina\nkayit', COLORS['success']),
        (0.15, 0.22, 'Analiz Paneli', 'Gecmis veriler\nve trendler', COLORS['info']),
        (0.45, 0.22, 'Raporlar', 'Haftalik/Aylik\nozet raporlari', COLORS['primary']),
        (0.75, 0.22, 'Kaynaklar', 'Mental saglik\ndestek kaynaklari', COLORS['secondary']),
    ]
    
    for x, y, title, desc, color in steps:
        # Kutu
        box = FancyBboxPatch((x - 0.11, y - 0.08), 0.22, 0.14,
                             boxstyle="round,pad=0.008",
                             facecolor=color, alpha=0.2,
                             edgecolor=color, linewidth=2)
        ax.add_patch(box)
        
        ax.text(x, y + 0.02, title, fontsize=11, color='white', 
               fontweight='bold', ha='center')
        ax.text(x, y - 0.03, desc, fontsize=8, color='white', 
               alpha=0.8, ha='center')
    
    # Oklar - Yatay
    arrows_h = [
        (0.27, 0.78, 0.33, 0.78),
        (0.57, 0.78, 0.63, 0.78),
        (0.63, 0.50, 0.57, 0.50),
        (0.33, 0.50, 0.27, 0.50),
        (0.27, 0.22, 0.33, 0.22),
        (0.57, 0.22, 0.63, 0.22),
    ]
    
    for x1, y1, x2, y2 in arrows_h:
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                   arrowprops=dict(arrowstyle='-|>', color='white', lw=1.5))
    
    # Oklar - Dikey
    arrows_v = [
        (0.75, 0.70, 0.75, 0.58),
        (0.15, 0.42, 0.15, 0.30),
    ]
    
    for x1, y1, x2, y2 in arrows_v:
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                   arrowprops=dict(arrowstyle='-|>', color='white', lw=1.5))
    
    # Legend
    ax.text(0.5, 0.08, 'Akis Yonu:', fontsize=10, color='white', 
           fontweight='bold', ha='center')
    ax.annotate('', xy=(0.65, 0.08), xytext=(0.55, 0.08),
               arrowprops=dict(arrowstyle='-|>', color='white', lw=2))
    
    plt.tight_layout()
    plt.savefig('outputs/ui_mockups/user_flow_diagram.png', dpi=200, 
                facecolor=fig.get_facecolor(), bbox_inches='tight')
    plt.close()
    print("  [OK] Kullanici Akisi - user_flow_diagram.png")

def main():
    """Ana fonksiyon"""
    os.makedirs('outputs/ui_mockups', exist_ok=True)
    
    print("=" * 55)
    print("  MindFlow Profesyonel UI Gorsel Olusturucu")
    print("=" * 55)
    print()
    print("Gorseller olusturuluyor...")
    print()
    
    create_home_page_v2()
    create_journal_page_v2()
    create_analytics_page_v2()
    create_system_architecture_v2()
    create_nlp_pipeline_v2()
    create_user_flow_diagram()
    
    print()
    print("=" * 55)
    print("  TAMAMLANDI!")
    print("=" * 55)
    print()
    print("Tum gorseller 'outputs/ui_mockups/' klasorune kaydedildi.")
    print()
    print("Olusturulan dosyalar:")
    print("  - home_page_professional.png")
    print("  - journal_page_professional.png")
    print("  - analytics_page_professional.png")
    print("  - system_architecture.png")
    print("  - nlp_pipeline.png")
    print("  - user_flow_diagram.png")
    print()
    print("Bu gorseller akademik raporunuzda kullanilabilir.")

if __name__ == "__main__":
    main()
