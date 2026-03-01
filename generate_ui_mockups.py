"""
MindFlow Kullanıcı Arayüzü Mockup Görselleri Oluşturucu
Akademik rapor için profesyonel UI görselleri
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Circle, Arrow
import numpy as np
import os

# Türkçe karakter desteği
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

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
    'glass': '#ffffff',
    'bg_gradient_start': '#0f0c29',
    'bg_gradient_end': '#302b63',
    'normal': '#4ade80',
    'stres': '#fbbf24',
    'anksiyete': '#f97316',
    'depresyon': '#f87171',
    'bipolar': '#a855f7'
}

def create_gradient_background(ax, fig):
    """Gradient arka plan oluştur"""
    gradient = np.linspace(0, 1, 256).reshape(1, -1)
    gradient = np.vstack((gradient, gradient))
    
    ax.imshow(gradient, aspect='auto', cmap=plt.cm.Blues_r,
              extent=[0, 1, 0, 1], alpha=0.3)
    ax.set_facecolor('#1a1a2e')
    fig.patch.set_facecolor('#0f0c29')

def draw_glass_card(ax, x, y, width, height, alpha=0.15):
    """Glass morphism kartı çiz"""
    card = FancyBboxPatch((x, y), width, height,
                          boxstyle="round,pad=0.02,rounding_size=0.03",
                          facecolor='white', alpha=alpha,
                          edgecolor='white', linewidth=1)
    ax.add_patch(card)
    return card

def draw_button(ax, x, y, width, height, text, color='primary', icon=None):
    """Buton çiz"""
    btn = FancyBboxPatch((x, y), width, height,
                         boxstyle="round,pad=0.01,rounding_size=0.02",
                         facecolor=COLORS[color], alpha=0.9,
                         edgecolor='white', linewidth=0.5)
    ax.add_patch(btn)
    ax.text(x + width/2, y + height/2, text, ha='center', va='center',
            fontsize=9, color='white', fontweight='bold')

def create_home_page_mockup():
    """Ana Sayfa Mockup'ı"""
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    create_gradient_background(ax, fig)
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    
    # Header/Navigation
    header = FancyBboxPatch((0.02, 0.92), 0.96, 0.06,
                            boxstyle="round,pad=0.01",
                            facecolor='white', alpha=0.1,
                            edgecolor='white', linewidth=0.5)
    ax.add_patch(header)
    
    # Logo
    ax.text(0.06, 0.95, '🧠 MindFlow', fontsize=16, color='white', 
            fontweight='bold', va='center')
    
    # Nav links
    nav_items = ['Ana Sayfa', 'Günlük', 'Analiz', 'Kaynaklar']
    for i, item in enumerate(nav_items):
        ax.text(0.55 + i*0.1, 0.95, item, fontsize=9, color='white', 
                alpha=0.8, va='center')
    
    # Hero Section
    ax.text(0.08, 0.78, 'Duygularını Anla,', fontsize=28, color='white', 
            fontweight='bold')
    ax.text(0.08, 0.70, 'Kendini Keşfet', fontsize=28, color='#a78bfa', 
            fontweight='bold')
    
    ax.text(0.08, 0.60, 'MindFlow ile günlük duygularını kaydet,', 
            fontsize=11, color='white', alpha=0.8)
    ax.text(0.08, 0.56, 'yapay zeka destekli analizlerle ruh sağlığını takip et.', 
            fontsize=11, color='white', alpha=0.8)
    
    # Buttons
    draw_button(ax, 0.08, 0.46, 0.14, 0.05, '📝 Günlük Yaz', 'primary')
    draw_button(ax, 0.24, 0.46, 0.14, 0.05, '📊 Analizleri Gör', 'secondary')
    
    # Hero Visual - Mood Circle
    circle_center = (0.72, 0.65)
    
    # Outer rings
    for i, (r, alpha) in enumerate([(0.18, 0.1), (0.14, 0.15), (0.10, 0.2)]):
        circle = Circle(circle_center, r, facecolor=COLORS['primary'], 
                       alpha=alpha, edgecolor='white', linewidth=0.5)
        ax.add_patch(circle)
    
    # Center brain icon
    ax.text(circle_center[0], circle_center[1], '🧠', fontsize=40, 
            ha='center', va='center')
    
    # Floating emojis
    emojis = ['😊', '😌', '🥰', '💪', '✨', '🌟']
    positions = [(0.58, 0.75), (0.62, 0.58), (0.78, 0.80), 
                 (0.85, 0.65), (0.80, 0.50), (0.60, 0.70)]
    for emoji, pos in zip(emojis, positions):
        ax.text(pos[0], pos[1], emoji, fontsize=18, ha='center', va='center')
    
    # Features Section
    ax.text(0.5, 0.35, 'Neden MindFlow?', fontsize=18, color='white', 
            fontweight='bold', ha='center')
    ax.text(0.5, 0.31, 'Ruh sağlığınızı takip etmenin en akıllı yolu', 
            fontsize=10, color='white', alpha=0.7, ha='center')
    
    # Feature cards
    features = [
        ('🤖', 'Yapay Zeka Analizi', 'Türkçe NLP modeli'),
        ('📈', 'Detaylı Raporlar', 'Haftalık/Aylık takip'),
        ('🔒', 'Gizlilik Öncelikli', 'Şifreli veri saklama'),
        ('💡', 'Kişisel Öneriler', 'AI destekli tavsiyeler'),
        ('📅', 'Geçmiş Takibi', 'Kolay erişim'),
        ('🤝', 'Profesyonel Destek', 'Yardım kaynakları')
    ]
    
    for i, (icon, title, desc) in enumerate(features):
        row = i // 3
        col = i % 3
        x = 0.08 + col * 0.31
        y = 0.12 - row * 0.12
        
        draw_glass_card(ax, x, y, 0.28, 0.10)
        ax.text(x + 0.14, y + 0.075, icon, fontsize=20, ha='center', va='center')
        ax.text(x + 0.14, y + 0.04, title, fontsize=9, color='white', 
                fontweight='bold', ha='center')
        ax.text(x + 0.14, y + 0.02, desc, fontsize=7, color='white', 
                alpha=0.7, ha='center')
    
    plt.tight_layout()
    plt.savefig('outputs/ui_mockups/01_home_page.png', dpi=150, 
                facecolor=fig.get_facecolor(), bbox_inches='tight')
    plt.close()
    print("✅ Ana Sayfa mockup oluşturuldu")

def create_journal_page_mockup():
    """Günlük Yazma Sayfası Mockup'ı"""
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    create_gradient_background(ax, fig)
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    
    # Header
    header = FancyBboxPatch((0.02, 0.92), 0.96, 0.06,
                            boxstyle="round,pad=0.01",
                            facecolor='white', alpha=0.1,
                            edgecolor='white', linewidth=0.5)
    ax.add_patch(header)
    ax.text(0.06, 0.95, '🧠 MindFlow', fontsize=16, color='white', 
            fontweight='bold', va='center')
    
    # Page Title
    ax.text(0.5, 0.85, '📖 Günlük Yaz', fontsize=22, color='white', 
            fontweight='bold', ha='center')
    ax.text(0.5, 0.81, 'Duygularınızı yazın, yapay zeka ile analiz edin', 
            fontsize=11, color='white', alpha=0.7, ha='center')
    
    # Main Form Card
    draw_glass_card(ax, 0.1, 0.25, 0.5, 0.52)
    
    # Date field
    ax.text(0.13, 0.72, '📅 Tarih', fontsize=10, color='white', fontweight='bold')
    date_field = FancyBboxPatch((0.13, 0.66), 0.2, 0.04,
                                boxstyle="round,pad=0.005",
                                facecolor='white', alpha=0.1,
                                edgecolor='white', linewidth=0.5)
    ax.add_patch(date_field)
    ax.text(0.15, 0.68, '05/01/2026', fontsize=9, color='white', alpha=0.8)
    
    # Text area
    ax.text(0.13, 0.62, '✏️ Bugün nasıl hissediyorsunuz?', fontsize=10, 
            color='white', fontweight='bold')
    text_area = FancyBboxPatch((0.13, 0.40), 0.44, 0.20,
                               boxstyle="round,pad=0.005",
                               facecolor='white', alpha=0.08,
                               edgecolor='white', linewidth=0.5)
    ax.add_patch(text_area)
    ax.text(0.15, 0.56, 'Bugün kendimi çok yorgun hissediyorum.', 
            fontsize=9, color='white', alpha=0.7)
    ax.text(0.15, 0.52, 'İş stresi beni çok etkiliyor ve sürekli', 
            fontsize=9, color='white', alpha=0.7)
    ax.text(0.15, 0.48, 'endişeli hissediyorum...', 
            fontsize=9, color='white', alpha=0.7)
    
    # Mood selector
    ax.text(0.13, 0.36, '😊 Bugünkü Ruh Haliniz', fontsize=10, 
            color='white', fontweight='bold')
    
    moods = [('😊', 'Çok İyi'), ('🙂', 'İyi'), ('😐', 'Normal'), 
             ('😔', 'Kötü'), ('😢', 'Çok Kötü')]
    for i, (emoji, label) in enumerate(moods):
        x = 0.13 + i * 0.085
        
        # Mood option box
        is_selected = i == 3  # "Kötü" selected
        alpha = 0.3 if is_selected else 0.1
        color = COLORS['primary'] if is_selected else 'white'
        
        mood_box = FancyBboxPatch((x, 0.28), 0.075, 0.06,
                                  boxstyle="round,pad=0.005",
                                  facecolor=color, alpha=alpha,
                                  edgecolor='white', linewidth=1 if is_selected else 0.5)
        ax.add_patch(mood_box)
        ax.text(x + 0.0375, 0.32, emoji, fontsize=16, ha='center', va='center')
        ax.text(x + 0.0375, 0.29, label, fontsize=6, color='white', 
                ha='center', alpha=0.8)
    
    # Submit button
    draw_button(ax, 0.13, 0.26, 0.44, 0.05, '📤 Kaydet ve Analiz Et', 'primary')
    
    # Analysis Result Card
    draw_glass_card(ax, 0.65, 0.25, 0.3, 0.52)
    ax.text(0.8, 0.72, '🔍 Analiz Sonucu', fontsize=12, color='white', 
            fontweight='bold', ha='center')
    
    # Detected mood
    ax.text(0.8, 0.65, 'Tespit Edilen Duygu:', fontsize=9, color='white', 
            alpha=0.7, ha='center')
    
    mood_result = FancyBboxPatch((0.70, 0.54), 0.2, 0.08,
                                 boxstyle="round,pad=0.01",
                                 facecolor=COLORS['anksiyete'], alpha=0.3,
                                 edgecolor=COLORS['anksiyete'], linewidth=2)
    ax.add_patch(mood_result)
    ax.text(0.8, 0.60, '😰', fontsize=24, ha='center', va='center')
    ax.text(0.8, 0.55, 'Anksiyete', fontsize=11, color='white', 
            fontweight='bold', ha='center')
    
    # Confidence
    ax.text(0.8, 0.48, 'Güven Skoru', fontsize=9, color='white', alpha=0.7, ha='center')
    
    # Progress bar
    bar_bg = FancyBboxPatch((0.68, 0.44), 0.24, 0.025,
                            boxstyle="round,pad=0.002",
                            facecolor='white', alpha=0.1)
    ax.add_patch(bar_bg)
    bar_fill = FancyBboxPatch((0.68, 0.44), 0.24 * 0.87, 0.025,
                              boxstyle="round,pad=0.002",
                              facecolor=COLORS['anksiyete'], alpha=0.8)
    ax.add_patch(bar_fill)
    ax.text(0.93, 0.452, '87%', fontsize=8, color='white', fontweight='bold')
    
    # Severity
    ax.text(0.8, 0.40, 'Şiddet Seviyesi:', fontsize=9, color='white', 
            alpha=0.7, ha='center')
    severity_badge = FancyBboxPatch((0.72, 0.35), 0.16, 0.04,
                                    boxstyle="round,pad=0.005",
                                    facecolor=COLORS['warning'], alpha=0.3,
                                    edgecolor=COLORS['warning'], linewidth=1)
    ax.add_patch(severity_badge)
    ax.text(0.8, 0.37, '⚠️ Orta', fontsize=10, color='white', 
            fontweight='bold', ha='center')
    
    # Recommendation
    ax.text(0.68, 0.31, '💡 Öneri:', fontsize=9, color='white', fontweight='bold')
    ax.text(0.68, 0.28, 'Derin nefes egzersizleri ve', fontsize=8, 
            color='white', alpha=0.8)
    ax.text(0.68, 0.26, 'kısa yürüyüşler yapmanızı', fontsize=8, 
            color='white', alpha=0.8)
    ax.text(0.68, 0.24, 'öneriyoruz.', fontsize=8, color='white', alpha=0.8)
    
    # Recent entries section
    ax.text(0.1, 0.20, '📚 Son Günlükleriniz', fontsize=12, color='white', 
            fontweight='bold')
    
    entries = [
        ('04/01/2026', 'Bugün güzel bir gün geçirdim...', '😊 Normal', '#4ade80'),
        ('03/01/2026', 'Çok stresli bir toplantı vardı...', '😰 Stres', '#fbbf24'),
        ('02/01/2026', 'Ailemle vakit geçirdim...', '😊 Normal', '#4ade80'),
    ]
    
    for i, (date, preview, mood, color) in enumerate(entries):
        y = 0.14 - i * 0.045
        draw_glass_card(ax, 0.1, y, 0.85, 0.04)
        ax.text(0.12, y + 0.02, date, fontsize=8, color='white', fontweight='bold')
        ax.text(0.22, y + 0.02, preview, fontsize=8, color='white', alpha=0.7)
        ax.text(0.88, y + 0.02, mood, fontsize=8, color=color, ha='right')
    
    plt.tight_layout()
    plt.savefig('outputs/ui_mockups/02_journal_page.png', dpi=150, 
                facecolor=fig.get_facecolor(), bbox_inches='tight')
    plt.close()
    print("✅ Günlük Sayfası mockup oluşturuldu")

def create_analytics_page_mockup():
    """Analiz Sayfası Mockup'ı"""
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    create_gradient_background(ax, fig)
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    
    # Header
    header = FancyBboxPatch((0.02, 0.92), 0.96, 0.06,
                            boxstyle="round,pad=0.01",
                            facecolor='white', alpha=0.1,
                            edgecolor='white', linewidth=0.5)
    ax.add_patch(header)
    ax.text(0.06, 0.95, '🧠 MindFlow', fontsize=16, color='white', 
            fontweight='bold', va='center')
    
    # Page Title
    ax.text(0.5, 0.85, '📊 Duygusal Analiz', fontsize=22, color='white', 
            fontweight='bold', ha='center')
    ax.text(0.5, 0.81, 'Son 30 günlük ruh sağlığı özeti', 
            fontsize=11, color='white', alpha=0.7, ha='center')
    
    # Stats Cards
    stats = [
        ('24', 'Toplam Günlük', '📝'),
        ('30', 'Gün Aralığı', '📅'),
        ('Normal', 'Baskın Duygu', '😊'),
    ]
    
    for i, (value, label, icon) in enumerate(stats):
        x = 0.1 + i * 0.28
        draw_glass_card(ax, x, 0.68, 0.24, 0.10)
        ax.text(x + 0.12, 0.745, icon, fontsize=20, ha='center', va='center')
        ax.text(x + 0.12, 0.71, value, fontsize=18, color='white', 
                fontweight='bold', ha='center')
        ax.text(x + 0.12, 0.69, label, fontsize=9, color='white', 
                alpha=0.7, ha='center')
    
    # Mood Distribution Chart
    draw_glass_card(ax, 0.1, 0.28, 0.52, 0.36)
    ax.text(0.13, 0.60, '📊 Duygu Dağılımı', fontsize=12, color='white', 
            fontweight='bold')
    
    # Bar chart
    moods_data = [
        ('Normal', 0.45, COLORS['normal']),
        ('Stres', 0.25, COLORS['stres']),
        ('Anksiyete', 0.15, COLORS['anksiyete']),
        ('Depresyon', 0.10, COLORS['depresyon']),
        ('Bipolar', 0.05, COLORS['bipolar']),
    ]
    
    bar_width = 0.08
    for i, (label, value, color) in enumerate(moods_data):
        x = 0.16 + i * 0.09
        bar_height = value * 0.25
        
        bar = FancyBboxPatch((x, 0.32), bar_width, bar_height,
                             boxstyle="round,pad=0.002",
                             facecolor=color, alpha=0.8)
        ax.add_patch(bar)
        
        ax.text(x + bar_width/2, 0.32 + bar_height + 0.01, f'{int(value*100)}%', 
                fontsize=8, color='white', ha='center', fontweight='bold')
        ax.text(x + bar_width/2, 0.30, label, fontsize=7, color='white', 
                ha='center', alpha=0.8, rotation=45)
    
    # Mood Legend Card
    draw_glass_card(ax, 0.65, 0.28, 0.3, 0.36)
    ax.text(0.68, 0.60, 'ℹ️ Duygu Sınıfları', fontsize=12, color='white', 
            fontweight='bold')
    
    legend_items = [
        ('Normal', 'Dengeli duygusal durum', COLORS['normal']),
        ('Stres', 'Stres ve tükenmişlik', COLORS['stres']),
        ('Anksiyete', 'Kaygı ve endişe', COLORS['anksiyete']),
        ('Depresyon', 'Depresif duygu durumu', COLORS['depresyon']),
        ('Bipolar', 'Duygudurum dalgalanması', COLORS['bipolar']),
    ]
    
    for i, (name, desc, color) in enumerate(legend_items):
        y = 0.54 - i * 0.05
        
        # Color indicator
        indicator = Circle((0.70, y + 0.01), 0.012, facecolor=color, alpha=0.8)
        ax.add_patch(indicator)
        
        ax.text(0.73, y + 0.01, name, fontsize=9, color='white', 
                fontweight='bold', va='center')
        ax.text(0.73, y - 0.015, desc, fontsize=7, color='white', 
                alpha=0.6, va='center')
    
    # Weekly Trend Chart
    draw_glass_card(ax, 0.1, 0.03, 0.85, 0.22)
    ax.text(0.13, 0.21, '📈 Haftalık Duygu Trendi', fontsize=12, color='white', 
            fontweight='bold')
    
    # Line chart simulation
    days = ['Pzt', 'Sal', 'Çar', 'Per', 'Cum', 'Cmt', 'Paz']
    values = [0.7, 0.5, 0.6, 0.4, 0.8, 0.9, 0.75]
    
    for i in range(len(days)):
        x = 0.18 + i * 0.1
        ax.text(x, 0.05, days[i], fontsize=8, color='white', 
                alpha=0.7, ha='center')
        
        # Data point
        y = 0.08 + values[i] * 0.1
        circle = Circle((x, y), 0.008, facecolor=COLORS['primary'], 
                        edgecolor='white', linewidth=1)
        ax.add_patch(circle)
        
        # Connect lines
        if i > 0:
            prev_x = 0.18 + (i-1) * 0.1
            prev_y = 0.08 + values[i-1] * 0.1
            ax.plot([prev_x, x], [prev_y, y], color=COLORS['primary'], 
                   linewidth=2, alpha=0.8)
    
    # Y-axis labels
    ax.text(0.12, 0.18, 'İyi', fontsize=7, color='white', alpha=0.6)
    ax.text(0.12, 0.10, 'Orta', fontsize=7, color='white', alpha=0.6)
    ax.text(0.12, 0.06, 'Kötü', fontsize=7, color='white', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig('outputs/ui_mockups/03_analytics_page.png', dpi=150, 
                facecolor=fig.get_facecolor(), bbox_inches='tight')
    plt.close()
    print("✅ Analiz Sayfası mockup oluşturuldu")

def create_system_architecture_diagram():
    """Sistem Mimarisi Diyagramı"""
    fig, ax = plt.subplots(1, 1, figsize=(16, 10))
    ax.set_facecolor('#0f0c29')
    fig.patch.set_facecolor('#0f0c29')
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    
    # Title
    ax.text(0.5, 0.95, 'MindFlow Sistem Mimarisi', fontsize=22, color='white', 
            fontweight='bold', ha='center')
    
    # User Layer
    user_box = FancyBboxPatch((0.4, 0.80), 0.2, 0.08,
                              boxstyle="round,pad=0.01",
                              facecolor=COLORS['info'], alpha=0.3,
                              edgecolor=COLORS['info'], linewidth=2)
    ax.add_patch(user_box)
    ax.text(0.5, 0.85, '👤 Kullanıcı', fontsize=12, color='white', 
            fontweight='bold', ha='center')
    ax.text(0.5, 0.82, 'Web Tarayıcı', fontsize=9, color='white', 
            alpha=0.7, ha='center')
    
    # Arrow
    ax.annotate('', xy=(0.5, 0.72), xytext=(0.5, 0.80),
                arrowprops=dict(arrowstyle='->', color='white', lw=2))
    
    # Frontend Layer
    frontend_box = FancyBboxPatch((0.25, 0.58), 0.5, 0.12,
                                  boxstyle="round,pad=0.01",
                                  facecolor=COLORS['primary'], alpha=0.2,
                                  edgecolor=COLORS['primary'], linewidth=2)
    ax.add_patch(frontend_box)
    ax.text(0.5, 0.68, '🖥️ Frontend Katmanı', fontsize=12, color='white', 
            fontweight='bold', ha='center')
    
    # Frontend components
    components = ['HTML/CSS', 'JavaScript', 'Bootstrap 5']
    for i, comp in enumerate(components):
        x = 0.32 + i * 0.15
        comp_box = FancyBboxPatch((x, 0.60), 0.12, 0.04,
                                  boxstyle="round,pad=0.005",
                                  facecolor='white', alpha=0.15)
        ax.add_patch(comp_box)
        ax.text(x + 0.06, 0.62, comp, fontsize=8, color='white', ha='center')
    
    # Arrow
    ax.annotate('', xy=(0.5, 0.48), xytext=(0.5, 0.58),
                arrowprops=dict(arrowstyle='->', color='white', lw=2))
    
    # Backend Layer
    backend_box = FancyBboxPatch((0.15, 0.30), 0.7, 0.16,
                                 boxstyle="round,pad=0.01",
                                 facecolor=COLORS['secondary'], alpha=0.2,
                                 edgecolor=COLORS['secondary'], linewidth=2)
    ax.add_patch(backend_box)
    ax.text(0.5, 0.44, '⚙️ Backend Katmanı (Django)', fontsize=12, color='white', 
            fontweight='bold', ha='center')
    
    # Backend components
    backend_comps = [
        ('Views', 'İstek İşleme'),
        ('NLP Service', 'Duygu Analizi'),
        ('Models', 'Veri Modelleri'),
        ('URLs', 'Yönlendirme'),
    ]
    
    for i, (name, desc) in enumerate(backend_comps):
        x = 0.20 + i * 0.16
        comp_box = FancyBboxPatch((x, 0.33), 0.14, 0.08,
                                  boxstyle="round,pad=0.005",
                                  facecolor='white', alpha=0.15)
        ax.add_patch(comp_box)
        ax.text(x + 0.07, 0.39, name, fontsize=9, color='white', 
                fontweight='bold', ha='center')
        ax.text(x + 0.07, 0.35, desc, fontsize=7, color='white', 
                alpha=0.7, ha='center')
    
    # Arrow
    ax.annotate('', xy=(0.35, 0.22), xytext=(0.35, 0.30),
                arrowprops=dict(arrowstyle='->', color='white', lw=2))
    ax.annotate('', xy=(0.65, 0.22), xytext=(0.65, 0.30),
                arrowprops=dict(arrowstyle='->', color='white', lw=2))
    
    # Database
    db_box = FancyBboxPatch((0.18, 0.08), 0.24, 0.12,
                            boxstyle="round,pad=0.01",
                            facecolor=COLORS['success'], alpha=0.2,
                            edgecolor=COLORS['success'], linewidth=2)
    ax.add_patch(db_box)
    ax.text(0.30, 0.16, '🗄️ Veritabanı', fontsize=11, color='white', 
            fontweight='bold', ha='center')
    ax.text(0.30, 0.12, 'SQLite', fontsize=9, color='white', 
            alpha=0.7, ha='center')
    ax.text(0.30, 0.09, 'Kullanıcı Günlükleri', fontsize=8, color='white', 
            alpha=0.6, ha='center')
    
    # NLP Model
    nlp_box = FancyBboxPatch((0.50, 0.08), 0.32, 0.12,
                             boxstyle="round,pad=0.01",
                             facecolor=COLORS['warning'], alpha=0.2,
                             edgecolor=COLORS['warning'], linewidth=2)
    ax.add_patch(nlp_box)
    ax.text(0.66, 0.16, '🤖 NLP Modeli', fontsize=11, color='white', 
            fontweight='bold', ha='center')
    ax.text(0.66, 0.12, 'DistilBERT-Turkish', fontsize=9, color='white', 
            alpha=0.7, ha='center')
    ax.text(0.66, 0.09, '5 Sınıf Duygu + Şiddet', fontsize=8, color='white', 
            alpha=0.6, ha='center')
    
    plt.tight_layout()
    plt.savefig('outputs/ui_mockups/04_system_architecture.png', dpi=150, 
                facecolor=fig.get_facecolor(), bbox_inches='tight')
    plt.close()
    print("✅ Sistem Mimarisi diyagramı oluşturuldu")

def create_nlp_pipeline_diagram():
    """NLP Pipeline Diyagramı"""
    fig, ax = plt.subplots(1, 1, figsize=(16, 8))
    ax.set_facecolor('#0f0c29')
    fig.patch.set_facecolor('#0f0c29')
    
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    
    # Title
    ax.text(0.5, 0.92, 'NLP Duygu Analizi Pipeline', fontsize=22, color='white', 
            fontweight='bold', ha='center')
    
    # Pipeline stages
    stages = [
        ('📝', 'Metin Girişi', '"Bugün çok stresli\nbir gün geçirdim"', COLORS['info']),
        ('🔤', 'Tokenizasyon', 'Token\'lara ayırma\nve ID\'lere çevirme', COLORS['primary']),
        ('🧠', 'DistilBERT', 'Türkçe dil modeli\nile embedding', COLORS['secondary']),
        ('🎯', 'Sınıflandırma', 'Multi-task head\nMood + Severity', COLORS['warning']),
        ('📊', 'Sonuç', 'Stres (87%)\nŞiddet: Orta', COLORS['success']),
    ]
    
    for i, (icon, title, desc, color) in enumerate(stages):
        x = 0.08 + i * 0.18
        
        # Stage box
        stage_box = FancyBboxPatch((x, 0.40), 0.15, 0.35,
                                   boxstyle="round,pad=0.01",
                                   facecolor=color, alpha=0.2,
                                   edgecolor=color, linewidth=2)
        ax.add_patch(stage_box)
        
        # Icon circle
        circle = Circle((x + 0.075, 0.68), 0.04, facecolor=color, alpha=0.5)
        ax.add_patch(circle)
        ax.text(x + 0.075, 0.68, icon, fontsize=24, ha='center', va='center')
        
        # Title
        ax.text(x + 0.075, 0.58, title, fontsize=11, color='white', 
                fontweight='bold', ha='center')
        
        # Description
        lines = desc.split('\n')
        for j, line in enumerate(lines):
            ax.text(x + 0.075, 0.52 - j * 0.04, line, fontsize=9, 
                   color='white', alpha=0.8, ha='center')
        
        # Arrow to next stage
        if i < len(stages) - 1:
            ax.annotate('', xy=(x + 0.18, 0.575), xytext=(x + 0.15, 0.575),
                       arrowprops=dict(arrowstyle='->', color='white', lw=2))
    
    # Model specs
    ax.text(0.5, 0.28, 'Model Özellikleri', fontsize=14, color='white', 
            fontweight='bold', ha='center')
    
    specs = [
        ('Model', 'dbmdz/distilbert-base-turkish-cased'),
        ('Sınıflar', 'Normal, Stres, Anksiyete, Depresyon, Bipolar'),
        ('Şiddet', 'Düşük, Orta, Yüksek'),
        ('Doğruluk', '%85.14 (Mood) / %83.33 (Şiddet)'),
    ]
    
    for i, (key, value) in enumerate(specs):
        y = 0.20 - i * 0.04
        ax.text(0.25, y, f'{key}:', fontsize=10, color='white', 
                fontweight='bold')
        ax.text(0.35, y, value, fontsize=10, color='white', alpha=0.8)
    
    plt.tight_layout()
    plt.savefig('outputs/ui_mockups/05_nlp_pipeline.png', dpi=150, 
                facecolor=fig.get_facecolor(), bbox_inches='tight')
    plt.close()
    print("✅ NLP Pipeline diyagramı oluşturuldu")

def create_mobile_responsive_mockup():
    """Mobil Responsive Görünüm"""
    fig, axes = plt.subplots(1, 3, figsize=(16, 10))
    fig.patch.set_facecolor('#0f0c29')
    
    # Title
    fig.suptitle('MindFlow Responsive Tasarım', fontsize=20, color='white', 
                 fontweight='bold', y=0.98)
    
    devices = [
        ('Mobil (375px)', 0.25),
        ('Tablet (768px)', 0.45),
        ('Masaüstü (1200px)', 0.75),
    ]
    
    for idx, (ax, (device, width_ratio)) in enumerate(zip(axes, devices)):
        ax.set_facecolor('#1a1a2e')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        
        # Device frame
        frame_width = width_ratio
        frame_x = (1 - frame_width) / 2
        
        frame = FancyBboxPatch((frame_x, 0.05), frame_width, 0.85,
                               boxstyle="round,pad=0.02",
                               facecolor='#2d2d44', alpha=0.8,
                               edgecolor='white', linewidth=2)
        ax.add_patch(frame)
        
        # Device label
        ax.text(0.5, 0.94, device, fontsize=11, color='white', 
                fontweight='bold', ha='center')
        
        # Screen content
        screen_x = frame_x + 0.02
        screen_width = frame_width - 0.04
        
        # Header
        header = FancyBboxPatch((screen_x, 0.82), screen_width, 0.06,
                               boxstyle="round,pad=0.005",
                               facecolor=COLORS['primary'], alpha=0.3)
        ax.add_patch(header)
        ax.text(screen_x + screen_width/2, 0.85, '🧠 MindFlow', 
                fontsize=8 + idx, color='white', fontweight='bold', ha='center')
        
        # Content area
        if idx == 0:  # Mobile - stacked
            for i in range(3):
                y = 0.68 - i * 0.22
                card = FancyBboxPatch((screen_x + 0.01, y), screen_width - 0.02, 0.18,
                                     boxstyle="round,pad=0.005",
                                     facecolor='white', alpha=0.1)
                ax.add_patch(card)
                ax.text(screen_x + screen_width/2, y + 0.09, ['📝', '📊', '📚'][i], 
                       fontsize=16, ha='center', va='center')
        
        elif idx == 1:  # Tablet - 2 columns
            for row in range(2):
                for col in range(2):
                    x = screen_x + 0.01 + col * (screen_width/2)
                    y = 0.55 - row * 0.25
                    card = FancyBboxPatch((x, y), screen_width/2 - 0.02, 0.22,
                                         boxstyle="round,pad=0.005",
                                         facecolor='white', alpha=0.1)
                    ax.add_patch(card)
                    icons = ['📝', '📊', '📚', '⚙️']
                    ax.text(x + screen_width/4 - 0.01, y + 0.11, 
                           icons[row*2 + col], fontsize=18, ha='center', va='center')
        
        else:  # Desktop - sidebar layout
            # Sidebar
            sidebar = FancyBboxPatch((screen_x, 0.08), screen_width * 0.25, 0.72,
                                    boxstyle="round,pad=0.005",
                                    facecolor='white', alpha=0.08)
            ax.add_patch(sidebar)
            
            nav_items = ['🏠', '📝', '📊', '📚', '⚙️']
            for i, item in enumerate(nav_items):
                ax.text(screen_x + screen_width * 0.125, 0.72 - i * 0.1, 
                       item, fontsize=14, ha='center', va='center')
            
            # Main content
            main = FancyBboxPatch((screen_x + screen_width * 0.27, 0.08), 
                                 screen_width * 0.71, 0.72,
                                 boxstyle="round,pad=0.005",
                                 facecolor='white', alpha=0.1)
            ax.add_patch(main)
            ax.text(screen_x + screen_width * 0.625, 0.45, 'Ana İçerik', 
                   fontsize=10, color='white', ha='center', va='center')
    
    plt.tight_layout()
    plt.savefig('outputs/ui_mockups/06_responsive_design.png', dpi=150, 
                facecolor=fig.get_facecolor(), bbox_inches='tight')
    plt.close()
    print("✅ Responsive Tasarım mockup oluşturuldu")

def main():
    """Ana fonksiyon"""
    # Çıktı klasörünü oluştur
    os.makedirs('outputs/ui_mockups', exist_ok=True)
    
    print("=" * 50)
    print("MindFlow UI Mockup Oluşturucu")
    print("=" * 50)
    print()
    
    # Tüm mockup'ları oluştur
    create_home_page_mockup()
    create_journal_page_mockup()
    create_analytics_page_mockup()
    create_system_architecture_diagram()
    create_nlp_pipeline_diagram()
    create_mobile_responsive_mockup()
    
    print()
    print("=" * 50)
    print("✅ Tüm görseller outputs/ui_mockups/ klasörüne kaydedildi!")
    print("=" * 50)
    print()
    print("Oluşturulan dosyalar:")
    print("  1. 01_home_page.png - Ana Sayfa")
    print("  2. 02_journal_page.png - Günlük Yazma Sayfası")
    print("  3. 03_analytics_page.png - Analiz Sayfası")
    print("  4. 04_system_architecture.png - Sistem Mimarisi")
    print("  5. 05_nlp_pipeline.png - NLP Pipeline")
    print("  6. 06_responsive_design.png - Responsive Tasarım")

if __name__ == "__main__":
    main()
