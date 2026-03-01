// ===== API Configuration =====
// Django backend - aynı origin üzerindeki API endpoint'leri
const API_BASE_URL = '';  // Aynı sunucu, relative URL kullanıyoruz

// ===== DOM Ready =====
document.addEventListener('DOMContentLoaded', function() {
    initMobileNav();
    initMoodSelector();
    initJournalForm();
    loadRecentEntries();
    
    // Page-specific initializations
    if (document.querySelector('.analytics-container')) {
        loadAnalytics();
    }
});

// ===== Mobile Navigation =====
function initMobileNav() {
    const navToggle = document.getElementById('navToggle');
    const navMenu = document.getElementById('navMenu');
    
    if (navToggle && navMenu) {
        navToggle.addEventListener('click', () => {
            navMenu.classList.toggle('active');
        });
        
        // Close menu on link click
        navMenu.querySelectorAll('.nav-link').forEach(link => {
            link.addEventListener('click', () => navMenu.classList.remove('active'));
        });
    }
}

// ===== Mood Selector =====
function initMoodSelector() {
    const moodOptions = document.querySelectorAll('.mood-option');
    
    moodOptions.forEach(option => {
        option.addEventListener('click', function() {
            moodOptions.forEach(opt => opt.classList.remove('selected'));
            this.classList.add('selected');
        });
    });
}

// ===== Journal Form =====
function initJournalForm() {
    const form = document.getElementById('journal-form');
    
    if (form) {
        form.addEventListener('submit', async function(e) {
            e.preventDefault();
            
            const entryDate = document.getElementById('entry-date').value;
            const entryText = document.getElementById('entry-text').value;
            const selectedMood = document.querySelector('.mood-option.selected');
            
            if (!entryText.trim()) {
                showToast('Lütfen günlük girdinizi yazın.', 'error');
                return;
            }
            
            const submitBtn = form.querySelector('.submit-btn');
            const originalText = submitBtn.innerHTML;
            submitBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Analiz Ediliyor...';
            submitBtn.disabled = true;
            
            try {
                // Django API'ye gönder - analiz + kaydetme tek seferde yapılır
                const entryData = {
                    text: entryText,
                    date: entryDate || new Date().toISOString().split('T')[0]
                };
                
                const result = await saveEntry(entryData);
                showAnalysisResult(result);
                showToast('Girdiniz başarıyla kaydedildi!', 'success');
                
                // Formu temizle
                document.getElementById('entry-text').value = '';
                
                // Reload recent entries
                loadRecentEntries();
                
            } catch (error) {
                console.error('Error:', error);
                showToast('Bir hata oluştu. Backend sunucusu çalışıyor mu?', 'error');
            } finally {
                submitBtn.innerHTML = originalText;
                submitBtn.disabled = false;
            }
        });
    }
}

// ===== API Calls =====
async function analyzeText(text) {
    const response = await fetch(`${API_BASE_URL}/api/analyze/`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: text })
    });
    
    if (!response.ok) throw new Error('Analysis failed');
    return await response.json();
}

async function saveEntry(entryData) {
    const response = await fetch(`${API_BASE_URL}/api/journals/`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(entryData)
    });
    
    if (!response.ok) throw new Error('Save failed');
    return await response.json();
}

async function getEntries() {
    const response = await fetch(`${API_BASE_URL}/api/journals/`);
    if (!response.ok) throw new Error('Fetch failed');
    return await response.json();
}

async function getSummary() {
    const response = await fetch(`${API_BASE_URL}/api/summary/`);
    if (!response.ok) throw new Error('Summary fetch failed');
    return await response.json();
}

// ===== Show Analysis Result =====
function showAnalysisResult(result) {
    let resultContainer = document.getElementById('analysis-result');
    
    if (!resultContainer) {
        resultContainer = document.createElement('div');
        resultContainer.id = 'analysis-result';
        resultContainer.className = 'analysis-result';
        const form = document.getElementById('journal-form');
        if (form) form.appendChild(resultContainer);
    }
    
    // Görünür yap
    resultContainer.style.display = 'block';
    
    const moodEmojis = {
        'depresyon': '😢',
        'anksiyete': '😰',
        'stres': '😫',
        'bipolar': '🎭',
        'normal': '😊'
    };
    
    const moodLabels = {
        'depresyon': 'Depresyon',
        'anksiyete': 'Anksiyete',
        'stres': 'Stres',
        'bipolar': 'Bipolar',
        'normal': 'Normal'
    };
    
    // Django API 'predicted_class_label' döndürür, uyumluluk sağla
    const label = result.predicted_class_label || result.label;
    const probabilities = result.probabilities || {};
    
    const iconClass = label === 'normal' ? 'positive' : 
                      label === 'stres' ? 'negative' : 'neutral';
    
    let probBarsHTML = '';
    if (probabilities && Object.keys(probabilities).length > 0) {
        const sortedProbs = Object.entries(probabilities)
            .sort((a, b) => b[1] - a[1]);
        
        for (const [probLabel, prob] of sortedProbs) {
            // Django NLP servisi zaten yüzde olarak döndürüyor (0-100)
            const percentage = typeof prob === 'number' && prob <= 1 ? (prob * 100).toFixed(1) : prob.toFixed(1);
            probBarsHTML += `
                <div class="prob-item">
                    <span class="prob-label">${moodLabels[probLabel] || probLabel}</span>
                    <div class="prob-bar">
                        <div class="prob-fill ${probLabel}" style="width: ${percentage}%"></div>
                    </div>
                    <span class="prob-value">${percentage}%</span>
                </div>
            `;
        }
    }
    
    resultContainer.innerHTML = `
        <div class="result-header">
            <div class="result-icon ${iconClass}">
                ${moodEmojis[label] || '🧠'}
            </div>
            <div class="result-title">
                <h3>Duygu Analizi Sonucu</h3>
                <p>Yapay zeka tahmine göre: <strong>${moodLabels[label] || label}</strong></p>
            </div>
        </div>
        <div class="probability-bars">
            ${probBarsHTML}
        </div>
    `;
    
    resultContainer.scrollIntoView({ behavior: 'smooth', block: 'center' });
}

// ===== Load Recent Entries =====
async function loadRecentEntries() {
    const entriesContainer = document.getElementById('entries-list');
    if (!entriesContainer) return;
    
    try {
        const entries = await getEntries();
        
        if (entries.length === 0) {
            entriesContainer.innerHTML = `
                <div class="card glass-card" style="text-align: center; padding: 3rem;">
                    <i class="fas fa-book-open" style="font-size: 3rem; color: var(--text-light); margin-bottom: 1rem;"></i>
                    <p style="color: var(--text-secondary);">Henüz günlük girdiniz yok. İlk günlüğünüzü yazın!</p>
                </div>
            `;
            return;
        }
        
        // Show last 5 entries
        const recentEntries = entries.slice(-5).reverse();
        
        let entriesHTML = '';
        for (const entry of recentEntries) {
            const date = new Date(entry.entry_date || entry.created_at);
            const formattedDate = date.toLocaleDateString('tr-TR', { 
                day: 'numeric', 
                month: 'long', 
                year: 'numeric' 
            });
            
            const moodLabel = entry.predicted_class_name_tr || entry.predicted_class_label || 'Belirsiz';
            const moodClass = entry.predicted_class_label || '';
            
            entriesHTML += `
                <div class="entry-card card glass-card">
                    <div class="entry-header">
                        <span class="entry-date">
                            <i class="fas fa-calendar-alt"></i> ${formattedDate}
                        </span>
                        <span class="entry-mood ${moodClass}">${moodLabel}</span>
                    </div>
                    <p class="entry-preview">${entry.text.substring(0, 200)}${entry.text.length > 200 ? '...' : ''}</p>
                </div>
            `;
        }
        
        entriesContainer.innerHTML = entriesHTML;
        
    } catch (error) {
        console.error('Error loading entries:', error);
        entriesContainer.innerHTML = `
            <div class="card glass-card" style="text-align: center; padding: 2rem;">
                <i class="fas fa-exclamation-triangle" style="font-size: 2rem; color: var(--mood-stressed); margin-bottom: 1rem;"></i>
                <p style="color: var(--text-secondary);">Günlükler yüklenirken hata oluştu. Backend sunucusunu kontrol edin.</p>
            </div>
        `;
    }
}

// ===== Load Analytics =====
async function loadAnalytics() {
    const totalEl = document.getElementById('total-entries');
    const daysEl = document.getElementById('days-span');
    const dominantEl = document.getElementById('dominant-mood');
    const chartContainer = document.getElementById('analytics-summary');
    
    try {
        const summary = await getSummary();
        
        // Update stats cards
        if (totalEl) totalEl.textContent = summary.total_entries || 0;
        if (daysEl) daysEl.textContent = summary.period_days || 30;
        
        // Baskın duyguyu bul
        if (dominantEl && summary.class_distribution) {
            const moodLabels = {'depresyon': 'Depresyon', 'anksiyete': 'Anksiyete', 'stres': 'Stres', 'bipolar': 'Bipolar', 'normal': 'Normal'};
            const entries = Object.entries(summary.class_distribution);
            if (entries.length > 0) {
                const dominant = entries.sort((a, b) => b[1] - a[1])[0];
                dominantEl.textContent = moodLabels[dominant[0]] || dominant[0];
            } else {
                dominantEl.textContent = '-';
            }
        }
        
        // Render chart
        if (chartContainer && summary.class_distribution) {
            renderMoodChart(summary.class_distribution);
        }
        
    } catch (error) {
        console.error('Error loading analytics:', error);
        showToast('Analitik veriler yüklenirken hata oluştu.', 'error');
    }
}

function renderMoodChart(distribution) {
    const chartContainer = document.getElementById('analytics-summary');
    if (!chartContainer) return;
    
    const colors = {
        'normal': '#6BCB77',
        'stres': '#FF6B6B',
        'anksiyete': '#FF8C42',
        'depresyon': '#4D96FF',
        'bipolar': '#FF6B9D'
    };
    
    const total = Object.values(distribution).reduce((a, b) => a + b, 0);
    
    if (total === 0) {
        chartContainer.innerHTML = `
            <div style="text-align: center; padding: 3rem; color: var(--text-secondary);">
                <i class="fas fa-chart-pie" style="font-size: 3rem; margin-bottom: 1rem; opacity: 0.5;"></i>
                <p>Henüz yeterli veri yok. Günlük yazmaya başlayın!</p>
            </div>
        `;
        return;
    }
    
    let barsHTML = '<div class="chart-bars" style="display: flex; gap: 1rem; align-items: flex-end; height: 200px; padding: 1rem;">';
    
    for (const [mood, count] of Object.entries(distribution)) {
        const percentage = total > 0 ? (count / total * 100).toFixed(1) : 0;
        const height = total > 0 ? (count / total * 100) : 0;
        
        barsHTML += `
            <div class="chart-bar" style="flex: 1; display: flex; flex-direction: column; align-items: center;">
                <span style="font-weight: 600; margin-bottom: 0.5rem;">${count}</span>
                <div style="width: 100%; height: ${height}%; min-height: 20px; background: ${colors[mood] || '#ccc'}; border-radius: 8px 8px 0 0; transition: height 0.5s;"></div>
                <span style="margin-top: 0.5rem; font-size: 0.85rem; color: var(--text-secondary);">${mood}</span>
            </div>
        `;
    }
    
    barsHTML += '</div>';
    chartContainer.innerHTML = barsHTML;
}

// ===== Toast Notifications =====
function showToast(message, type = 'info') {
    // Remove existing toasts
    document.querySelectorAll('.toast').forEach(t => t.remove());
    
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.innerHTML = `
        <i class="fas ${type === 'success' ? 'fa-check-circle' : type === 'error' ? 'fa-exclamation-circle' : 'fa-info-circle'}"></i>
        <span>${message}</span>
    `;
    
    document.body.appendChild(toast);
    
    // Trigger animation
    setTimeout(() => toast.classList.add('show'), 10);
    
    // Remove after 4 seconds
    setTimeout(() => {
        toast.classList.remove('show');
        setTimeout(() => toast.remove(), 300);
    }, 4000);
}

// ===== Set Today's Date =====
const dateInput = document.getElementById('entry-date');
if (dateInput) {
    dateInput.value = new Date().toISOString().split('T')[0];
}
