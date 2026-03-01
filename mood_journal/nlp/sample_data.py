"""Toy dataset of short Turkish diary-style sentences per risk class.

This is a small prototype dataset intended for experiments and demos only.
Do not treat these examples as clinical data.
"""
from __future__ import annotations

from typing import Dict, List

from .labels import RiskClass


SAMPLE_SENTENCES: Dict[RiskClass, List[str]] = {
    RiskClass.DEPRESSION: [
        "Bugün hiçbir şey yapmak istemedim.",
        "Hiçbir şeyden zevk almıyorum son zamanlarda.",
        "Sanki her şeyin anlamsız olduğunu hissediyorum.",
        "Kalkıp gitmek için enerji bulamıyorum.",
        "Kendimi değersiz hissettim bugün.",
        "Gelecek hakkında umutlu hissetmiyorum.",
        "Eskisi gibi gülmüyorum artık.",
        "İşler zor geliyor, hiçbir işe yaramıyormuşum gibi.",
    ],
    RiskClass.ANXIETY: [
        "Sürekli bir şeylerin yanlış gideceğini düşünüyorum.",
        "Nefes almak zorlaşıyor, kalbim çarpıyor.",
        "Topluluk içinde hep utanç yaşayacağım diye korkuyorum.",
        "Küçük bir sorunda bile panik oluyorum.",
        "Her an kötü bir haber alacakmışım gibi hissediyorum.",
        "Uyumadan önce endişeler sürekli dönüp duruyor.",
        "Ellerim titriyor ve rahatsız hissediyorum.",
        "Basit kararlar bile beni çok kaygılandırıyor.",
    ],
    RiskClass.STRESS: [
        "İşler üst üste geldi, artık yetişemiyorum.",
        "Kendimi sürekli yorgun ve bitkin hissediyorum.",
        "Her gün yapılacak çok şey var, baskı altındaım.",
        "Kafam çok dolu, dinlenmeye vakit bulamıyorum.",
        "Sürekli acele ediyor gibi hissediyorum.",
        "İşim/okulum beni çok fazla zorluyor.",
        "Sınav/teslim tarihi yaklaştıkça daha fazla sıkışıyorum.",
        "Akşam olduğunda enerjim tükenmiş oluyor.",
    ],
    RiskClass.BIPOLAR: [
        "Bir gün her şey mükemmeldi, ertesi gün çok çökmüş hissediyorum.",
        "Bazen geceleri hiç uyumadan projelere başlıyorum, sonra bitkin düşüyorum.",
        "Bir an çok enerjik oluyorum, sonra her şeyi anlamsız buluyorum.",
        "Coşkulu olduğum dönemler ve tamamen çekildiğim dönemler var.",
        "Çok fazla fikirle dolup taşıyorum sonra hiçbirini yapamıyorum.",
        "Kendimi aşırı özgüvenli hissettiğim günlerim oluyor.",
        "Duygularımın uçlarda dolaştığını fark ediyorum.",
        "Bazen çok hareketliyim, bazen hiç hareket edemiyorum.",
    ],
    RiskClass.NORMAL: [
        "Bugün işten geldim, biraz dinlendim ve iyiyim.",
        "Ufak bir üzüntü yaşasam da genel olarak dengeliyim.",
        "Arkadaşlarla görüştüm, moralim yerine geldi.",
        "Yoğun bir gündü ama akşam rahatladım.",
        "Hafif dalgalanmalar oluyor ama kontrolümdeyim.",
        "Günlük rutinimi yaptım, kendimi normal hissediyorum.",
        "Küçük stresler oldu ama üstesinden geldim.",
        "Genel olarak iyi hissediyorum, bugün güzel geçti.",
    ],
}
