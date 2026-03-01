"""FastAPI application exposing the mood_journal classifier and journal API.

This module defines the HTTP endpoints and ties together the database and the
NLP integration.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Dict, List, Optional

import json
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlmodel import Session, select

from app.database import get_session, init_db
from app.models import Journal
from app.nlp_integration import analyze_text, load_model


app = FastAPI(title="Mood Journal API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalyzeRequest(BaseModel):
    text: str


class AnalyzeResponse(BaseModel):
    predicted_class_id: int
    predicted_class_label: str
    predicted_class_name_tr: str
    probabilities: Dict[str, float]


class JournalCreate(BaseModel):
    entry_date: date
    text: str


class JournalRead(BaseModel):
    id: int
    entry_date: date
    text: str
    risk_main_class_id: Optional[int]
    risk_main_class_label: Optional[str]
    risk_main_class_name_tr: Optional[str]
    probabilities: Dict[str, float]
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


# Summary configuration: minimum entries and minimum span (days)
MIN_SUMMARY_ENTRIES = 7
MIN_SUMMARY_DAYS = 14


class SummaryResponse(BaseModel):
    entry_count: int
    days_span: int
    period_days: int
    class_mean_probabilities: Dict[str, float]
    dominant_class_label: Optional[str] = None
    dominant_class_name_tr: Optional[str] = None
    enough_data: bool
    message: Optional[str] = None

    class Config:
        json_schema_extra = {
            "example": {
                "entry_count": 12,
                "days_span": 28,
                "period_days": 30,
                "class_mean_probabilities": {
                    "depresyon": 0.28,
                    "anksiyete": 0.22,
                    "stres": 0.45,
                    "bipolar": 0.05,
                    "normal": 0.20,
                },
                "dominant_class_label": "stres",
                "dominant_class_name_tr": "Stres / Tükenmişlik",
                "enough_data": True,
                "message": "Son 30 gün içinde yazdığınız günlük metinlerinde en baskın örüntü: Stres / Tükenmişlik.",
            }
        }


# Mapping for display names
CLASS_NAME_TR_MAP: Dict[str, str] = {
    "depresyon": "Depresyon Belirtileri",
    "anksiyete": "Anksiyete / Kaygı",
    "stres": "Stres / Tükenmişlik",
    "bipolar": "Bipolar Eğilim",
    "normal": "Normal / İyi Oluş",
}


@app.on_event("startup")
def on_startup() -> None:
    # Initialize DB and load the NLP model once at startup
    init_db()
    try:
        load_model()
    except Exception:
        # Don't fail startup if the saved model isn't present; endpoints will
        # raise informative errors when used.
        pass


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest) -> AnalyzeResponse:
    try:
        result = analyze_text(req.text)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    return AnalyzeResponse(**result)


@app.post("/journal", response_model=JournalRead)
def create_journal(
    item: JournalCreate, session: Session = Depends(get_session)
) -> JournalRead:
    # Analyze the text
    try:
        result = analyze_text(item.text)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"NLP error: {exc}")

    # Create Journal instance
    j = Journal(
        entry_date=item.entry_date,
        text=item.text,
        risk_main_class_id=result.get("predicted_class_id"),
        risk_main_class_label=result.get("predicted_class_label"),
        risk_main_class_name_tr=result.get("predicted_class_name_tr"),
        risk_scores_json=json.dumps(result.get("probabilities", {}), ensure_ascii=False),
    )

    session.add(j)
    session.commit()
    session.refresh(j)

    probs = json.loads(j.risk_scores_json) if j.risk_scores_json else {}

    return JournalRead(
        id=j.id,
        entry_date=j.entry_date,
        text=j.text,
        risk_main_class_id=j.risk_main_class_id,
        risk_main_class_label=j.risk_main_class_label,
        risk_main_class_name_tr=j.risk_main_class_name_tr,
        probabilities=probs,
        created_at=j.created_at,
        updated_at=j.updated_at,
    )


@app.get("/journal", response_model=List[JournalRead])
def list_journal(session: Session = Depends(get_session)) -> List[JournalRead]:
    statement = select(Journal).order_by(Journal.entry_date.desc())
    results = session.exec(statement).all()

    out: List[JournalRead] = []
    for j in results:
        probs = json.loads(j.risk_scores_json) if j.risk_scores_json else {}
        out.append(
            JournalRead(
                id=j.id,
                entry_date=j.entry_date,
                text=j.text,
                risk_main_class_id=j.risk_main_class_id,
                risk_main_class_label=j.risk_main_class_label,
                risk_main_class_name_tr=j.risk_main_class_name_tr,
                probabilities=probs,
                created_at=j.created_at,
                updated_at=j.updated_at,
            )
        )

    return out

@app.get("/stats/summary", response_model=SummaryResponse)
def get_summary(
    days: int = 30,
    session: Session = Depends(get_session),
) -> SummaryResponse:
    """
    Son `days` gün içindeki Journal kayıtlarından basit bir trend özeti üretir.
    Yeni analiz yapmaz; sadece daha önce kaydedilmiş risk olasılıklarını toplar.
    """
    if days <= 0:
        days = 30

    today = date.today()
    start_date = today - timedelta(days=days)

    # İstenen penceredeki kayıtları çek
    entries = session.exec(
        select(Journal).where(Journal.entry_date >= start_date)
    ).all()

    entry_count = len(entries)

    # Hiç veri yoksa
    if entry_count == 0:
        return SummaryResponse(
            entry_count=0,
            days_span=0,
            period_days=days,
            class_mean_probabilities={
                "depresyon": 0.0,
                "anksiyete": 0.0,
                "stres": 0.0,
                "bipolar": 0.0,
                "normal": 0.0,
            },
            dominant_class_label=None,
            dominant_class_name_tr=None,
            enough_data=False,
            message=(
                f"Bu özetin anlamlı olabilmesi için en az {MIN_SUMMARY_ENTRIES} günlük kayıt "
                f"ve en az {MIN_SUMMARY_DAYS} güne yayılan bir zaman aralığı gereklidir."
            ),
        )

    # Gün aralığını hesapla
    dates = [e.entry_date for e in entries if e.entry_date is not None]
    if dates:
        min_date = min(dates)
        max_date = max(dates)
        days_span = (max_date - min_date).days + 1
    else:
        days_span = 0

    # Olasılıkları topla
    classes = ["depresyon", "anksiyete", "stres", "bipolar", "normal"]
    sums: Dict[str, float] = {c: 0.0 for c in classes}

    for e in entries:
        if not e.risk_scores_json:
            continue
        try:
            probs = json.loads(e.risk_scores_json)
        except json.JSONDecodeError:
            continue

        for c in classes:
            val = probs.get(c)
            if isinstance(val, (int, float)):
                sums[c] += float(val)

    # Ortalama olasılıklar
    means: Dict[str, float] = {}
    for c in classes:
        means[c] = sums[c] / entry_count if entry_count > 0 else 0.0

    # Baskın sınıf
    dominant_class_label: Optional[str] = None
    dominant_class_name_tr: Optional[str] = None
    if any(means.values()):
        # En yüksek ortalamaya sahip sınıf
        sorted_items = sorted(means.items(), key=lambda kv: kv[1], reverse=True)
        top_label, top_val = sorted_items[0]
        if len(sorted_items) > 1:
            second_val = sorted_items[1][1]
        else:
            second_val = 0.0

        # Copilot'un bahsettiği "strict dominance": en az biraz fark olsun
        if top_val > second_val:
            dominant_class_label = top_label
            dominant_class_name_tr = CLASS_NAME_TR_MAP.get(top_label)

    # Veri yeterli mi?
    enough_data = (
        entry_count >= MIN_SUMMARY_ENTRIES and days_span >= MIN_SUMMARY_DAYS
    )

    if entry_count == 0:
        msg = (
            f"Bu özetin anlamlı olabilmesi için en az {MIN_SUMMARY_ENTRIES} günlük kayıt "
            f"ve en az {MIN_SUMMARY_DAYS} güne yayılan bir zaman aralığı gereklidir."
        )
    elif not enough_data:
        msg = (
            f"Şu anda {entry_count} günlük kaydınız ve yaklaşık {days_span} güne yayılan bir aralığınız var. "
            f"Daha anlamlı bir özet için en az {MIN_SUMMARY_ENTRIES} günlük kayıt "
            f"ve en az {MIN_SUMMARY_DAYS} güne yayılan bir dönem önerilir."
        )
    else:
        if dominant_class_name_tr:
            msg = (
                f"Son {days} gün içinde yazdığınız günlük metinlerinde en baskın örüntü: "
                f"{dominant_class_name_tr}."
            )
        else:
            msg = (
                f"Son {days} gün için ortalama risk profili hesaplandı; belirgin baskın bir sınıf yok."
            )

    return SummaryResponse(
        entry_count=entry_count,
        days_span=days_span,
        period_days=days,
        class_mean_probabilities=means,
        dominant_class_label=dominant_class_label,
        dominant_class_name_tr=dominant_class_name_tr,
        enough_data=enough_data,
        message=msg,
    )

