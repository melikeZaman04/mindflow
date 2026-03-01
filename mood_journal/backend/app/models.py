"""SQLModel ORM models for the mood_journal backend.

Defines a `Journal` table for storing diary entries and classifier outputs.
"""
from __future__ import annotations

from datetime import date as date_type, datetime
from typing import Optional

from sqlmodel import Field, SQLModel


class Journal(SQLModel, table=True):
    """Journal entry model storing the text and classification results."""

    id: Optional[int] = Field(default=None, primary_key=True)
    entry_date: date_type = Field(default_factory=date_type.today, index=True)
    text: str

    risk_main_class_id: Optional[int] = None
    risk_main_class_label: Optional[str] = None
    risk_main_class_name_tr: Optional[str] = None

    # Store the probability dict as a JSON string for simplicity
    risk_scores_json: Optional[str] = None

    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
