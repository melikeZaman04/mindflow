"""Risk class definitions and metadata for the mood_journal NLP module.

This module defines a small IntEnum for the five risk classes required by
the TÜBİTAK 2209-B project form, together with frozen dataclass metadata
containing Turkish display names and short descriptions.

NOTE: The system produces *risk signals* only and is not diagnostic.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Dict


class RiskClass(IntEnum):
    """Integer labels for target risk classes.

    Values are chosen to match the project specification exactly.
    """

    DEPRESSION = 0
    ANXIETY = 1
    STRESS = 2
    BIPOLAR = 3
    NORMAL = 4


@dataclass(frozen=True)
class RiskClassInfo:
    """Immutable container for display metadata for a RiskClass.

    Attributes:
        id: integer id (same as enum value)
        label: enum name string (e.g. "DEPRESSION")
        name_tr: short Turkish display name
        description_tr: short Turkish description
    """

    id: int
    label: str
    name_tr: str
    description_tr: str


# Mapping from RiskClass -> RiskClassInfo with Turkish names/descriptions
RISK_CLASS_INFO: Dict[RiskClass, RiskClassInfo] = {
    RiskClass.DEPRESSION: RiskClassInfo(
        id=int(RiskClass.DEPRESSION),
        label="DEPRESSION",
        name_tr="Depresyon Belirtileri",
        description_tr=(
            "Çökkün ruh hâli, umutsuzluk, keyifsizlik, değersizlik ve isteksizlik "
            "ifade eden söylemlerin baskın olduğu durumlar."
        ),
    ),
    RiskClass.ANXIETY: RiskClassInfo(
        id=int(RiskClass.ANXIETY),
        label="ANXIETY",
        name_tr="Anksiyete / Kaygı",
        description_tr=(
            "Yoğun kaygı, endişe, panik, sürekli kötü bir şey olacakmış hissi ve "
            "rahatlayamama ile ilişkili ifadelerin baskın olduğu durumlar."
        ),
    ),
    RiskClass.STRESS: RiskClassInfo(
        id=int(RiskClass.STRESS),
        label="STRESS",
        name_tr="Stres / Tükenmişlik",
        description_tr=(
            "Aşırı iş/okul yükü, baskı altında hissetme, yorgunluk ve tükenmişlik "
            "duygusunun ön planda olduğu durumlar."
        ),
    ),
    RiskClass.BIPOLAR: RiskClassInfo(
        id=int(RiskClass.BIPOLAR),
        label="BIPOLAR",
        name_tr="Bipolar Eğilim",
        description_tr=(
            "Duygudurumun uçlar arasında dalgalandığı; dönemsel taşkınlık, aşırı enerji "
            "ve özgüven ile belirgin çöküş dönemlerinin bir arada anlatıldığı, bipolar "
            "eğilimle ilişkili ifade örüntülerinin gözlendiği durumlar. "
            "(Sistem tanı koymaz; yalnızca risk sinyali üretir.)"
        ),
    ),
    RiskClass.NORMAL: RiskClassInfo(
        id=int(RiskClass.NORMAL),
        label="NORMAL",
        name_tr="Normal / İyi Oluş",
        description_tr=(
            "Günlük yaşam dalgalanmaları içinde kalan, belirgin patolojik belirti "
            "içermeyen, görece dengeli psikolojik durumlar."
        ),
    ),
}


def get_class_info(risk_class: RiskClass) -> RiskClassInfo:
    """Return the `RiskClassInfo` for the given `RiskClass`.

    Raises KeyError if the class is not present in the mapping.
    """
    return RISK_CLASS_INFO[risk_class]
