import base64
import hashlib
import io
import math
import tempfile
import warnings
import weakref
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageOps

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass  # JPG, PNG in TIFF delujejo tudi brez dodatka za HEIC.

STANDARDNA_DOLZINA_MM = 76.0
STANDARDNA_SIRINA_MM = 26.0
STANDARDNA_POVRSINA_CM2 = STANDARDNA_DOLZINA_MM * STANDARDNA_SIRINA_MM / 100.0
MIN_PREMER_STANDARD_UM = 50.0
PRIVZETA_OBCUTLJIVOST_STANDARD = 75.0
MIN_PX_MM, MAX_PX_MM = 20.0, 40.0
TOLERANCA_RAZMERJA = 0.12
NACINI = {
    "standard": "Standardni listič (76 × 26 mm)",
    "dolzina": "Samo standardna dolžina (76 mm)",
    "sirina": "Samo standardna širina (26 mm)",
    "poljubno": "Nestandardni (poljubno)",
}


def je_standardni(daljsa_px, krajsa_px):
    razmerje = max(daljsa_px, krajsa_px) / max(1, min(daljsa_px, krajsa_px))
    return (
        abs(razmerje / (STANDARDNA_DOLZINA_MM / STANDARDNA_SIRINA_MM) - 1) <= TOLERANCA_RAZMERJA + 1e-9
    )


@dataclass(frozen=True)
class Umeritev:
    # Vrstni red je povsod daljša, krajša stranica. Merili sta iz izvirnega izreza.
    nacin: str
    daljsa_mm: float
    krajsa_mm: float
    povrsina_cm2: float
