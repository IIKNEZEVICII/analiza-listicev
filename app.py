import base64
import io
import os
import re

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from slike import (
    MIN_PX_MM,
    NACINI,
    _imenik_komponente,
    _pomanjsaj,
    _pripravi_predogled_b64,
    oznaci_izlocitev,
    preveri_poteze,
    upostevaj_izlocitev,
    izrezi_listic_rocno,
    izrezi_najdbo,
    je_standardni,
    nalozi_sliko_rgb,
    narisi_pregled,
    obarvaj_kapljice_rdece,
    obdelaj_listic,
    poisci_listice,
    prikaz_umerjanja,
    prikazi_rocni_izrez,
    pripravi_png_slike,
)

st.set_page_config(page_title="Analiza lističev", layout="wide")


def _uporabi_nov_parameter_sirine():
    """Preveri, ali trenutna različica Streamlit podpira width='stretch'."""
    try:
        deli = []
        for del_v in st.__version__.split(".")[:2]:
            stevke = "".join(c for c in del_v if c.isdigit())
            deli.append(int(stevke) if stevke else 0)
        return tuple(deli) >= (1, 50)
    except (ValueError, AttributeError):
        return False


_POLNA_SIRINA_KWARGS = (
    {"width": "stretch"} if _uporabi_nov_parameter_sirine() else {"use_container_width": True}
)
