"""Utilidades compartidas por las vistas de Streamlit."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

import config

PALETTE = ["#2E7D32", "#1565C0", "#F9A825", "#C62828", "#6A1B9A", "#00838F"]
GRADE_ES = {"research": "Grado de investigación", "needs_id": "Necesita ID", "casual": "Casual"}


@st.cache_data(show_spinner=False)
def load_json(name: str) -> dict | None:
    p = config.ARTIFACTS_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_data(show_spinner=False)
def load_quality_raw() -> pd.DataFrame | None:
    p = config.RAW_DIR / "observaciones_calidad.parquet"
    return pd.read_parquet(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def load_images_raw() -> pd.DataFrame | None:
    p = config.RAW_DIR / "observaciones_imagenes.parquet"
    return pd.read_parquet(p) if p.exists() else None


@st.cache_resource(show_spinner="Cargando motor de IA (ResNet50 + EfficientNet-B0)...")
def get_engine():
    from core.inference import Engine
    return Engine() if Engine.available() else None


def require(obj, what: str):
    if obj is None:
        st.warning(f"Falta {what}. Ejecute primero `python descargar_datos.py` y "
                   f"`python entrenar_modelos.py`.")
        st.stop()


def pval(p: float) -> str:
    if p is None or pd.isna(p):
        return "n/a"
    return "< 0.001" if p < 0.001 else f"{p:.4f}"


def test_card(res: dict, extra: str = ""):
    """Muestra una prueba de hipótesis con H0, estadístico, p-valor y decisión."""
    sig = res.get("p_value", 1) < config.ALPHA
    stat = res.get("statistic", res.get("z", res.get("t")))
    with st.container(border=True):
        st.markdown(f"**{res.get('test', '')}**")
        st.caption(f"H0: {res.get('h0', '')}")
        c1, c2, c3 = st.columns(3)
        c1.metric("Estadístico", f"{stat:.3f}" if isinstance(stat, (int, float)) else "—")
        c2.metric("p-valor", pval(res.get("p_value")))
        c3.markdown(f"<div style='padding-top:1.6rem;font-weight:600;color:"
                    f"{'#2E7D32' if sig else '#757575'}'>{res.get('decision', '')} "
                    f"(α = {config.ALPHA})</div>", unsafe_allow_html=True)
        if extra:
            st.caption(extra)


def sidebar_footer():
    with st.sidebar:
        st.divider()
        st.caption("Datos: iNaturalist (CC). Región: Perú, 2023-2024.\n\n"
                   "PRJ-14 · Maestría UNT · Ciclo II")
