"""Exporta la tabla observaciones de plataforma.db a Excel y CSV para graficar.

No inventa filas: lee SQLite y deja columnas numéricas listas para un gráfico.
"""
from pathlib import Path

import sqlite3

import pandas as pd

DB = Path(__file__).resolve().parents[1] / "data" / "plataforma.db"
OUT_DIR = Path(__file__).resolve().parent
XLSX = OUT_DIR / "bd_observaciones_para_grafico.xlsx"
CSV = OUT_DIR / "bd_observaciones_para_grafico.csv"

with sqlite3.connect(DB) as con:
    df = pd.read_sql_query("SELECT * FROM observaciones ORDER BY id", con)

graf = pd.DataFrame({
    "id": df["id"],
    "fecha_registro": df["creado_en"],
    "observador": df["observador"],
    "especie_sugerida_ia": df["ia_especie"],
    "confianza_ia": df["ia_confianza"],
    "probabilidad_grado_investigacion": df["ia_prob_rg"],
    "percentil_geografico": df["ia_geo_percentil"],
    "similitud": df["ia_similitud"],
    "prioridad_revision": df["ia_prioridad"],
    "recomendacion": df["ia_recomendacion"],
    "estado": df["estado"],
    "especie_validada": df["especie_validada"],
    "latitud": df["latitud"],
    "longitud": df["longitud"],
})

resumen_estado = graf.groupby("estado", dropna=False).size().reset_index(name="n")
resumen_especie = (
    graf.groupby("especie_sugerida_ia", dropna=False)
    .agg(n=("id", "size"), confianza_media=("confianza_ia", "mean"), prioridad_media=("prioridad_revision", "mean"))
    .reset_index()
    .sort_values("n", ascending=False)
)

graf.to_csv(CSV, index=False, encoding="utf-8-sig")
with pd.ExcelWriter(XLSX, engine="openpyxl") as w:
    graf.to_excel(w, sheet_name="para_grafico", index=False)
    df.to_excel(w, sheet_name="observaciones_completas", index=False)
    resumen_estado.to_excel(w, sheet_name="conteo_por_estado", index=False)
    resumen_especie.to_excel(w, sheet_name="conteo_por_especie", index=False)

print(f"filas={len(graf)}")
print(f"xlsx={XLSX}")
print(f"csv={CSV}")
print(resumen_estado.to_string(index=False))
