"""Generación de reportes Excel (.xlsx) y PDF para BioObserva IA."""
from __future__ import annotations

import io
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
from fpdf import FPDF
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

import config
from core import db

HEADER_FILL = PatternFill("solid", fgColor="1B5E20")
HEADER_FONT = Font(color="FFFFFF", bold=True, name="Calibri", size=11)
SECTION_FILL = PatternFill("solid", fgColor="E8F5E9")
THIN = Border(
    left=Side(style="thin", color="BDBDBD"),
    right=Side(style="thin", color="BDBDBD"),
    top=Side(style="thin", color="BDBDBD"),
    bottom=Side(style="thin", color="BDBDBD"),
)


def _load_json(name: str) -> dict | None:
    p = config.ARTIFACTS_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _manifest() -> dict:
    p = config.RAW_DIR / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _species_best(sp: dict) -> dict | None:
    if not sp:
        return None
    return next((r for r in sp["test"] if r["modelo"] == sp.get("deploy")), None)


def _quality_best(qc: dict) -> dict | None:
    if not qc:
        return None
    return next((r for r in qc["test"] if r["modelo"] == qc.get("best")), None)


def _fmt_pct(x) -> str:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "—"
    return f"{float(x):.1%}"


def _fmt_num(x, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "—"
    return f"{float(x):.{nd}f}"


def _pval(p) -> str:
    if p is None or (isinstance(p, float) and pd.isna(p)):
        return "—"
    return "< 0.001" if float(p) < 0.001 else f"{float(p):.4f}"


def collect_summary() -> dict:
    """Resumen ejecutivo usado por Excel, PDF y la vista Streamlit."""
    sp, qc = _load_json("especies_resultados.json"), _load_json("calidad_resultados.json")
    obs = db.load()
    sb, qb = _species_best(sp or {}), _quality_best(qc or {})
    n_val = int((obs["estado"] == "Validada").sum()) if len(obs) else 0
    n_rej = int((obs["estado"] == "Rechazada").sum()) if len(obs) else 0
    n_pen = int((obs["estado"] == "Pendiente").sum()) if len(obs) else 0
    acuerdo = None
    if n_val >= 1:
        hit = (obs.loc[obs["estado"] == "Validada", "ia_especie"]
               == obs.loc[obs["estado"] == "Validada", "especie_validada"])
        acuerdo = float(hit.mean()) if len(hit) else None
    return {
        "generado_en": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "proyecto": "PRJ-14 · BioObserva IA · Maestría UNT",
        "fuente": "iNaturalist (Perú, 2023-2024, licencias Creative Commons)",
        "manifest": _manifest(),
        "obs_plataforma": len(obs),
        "n_validadas": n_val, "n_rechazadas": n_rej, "n_pendientes": n_pen,
        "acuerdo_ia_experto": acuerdo,
        "sp": sp, "qc": qc, "sb": sb, "qb": qb,
        "obs": obs,
    }


def _style_header(ws, row: int = 1):
    for cell in ws[row]:
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", wrap_text=True)
        cell.border = THIN


def _autosize(ws, max_width: int = 42):
    for col in ws.columns:
        letter = get_column_letter(col[0].column)
        width = min(max_width, max(len(str(c.value or "")) for c in col) + 2)
        ws.column_dimensions[letter].width = max(10, width)


def _write_df(ws, df: pd.DataFrame, start_row: int = 1):
    for j, col in enumerate(df.columns, 1):
        ws.cell(start_row, j, col)
    _style_header(ws, start_row)
    for i, row in enumerate(df.itertuples(index=False), start_row + 1):
        for j, val in enumerate(row, 1):
            cell = ws.cell(i, j, val if not (isinstance(val, float) and pd.isna(val)) else None)
            cell.border = THIN
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    _autosize(ws)


def build_excel(summary: dict | None = None) -> bytes:
    """Libro Excel con resumen, métricas, pruebas, observaciones y catálogo."""
    s = summary or collect_summary()
    sp, qc, sb, qb, obs = s["sp"], s["qc"], s["sb"], s["qb"], s["obs"]
    buf = io.BytesIO()

    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        # ---- Resumen ----
        resumen = pd.DataFrame([
            ("Proyecto", s["proyecto"]),
            ("Generado", s["generado_en"]),
            ("Fuente de datos", s["fuente"]),
            ("Observaciones en la plataforma", s["obs_plataforma"]),
            ("  · Validadas", s["n_validadas"]),
            ("  · Rechazadas", s["n_rechazadas"]),
            ("  · Pendientes", s["n_pendientes"]),
            ("Acuerdo IA = experto", _fmt_pct(s["acuerdo_ia_experto"])),
            ("", ""),
            ("Clasificador desplegado", (sp or {}).get("deploy", "—")),
            ("Fotos de entrenamiento", (sp or {}).get("n", "—")),
            ("Especies en catálogo", (sp or {}).get("n_species", "—")),
            ("Observadores (imágenes)", (sp or {}).get("n_users", "—")),
            ("Exactitud (test)", _fmt_pct(sb["accuracy"]) if sb else "—"),
            ("IC 95% exactitud", f"{_fmt_pct(sb['acc_ci_low'])} – {_fmt_pct(sb['acc_ci_high'])}" if sb else "—"),
            ("F1 macro (test)", _fmt_num(sb["f1_macro"]) if sb else "—"),
            ("IC 95% F1", f"{_fmt_num(sb['f1_ci_low'])} – {_fmt_num(sb['f1_ci_high'])}" if sb else "—"),
            ("Top-3", _fmt_pct(sb["top3"]) if sb else "—"),
            ("κ de Cohen", _fmt_num(sb["kappa"]) if sb else "—"),
            ("", ""),
            ("Modelo de calidad", (qc or {}).get("best", "—")),
            ("Observaciones (calidad)", (qc or {}).get("n", "—")),
            ("Observadores (calidad)", (qc or {}).get("n_users", "—")),
            ("AUC-ROC (test)", _fmt_num(qb["auc"]) if qb else "—"),
            ("IC 95% AUC", f"{_fmt_num(qb['auc_ci_low'])} – {_fmt_num(qb['auc_ci_high'])}" if qb else "—"),
            ("F1 calidad", _fmt_num(qb["f1"]) if qb else "—"),
            ("Exactitud calidad", _fmt_pct(qb["accuracy"]) if qb else "—"),
            ("Brier", _fmt_num(qb["brier"], 4) if qb else "—"),
            ("", ""),
            ("Umbral confianza (especies)", _fmt_num((sp or {}).get("selective", {}).get("umbral"), 2) if sp else "—"),
            ("Cobertura automática", _fmt_pct((sp or {}).get("selective", {}).get("cobertura_test")) if sp else "—"),
            ("Exactitud en aceptadas", _fmt_pct((sp or {}).get("selective", {}).get("exactitud_aceptadas")) if sp else "—"),
            ("α (nivel de significancia)", config.ALPHA),
            ("Semilla", config.SEED),
            ("Réplicas bootstrap", config.N_BOOT),
        ], columns=["Indicador", "Valor"])
        resumen.to_excel(writer, sheet_name="Resumen", index=False)
        _style_header(writer.sheets["Resumen"])
        _autosize(writer.sheets["Resumen"])

        # ---- Clasificador ----
        if sp:
            test_sp = pd.DataFrame(sp["test"])
            cols = ["modelo", "accuracy", "acc_ci_low", "acc_ci_high", "f1_macro", "f1_ci_low",
                    "f1_ci_high", "top3", "top5", "kappa", "mcc", "cv_f1_media", "cv_f1_sd"]
            test_sp = test_sp[[c for c in cols if c in test_sp.columns]]
            test_sp.to_excel(writer, sheet_name="Clasificador", index=False)
            _style_header(writer.sheets["Clasificador"])
            _autosize(writer.sheets["Clasificador"])

            if sp.get("report"):
                rep = (pd.DataFrame(sp["report"]).T
                       .loc[sp["classes"]]
                       .reset_index()
                       .rename(columns={"index": "especie"}))
                rep["nombre_comun"] = rep["especie"].map(sp.get("common_names", {}))
                rep = rep[["especie", "nombre_comun", "precision", "recall", "f1-score", "support"]]
                rep.to_excel(writer, sheet_name="Por especie", index=False)
                _style_header(writer.sheets["Por especie"])
                _autosize(writer.sheets["Por especie"])

        # ---- Calidad ----
        if qc:
            test_qc = pd.DataFrame(qc["test"])
            cols = ["modelo", "auc", "auc_ci_low", "auc_ci_high", "pr_auc", "f1", "f1_ci_low",
                    "f1_ci_high", "accuracy", "acc_ci_low", "acc_ci_high", "kappa", "mcc",
                    "brier", "umbral", "cv_auc_media", "cv_auc_sd"]
            test_qc = test_qc[[c for c in cols if c in test_qc.columns]]
            test_qc.to_excel(writer, sheet_name="Control de calidad", index=False)
            _style_header(writer.sheets["Control de calidad"])
            _autosize(writer.sheets["Control de calidad"])

            if qc.get("importance"):
                imp = pd.DataFrame(qc["importance"])[["etiqueta", "importancia", "sd"]]
                imp.to_excel(writer, sheet_name="Importancia", index=False)
                _style_header(writer.sheets["Importancia"])
                _autosize(writer.sheets["Importancia"])

            if qc.get("logit"):
                lg = pd.DataFrame(qc["logit"])
                keep = ["etiqueta", "coef", "se_robusto", "odds_ratio", "or_ci_low",
                        "or_ci_high", "z", "p_value"]
                lg = lg[[c for c in keep if c in lg.columns]]
                lg.to_excel(writer, sheet_name="Logit robusto", index=False)
                _style_header(writer.sheets["Logit robusto"])
                _autosize(writer.sheets["Logit robusto"])

        # ---- Pruebas ----
        rows = []
        for tag, blob in (("Especies", sp), ("Calidad", qc)):
            if not blob:
                continue
            for key, label in (("binomial", "Binomial vs. azar"),
                               ("friedman", "Friedman"),
                               ("cochran", "Q de Cochran"),
                               ("calibration", "Calibración Spiegelhalter"),
                               ("confidence_test", "Mann-Whitney (confianza)")):
                t = blob.get(key)
                if not t:
                    continue
                rows.append({
                    "bloque": tag, "prueba": t.get("test", label),
                    "H0": t.get("h0", ""),
                    "estadistico": t.get("statistic", t.get("z", t.get("t"))),
                    "p_value": _pval(t.get("p_value")),
                    "decision": t.get("decision", ""),
                })
            for d in blob.get("mcnemar") or []:
                rows.append({
                    "bloque": tag,
                    "prueba": f"McNemar: {d.get('modelo_a')} vs {d.get('modelo_b')}",
                    "H0": d.get("h0", ""),
                    "estadistico": d.get("statistic"),
                    "p_value": _pval(d.get("p_holm", d.get("p_value"))),
                    "decision": d.get("decision_holm", d.get("decision", "")),
                })
            for d in blob.get("delong") or []:
                rows.append({
                    "bloque": tag,
                    "prueba": f"DeLong: {d.get('modelo_a')} vs {d.get('modelo_b')}",
                    "H0": d.get("h0", ""),
                    "estadistico": d.get("z"),
                    "p_value": _pval(d.get("p_holm", d.get("p_value"))),
                    "decision": d.get("decision_holm", d.get("decision", "")),
                })
        if rows:
            pd.DataFrame(rows).to_excel(writer, sheet_name="Pruebas estadisticas", index=False)
            _style_header(writer.sheets["Pruebas estadisticas"])
            _autosize(writer.sheets["Pruebas estadisticas"], 60)

        # ---- Observaciones de la plataforma ----
        if len(obs):
            cols = ["id", "creado_en", "observador", "especie_propuesta", "fecha_observacion",
                    "latitud", "longitud", "precision_m", "ia_especie", "ia_confianza",
                    "ia_prob_rg", "ia_geo_percentil", "ia_prioridad", "ia_recomendacion",
                    "estado", "especie_validada", "validador", "validado_en", "comentario"]
            out = obs[[c for c in cols if c in obs.columns]].copy()
            out.to_excel(writer, sheet_name="Observaciones", index=False)
            _style_header(writer.sheets["Observaciones"])
            _autosize(writer.sheets["Observaciones"])
        else:
            pd.DataFrame({"mensaje": ["No hay observaciones registradas en la plataforma local."]}).to_excel(
                writer, sheet_name="Observaciones", index=False)

        # ---- Catálogo ----
        if sp:
            cat = pd.DataFrame({
                "especie": sp["classes"],
                "nombre_comun": [sp.get("common_names", {}).get(c, "") for c in sp["classes"]],
                "n_entrenamiento": [sp.get("class_counts", {}).get(c, "") for c in sp["classes"]],
            })
            cat.to_excel(writer, sheet_name="Catalogo especies", index=False)
            _style_header(writer.sheets["Catalogo especies"])
            _autosize(writer.sheets["Catalogo especies"])

        # ---- Manifiesto ----
        man = s["manifest"] or {"nota": "Sin manifiesto (ejecute descargar_datos.py)"}
        pd.DataFrame([(k, json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v)
                      for k, v in man.items()],
                     columns=["campo", "valor"]).to_excel(writer, sheet_name="Manifiesto", index=False)
        _style_header(writer.sheets["Manifiesto"])
        _autosize(writer.sheets["Manifiesto"], 80)

    return buf.getvalue()


class _PDF(FPDF):
    def __init__(self):
        super().__init__()
        font = Path(r"C:\Windows\Fonts\arial.ttf")
        bold = Path(r"C:\Windows\Fonts\arialbd.ttf")
        if font.exists():
            self.add_font("App", "", str(font))
            self.add_font("App", "B", str(bold if bold.exists() else font))
            self.font_family = "App"
        else:
            self.font_family = "Helvetica"
        self.set_auto_page_break(auto=True, margin=18)

    def header(self):
        self.set_font(self.font_family, "B", 9)
        self.set_text_color(46, 125, 50)
        self.cell(0, 6, "BioObserva IA · PRJ-14 · Maestría UNT", align="L")
        self.set_text_color(120, 120, 120)
        self.set_font(self.font_family, "", 8)
        self.cell(0, 6, "Reporte de plataforma", align="R", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(46, 125, 50)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(4)

    def footer(self):
        self.set_y(-14)
        self.set_font(self.font_family, "", 8)
        self.set_text_color(120, 120, 120)
        self.cell(0, 8, f"Página {self.page_no()}/{{nb}}  ·  Datos: iNaturalist CC · Perú 2023-2024",
                  align="C")

    def h1(self, text: str):
        self.set_font(self.font_family, "B", 16)
        self.set_text_color(27, 94, 32)
        self.multi_cell(0, 9, text)
        self.ln(2)

    def h2(self, text: str):
        self.set_font(self.font_family, "B", 12)
        self.set_text_color(21, 101, 192)
        self.ln(2)
        self.multi_cell(0, 7, text)
        self.ln(1)

    def body(self, text: str):
        self.set_font(self.font_family, "", 10)
        self.set_text_color(33, 33, 33)
        self.multi_cell(0, 5.5, text)
        self.ln(1)

    def kv(self, label: str, value: str):
        self.set_x(self.l_margin)
        self.set_font(self.font_family, "B", 10)
        self.set_text_color(55, 55, 55)
        label_w = 68
        self.cell(label_w, 6, label, new_x="RIGHT", new_y="TOP")
        self.set_font(self.font_family, "", 10)
        self.set_text_color(33, 33, 33)
        avail = self.w - self.r_margin - self.get_x()
        self.multi_cell(max(avail, 40), 6, str(value))
        self.set_x(self.l_margin)

    def table(self, headers: list[str], rows: list[list], col_widths: list[float] | None = None):
        if not rows:
            self.body("(sin datos)")
            return
        n = len(headers)
        widths = col_widths or [190 / n] * n
        self.set_font(self.font_family, "B", 8)
        self.set_fill_color(27, 94, 32)
        self.set_text_color(255, 255, 255)
        for w, h in zip(widths, headers):
            self.cell(w, 7, str(h)[:40], border=1, fill=True, align="C")
        self.ln()
        self.set_font(self.font_family, "", 8)
        self.set_text_color(33, 33, 33)
        fill = False
        for row in rows:
            if self.get_y() > 270:
                self.add_page()
                self.set_font(self.font_family, "B", 8)
                self.set_fill_color(27, 94, 32)
                self.set_text_color(255, 255, 255)
                for w, h in zip(widths, headers):
                    self.cell(w, 7, str(h)[:40], border=1, fill=True, align="C")
                self.ln()
                self.set_font(self.font_family, "", 8)
                self.set_text_color(33, 33, 33)
            if fill:
                self.set_fill_color(232, 245, 233)
            else:
                self.set_fill_color(255, 255, 255)
            for w, v in zip(widths, row):
                self.cell(w, 6, str(v)[:45], border=1, fill=True)
            self.ln()
            fill = not fill


def build_pdf(summary: dict | None = None) -> bytes:
    """Informe PDF ejecutivo con métricas, pruebas y estado de la plataforma."""
    s = summary or collect_summary()
    sp, qc, sb, qb = s["sp"], s["qc"], s["sb"], s["qb"]

    pdf = _PDF()
    pdf.alias_nb_pages()
    pdf.add_page()
    pdf.h1("Reporte BioObserva IA")
    pdf.body(
        "Plataforma de ciencia ciudadana para observación y validación de biodiversidad "
        "(PRJ-14). El motor de IA clasifica especies, estima la calidad del registro y "
        "prioriza la cola de revisión; la decisión final es siempre humana."
    )
    pdf.kv("Generado", s["generado_en"])
    pdf.kv("Fuente", s["fuente"])
    pdf.kv("Semilla / α / bootstrap", f"{config.SEED} / {config.ALPHA} / {config.N_BOOT}")

    pdf.h2("1. Estado de la plataforma local")
    pdf.kv("Observaciones registradas", str(s["obs_plataforma"]))
    pdf.kv("Validadas / Rechazadas / Pendientes",
           f"{s['n_validadas']} / {s['n_rechazadas']} / {s['n_pendientes']}")
    pdf.kv("Acuerdo IA = experto", _fmt_pct(s["acuerdo_ia_experto"]))

    pdf.h2("2. Clasificador de especies (test agrupado por observador)")
    if sb and sp:
        pdf.kv("Modelo desplegado", sp.get("deploy", "—"))
        pdf.kv("Fotos / especies / observadores",
               f"{sp.get('n')} / {sp.get('n_species')} / {sp.get('n_users')}")
        pdf.kv("Exactitud (IC 95%)",
               f"{_fmt_pct(sb['accuracy'])} [{_fmt_pct(sb['acc_ci_low'])} – {_fmt_pct(sb['acc_ci_high'])}]")
        pdf.kv("F1 macro (IC 95%)",
               f"{_fmt_num(sb['f1_macro'])} [{_fmt_num(sb['f1_ci_low'])} – {_fmt_num(sb['f1_ci_high'])}]")
        pdf.kv("Top-3 / κ / MCC",
               f"{_fmt_pct(sb['top3'])} / {_fmt_num(sb['kappa'])} / {_fmt_num(sb['mcc'])}")
        sel = sp.get("selective") or {}
        pdf.kv("Predicción selectiva",
               f"umbral {_fmt_num(sel.get('umbral'), 2)}; cobertura {_fmt_pct(sel.get('cobertura_test'))}; "
               f"exactitud aceptadas {_fmt_pct(sel.get('exactitud_aceptadas'))}")
        pdf.body("Comparación de modelos en test:")
        pdf.table(
            ["Modelo", "Exactitud", "F1 macro", "Top-3"],
            [[r["modelo"], _fmt_pct(r["accuracy"]), _fmt_num(r["f1_macro"]), _fmt_pct(r["top3"])]
             for r in sp["test"]],
            [70, 40, 40, 40],
        )
    else:
        pdf.body("Sin resultados de especies. Ejecute entrenar_modelos.py.")

    pdf.h2("3. Control de calidad (Research Grade)")
    if qb and qc:
        pdf.kv("Mejor modelo", qc.get("best", "—"))
        pdf.kv("Observaciones / observadores", f"{qc.get('n')} / {qc.get('n_users')}")
        pdf.kv("AUC-ROC (IC 95%)",
               f"{_fmt_num(qb['auc'])} [{_fmt_num(qb['auc_ci_low'])} – {_fmt_num(qb['auc_ci_high'])}]")
        pdf.kv("F1 / Exactitud / Brier",
               f"{_fmt_num(qb['f1'])} / {_fmt_pct(qb['accuracy'])} / {_fmt_num(qb['brier'], 4)}")
        pdf.body("Comparación de modelos en test:")
        pdf.table(
            ["Modelo", "AUC", "F1", "Exactitud"],
            [[r["modelo"], _fmt_num(r["auc"]), _fmt_num(r["f1"]), _fmt_pct(r["accuracy"])]
             for r in qc["test"]],
            [70, 40, 40, 40],
        )
    else:
        pdf.body("Sin resultados de calidad. Ejecute entrenar_modelos.py.")

    pdf.add_page()
    pdf.h2("4. Pruebas estadísticas clave")
    pdf.body(
        "Nivel α = 0.05. Comparaciones múltiples con Holm-Bonferroni. "
        "Particiones agrupadas por observador (sin fuga entre train y test)."
    )
    test_rows = []
    for tag, blob in (("Especies", sp), ("Calidad", qc)):
        if not blob:
            continue
        for key in ("binomial", "friedman", "cochran", "calibration", "confidence_test"):
            t = blob.get(key)
            if not t:
                continue
            test_rows.append([
                tag,
                (t.get("test") or key)[:42],
                _pval(t.get("p_value")),
                (t.get("decision") or "")[:28],
            ])
    pdf.table(["Bloque", "Prueba", "p-valor", "Decisión"], test_rows, [28, 90, 28, 44])

    if sp and sp.get("mcnemar"):
        pdf.body("McNemar (pares de modelos en especies, p ajustado Holm):")
        pdf.table(
            ["A", "B", "p Holm", "Decisión"],
            [[d["modelo_a"][:22], d["modelo_b"][:22],
              _pval(d.get("p_holm", d.get("p_value"))),
              (d.get("decision_holm") or d.get("decision", ""))[:20]]
             for d in sp["mcnemar"][:8]],
            [50, 50, 30, 60],
        )
    if qc and qc.get("delong"):
        pdf.body("DeLong (AUC correlacionados en calidad, p ajustado Holm):")
        pdf.table(
            ["A", "B", "p Holm", "Decisión"],
            [[d["modelo_a"][:22], d["modelo_b"][:22],
              _pval(d.get("p_holm", d.get("p_value"))),
              (d.get("decision_holm") or d.get("decision", ""))[:20]]
             for d in qc["delong"][:8]],
            [50, 50, 30, 60],
        )

    pdf.h2("5. Observaciones recientes de la plataforma")
    obs = s["obs"]
    if len(obs):
        show = obs.head(15)
        pdf.table(
            ["ID", "Estado", "IA", "Conf.", "Validada"],
            [[str(r.id), str(r.estado)[:12],
              str(r.ia_especie or "")[:22],
              _fmt_pct(r.ia_confianza),
              str(r.especie_validada or "—")[:22]]
             for r in show.itertuples()],
            [18, 32, 55, 25, 60],
        )
        if len(obs) > 15:
            pdf.body(f"... y {len(obs) - 15} registros más (ver Excel completo).")
    else:
        pdf.body("Aún no hay observaciones registradas en la app local.")

    pdf.h2("6. Notas metodológicas")
    pdf.body(
        "• Datos públicos de iNaturalist (API v1), región Perú, 2023-2024.\n"
        "• Clasificador: transferencia de aprendizaje (ResNet50 + EfficientNet-B0 + metadatos).\n"
        "• Calidad: metadatos del registro (sin votos posteriores) → P(Research Grade).\n"
        "• Evaluación: StratifiedGroupKFold por observador; IC Wilson y bootstrap; "
        "Friedman, McNemar, DeLong, calibración Spiegelhalter.\n"
        "• La IA no escribe el estado Validada/Rechazada: lo hace el validador experto."
    )

    out = pdf.output()
    return bytes(out) if isinstance(out, (bytes, bytearray)) else out.encode("latin-1")


def save_reports(prefix: str | None = None) -> dict[str, Path]:
    """Escribe Excel y PDF en reports/ y devuelve las rutas."""
    s = collect_summary()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = prefix or f"bioobserva_reporte_{stamp}"
    xlsx = config.REPORTS_DIR / f"{base}.xlsx"
    pdf = config.REPORTS_DIR / f"{base}.pdf"
    xlsx.write_bytes(build_excel(s))
    pdf.write_bytes(build_pdf(s))
    return {"excel": xlsx, "pdf": pdf}
