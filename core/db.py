"""Persistencia local (SQLite) de observaciones ciudadanas y validaciones expertas."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime

import pandas as pd

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS observaciones (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    creado_en TEXT NOT NULL,
    observador TEXT NOT NULL,
    especie_propuesta TEXT,
    fecha_observacion TEXT,
    latitud REAL, longitud REAL,
    precision_m REAL,
    descripcion TEXT,
    imagen TEXT,
    ia_especie TEXT, ia_confianza REAL, ia_top5 TEXT,
    ia_prob_rg REAL, ia_geo_percentil REAL, ia_similitud REAL,
    ia_alertas TEXT, ia_prioridad REAL, ia_recomendacion TEXT,
    estado TEXT NOT NULL DEFAULT 'Pendiente',
    especie_validada TEXT, validador TEXT, validado_en TEXT, comentario TEXT
);
"""


def conn():
    c = sqlite3.connect(config.DB_PATH, check_same_thread=False)
    c.executescript(SCHEMA)
    return c


def insert_observation(rec: dict) -> int:
    rec = dict(rec)
    rec["creado_en"] = datetime.now().isoformat(timespec="seconds")
    for k in ("ia_top5", "ia_alertas"):
        if not isinstance(rec.get(k), str):
            rec[k] = json.dumps(rec.get(k), ensure_ascii=False)
    cols = ", ".join(rec)
    qs = ", ".join("?" for _ in rec)
    with conn() as c:
        cur = c.execute(f"INSERT INTO observaciones ({cols}) VALUES ({qs})", list(rec.values()))
        return int(cur.lastrowid)


def validate(obs_id: int, estado: str, especie: str | None, validador: str, comentario: str):
    with conn() as c:
        c.execute("UPDATE observaciones SET estado=?, especie_validada=?, validador=?, validado_en=?, "
                  "comentario=? WHERE id=?",
                  (estado, especie, validador, datetime.now().isoformat(timespec="seconds"),
                   comentario, obs_id))


def load(estado: str | None = None) -> pd.DataFrame:
    q = "SELECT * FROM observaciones"
    params = ()
    if estado:
        q += " WHERE estado=?"
        params = (estado,)
    with conn() as c:
        return pd.read_sql_query(q + " ORDER BY id DESC", c, params=params)


def delete_all():
    with conn() as c:
        c.execute("DELETE FROM observaciones")
