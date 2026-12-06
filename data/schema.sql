CREATE TABLE observaciones (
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
)

CREATE TABLE sqlite_sequence(name,seq)
