"""Inferencia del motor de IA para una observación nueva."""
from __future__ import annotations

from datetime import datetime

import joblib
import numpy as np
from PIL import Image

import config
from core.embeddings import embed_images, load_backbone
from core.features import build_features, form_to_raw
from core.train_species import meta_features


class Engine:
    def __init__(self):
        self.species = joblib.load(config.MODELS_DIR / "especies.joblib")
        self.quality = joblib.load(config.MODELS_DIR / "calidad.joblib")
        self.resnet = load_backbone("resnet50")
        self.effnet = load_backbone("efficientnet_b0")

    @staticmethod
    def available() -> bool:
        return (config.MODELS_DIR / "especies.joblib").exists() and \
            (config.MODELS_DIR / "calidad.joblib").exists()

    def classify(self, img: Image.Image, lat: float, lon: float, month: int) -> dict:
        s = self.species
        ea = embed_images(self.resnet, [img])
        eb = embed_images(self.effnet, [img])
        meta = meta_features([lat], [lon], [month])
        p = s["model"].predict_proba(np.hstack([ea, eb, meta * 5]))[0]
        order = np.argsort(-p)
        emb = np.hstack([ea, eb])[0]
        emb = emb / np.linalg.norm(emb)
        sim = float((s["centroids"][order[0]] * emb).sum())
        return {"top": [(s["classes"][i], float(p[i])) for i in order[:5]],
                "species": s["classes"][order[0]], "confidence": float(p[order[0]]),
                "similarity": sim, "in_catalog": sim >= s["ood_threshold"]}

    def geo_percentile(self, species: str, lat: float, lon: float) -> float | None:
        g = self.species["geo"].get(species)
        if g is None:
            return None
        sc = g["kde"].score_samples(np.radians([[lat, lon]]))[0]
        return float(np.searchsorted(g["ref_scores"], sc) / len(g["ref_scores"]) * 100)

    def quality_prob(self, form: dict) -> float:
        X = build_features(form_to_raw(form))
        return float(self.quality["model"].predict_proba(X)[0, 1])

    def assess(self, img: Image.Image, form: dict) -> dict:
        month = datetime.fromisoformat(form["observed_on"]).month
        cls = self.classify(img, form["latitude"], form["longitude"], month)
        proposed = form.get("proposed_species")
        target = proposed if proposed in self.species["classes"] else cls["species"]
        geo = self.geo_percentile(target, form["latitude"], form["longitude"])
        # Sin propuesta, el ciudadano adopta la sugerencia de la IA (como en iNaturalist)
        form = dict(form)
        form["owner_id_rank"], form["owner_id_rank_level"] = "species", 10
        form["owner_id_iconic"] = self.species["iconic"].get(target, "Desconocido")
        form["owner_id_vision"] = proposed not in self.species["classes"]
        p_rg = self.quality_prob(form)

        alerts = []
        thr = self.species["conf_threshold"]
        if not cls["in_catalog"]:
            alerts.append("La foto no se parece a ninguna especie del catálogo entrenado")
        if cls["confidence"] < thr:
            alerts.append(f"Confianza de la IA baja ({cls['confidence']:.0%} < {thr:.0%})")
        if proposed and proposed in self.species["classes"] and proposed != cls["species"]:
            p_prop = dict(cls["top"]).get(proposed, 0.0)
            alerts.append(f"La especie propuesta difiere de la sugerida por la IA "
                          f"(prob. de la propuesta: {p_prop:.0%})")
        if geo is not None and geo < 2:
            alerts.append(f"Ubicación atípica para {target} (percentil {geo:.1f} de su distribución)")
        if p_rg < self.quality["threshold"]:
            alerts.append(f"Baja probabilidad de alcanzar grado de investigación ({p_rg:.0%})")

        # Prioridad de revisión experta (0-100): más alta = revisar antes
        prio = 100 * (0.40 * (1 - cls["confidence"]) + 0.25 * (1 - p_rg) +
                      0.20 * (1 - (geo if geo is not None else 50) / 100) +
                      0.15 * (0 if cls["in_catalog"] else 1))
        if not alerts:
            rec = "Consistente: validación rápida sugerida"
        elif len(alerts) == 1 and cls["confidence"] >= thr:
            rec = "Revisión estándar"
        else:
            rec = "Revisión experta prioritaria"
        return {**cls, "geo_percentile": geo, "p_research": p_rg, "alerts": alerts,
                "priority": float(prio), "recommendation": rec, "conf_threshold": thr}
