import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import stats_tests as st  # noqa: E402


def test_mcnemar_identical_models_not_significant():
    y = np.array([0, 1] * 50)
    r = st.mcnemar_test(y, y, y)
    assert r["p_value"] == 1.0


def test_delong_detects_better_model():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 600)
    good = y + rng.normal(0, 0.5, 600)
    bad = y + rng.normal(0, 3.0, 600)
    r = st.delong_test(y, good, bad)
    assert r["auc_a"] > r["auc_b"] and r["p_value"] < 0.001


def test_delong_matches_sklearn_auc():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    s1, s2 = rng.random(300), rng.random(300)
    r = st.delong_test(y, s1, s2)
    assert abs(r["auc_a"] - roc_auc_score(y, s1)) < 1e-9


def test_friedman_nemenyi_ranks():
    scores = pd.DataFrame({"A": [0.9, 0.91, 0.92, 0.9, 0.93], "B": [0.8, 0.82, 0.81, 0.8, 0.83],
                           "C": [0.7, 0.71, 0.72, 0.7, 0.73]})
    r = st.friedman_nemenyi(scores)
    assert r["rangos_promedio"]["A"] == 1.0 and r["p_value"] < 0.05


def test_corrected_ttest_is_more_conservative():
    from scipy import stats
    a = np.array([0.80, 0.82, 0.81, 0.83, 0.84])
    b = np.array([0.79, 0.80, 0.80, 0.81, 0.82])
    nb = st.corrected_resampled_ttest(a, b, n_train=800, n_test=200)
    naive = stats.ttest_rel(a, b).pvalue
    assert nb["p_value"] > naive


def test_bootstrap_ci_contains_estimate():
    from sklearn.metrics import accuracy_score
    y = np.array([0, 1] * 100)
    p = y.copy()
    p[:30] = 1 - p[:30]
    r = st.bootstrap_ci(y, p, accuracy_score, n_boot=500)
    assert r["ci_low"] <= r["estimate"] <= r["ci_high"]
