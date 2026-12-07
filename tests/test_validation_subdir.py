"""Tests for the per-elasticity-profile calibration plumbing.

Calibrated shares (alpha, PM0, theta_ces, PDC0, theta_cet) are backed out from base-year data
conditional on sigma_imp/sigma_dom/sigma_exp (src/parameters.py::calibrate_model_params), so an
elasticity-sensitivity run needs its own calibration to keep the benchmark intact. Covers:
  * config.model_settings.validation_subdir / calibration_profile: which folder a profile's
    validation cache lives in (own folder only if a calibration elasticity differs from default);
  * config.model_settings.check_calibration_elasticities: the warning guard on a stale cache;
  * that calibrate_model_params really does depend on those elasticities (the premise).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root))
sys.path.insert(0, str(_root / "src"))

from config import model_settings as ms
from parameters import calibrate_model_params

_DEFAULT = {"sigma_dom": 6.0, "sigma_imp": 8.0, "sigma_exp": 2.0, "eta_s": 1.2, "eps_d": 0.1, "sigma_tech": 8.0}


@pytest.fixture
def profiles(monkeypatch):
    """Pin the config so the tests don't depend on the current DEFAULT_ELAS/profile values."""
    fake = {
        "default": dict(_DEFAULT),
        "sigma_imp_4": {**_DEFAULT, "sigma_imp": 4.0},
        "sigma_imp_8": {**_DEFAULT, "sigma_imp": 8.0},      # same calibration as default
        "sigma_dom_2.5": {**_DEFAULT, "sigma_dom": 2.5},
        "sigma_tech_4": {**_DEFAULT, "sigma_tech": 4.0},    # not a calibration elasticity
        "eps_d_0.3": {**_DEFAULT, "eps_d": 0.3},            # not a calibration elasticity
    }
    monkeypatch.setattr(ms, "ELAS_VALIDATION", dict(_DEFAULT))
    monkeypatch.setattr(ms, "ELASTICITY_PROFILES", fake)
    return fake


def test_default_profile_keeps_existing_folders(profiles):
    assert ms.validation_subdir("REMIND", "default") == "validation"
    assert ms.validation_subdir("ATLAS", "default") == "validation_ATLAS"
    assert ms.validation_subdir("REMIND", "default", stem="calibration") == "calibration"
    assert ms.validation_subdir("ATLAS", "default", stem="calibration") == "calibration_ATLAS"


def test_calibration_relevant_profiles_get_their_own_folder(profiles):
    assert ms.validation_subdir("REMIND", "sigma_imp_4") == "validation__sigma_imp_4"
    assert ms.validation_subdir("ATLAS", "sigma_dom_2.5") == "validation_ATLAS__sigma_dom_2.5"
    assert ms.validation_subdir("REMIND", "sigma_imp_4", stem="calibration") == "calibration__sigma_imp_4"


@pytest.mark.parametrize("name", ["sigma_imp_8", "sigma_tech_4", "eps_d_0.3"])
def test_profiles_without_calibration_change_reuse_default(profiles, name):
    assert ms.calibration_profile(name) == "default"
    assert ms.validation_subdir("REMIND", name) == "validation"


def test_check_calibration_elasticities(profiles, capsys):
    cache = {"elasticities": dict(_DEFAULT)}
    assert ms.check_calibration_elasticities(cache, profiles["default"]) is True
    assert ms.check_calibration_elasticities(cache, profiles["sigma_tech_4"]) is True  # not a calibration key
    assert capsys.readouterr().out == ""

    assert ms.check_calibration_elasticities(cache, profiles["sigma_imp_4"], "some/cache.pkl") is False
    out = capsys.readouterr().out
    assert "[WARN]" in out and "sigma_imp" in out and "some/cache.pkl" in out

    # Caches written before the `elasticities` key existed are skipped, not flagged.
    assert ms.check_calibration_elasticities({}, profiles["sigma_imp_4"]) is True
    assert capsys.readouterr().out == ""


def test_cross_profiles_are_registered_but_stay_out_of_one_at_a_time_sweeps():
    """all_low/all_mid/all_high move several sigmas at once: valid --elasticity-profile values, but
    never part of the one-factor-at-a-time sweeps ("all") -- they enter a sweep only when named."""
    from viz_sweep_common import default_elasticity_profile_sweep, single_factor_elasticity_profiles

    assert ms.CROSS_ELASTICITY_PROFILES
    sweep, single = default_elasticity_profile_sweep(), single_factor_elasticity_profiles()
    for name, profile in ms.CROSS_ELASTICITY_PROFILES.items():
        assert ms.ELASTICITY_PROFILES[name] == profile
        assert sum(profile[k] != ms.DEFAULT_ELAS[k] for k in profile) > 1
        assert name not in sweep and name not in single
    assert "default" not in sweep and sweep  # the existing single-factor profiles are untouched


def _toy_data():
    """3 regions, different prices, all pairs trade: enough for the shares to depend on sigma."""
    regions = ["A", "B", "C"]
    price = {"A": 400.0, "B": 550.0, "C": 700.0}
    weight = {("A", "B"): 8.0, ("A", "C"): 3.0, ("B", "A"): 2.0, ("B", "C"): 6.0, ("C", "A"): 1.0, ("C", "B"): 4.0}
    prod = {"A": 60.0, "B": 40.0, "C": 30.0}
    trade = pd.DataFrame([{"t": 2020, "i": i, "j": j, "weight": w} for (i, j), w in weight.items()])
    rows = []
    for r in regions:
        imp = sum(w for (i, j), w in weight.items() if j == r)
        exp = sum(w for (i, j), w in weight.items() if i == r)
        dom = prod[r] - exp
        rows.append({
            "t": 2020, "i": r, "ref_price": price[r], "prod": prod[r], "consumption_qty": dom + imp,
            "domestic_qty": dom, "total_import_qty": imp, "total_export_qty": exp,
        })
    transport = pd.DataFrame([{"i": i, "j": j, "cost": 0.05} for i in regions for j in regions if i != j])
    return {"trade": trade, "production": pd.DataFrame(rows), "regions": regions, "transport": transport}


def test_calibrated_shares_depend_on_the_substitution_elasticities():
    data = _toy_data()
    alpha_lo, theta_lo, _, lev_lo = calibrate_model_params(2020, data, {**_DEFAULT, "sigma_imp": 4.0, "sigma_dom": 3.0})
    alpha_hi, theta_hi, _, lev_hi = calibrate_model_params(2020, data, {**_DEFAULT, "sigma_imp": 8.0, "sigma_dom": 6.0})

    assert not np.allclose(alpha_lo["alpha"].to_numpy(), alpha_hi["alpha"].to_numpy())
    assert not np.allclose(theta_lo["delta_dom"].to_numpy(), theta_hi["delta_dom"].to_numpy())
    assert lev_lo["PM0"] != lev_hi["PM0"]
    assert lev_lo["PDC0"] != lev_hi["PDC0"]
