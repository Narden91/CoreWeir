"""Checks for the CoreWeir controller: routing optimality, placement optimality, safety twin, and UI render."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.coreweir import (
    PFC_CEILING,
    SOH_MIN,
    build_fleet,
    fit_risk_model,
    place_health_aware,
    route_plans,
    run_controller,
)

APP = Path(__file__).resolve().parent.parent / "src" / "coreweir_app.py"


@pytest.fixture(scope="module")
def fleet():
    return build_fleet(fit_risk_model())


def test_burst_routes_match_expected_optimum():
    r = route_plans(burst=True)
    assert r["ospf"].peak_load == pytest.approx(155 / 110)  # 140.9%
    assert round(100 * r["lp"].peak_load, 1) == 36.9
    assert round(r["lp"].mean_latency_ms, 2) == 4.66
    assert r["lp"].paused_share == 0.0
    assert r["wcmp"].peak_load <= PFC_CEILING


def test_health_aware_is_exact_optimum_on_small_fleet(fleet):
    small = fleet.iloc[:10].reset_index(drop=True)
    k = 4
    best = max(combinations(range(10), k), key=lambda c: np.prod(1 - small["p7"].to_numpy()[list(c)]))
    assert set(place_health_aware(small, k)) == set(best)


def test_twin_blocks_unsafe_and_offline_uses_local(fleet):
    run = run_controller(fleet, burst=True, offline=False)
    by_id = {c.plan_id: c for c in run.checks}
    assert not by_id["static"].passed and not by_id["route_only"].passed
    assert run.selected.plan_id == "coreweir"
    assert all(fleet.iloc[run.selected.placement.gpu_idx]["soh"] >= SOH_MIN)

    off = run_controller(fleet, burst=True, offline=True)
    assert off.selected.plan_id == "offline" and not off.selected.needs_controller


def test_app_renders_every_scenario():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    for step in ("burst", "gpu", "offline", "impact", "normal"):
        at.button(key=f"step_{step}").click().run()
        assert not at.exception, step
    at.slider(key="k").set_value(112).run()  # large job may block every plan: must show error, not crash
    assert not at.exception
