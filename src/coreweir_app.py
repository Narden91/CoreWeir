"""CoreWeir interactive dashboard: fabric routing + GPU State-of-Health placement in one controller.

Run: python -m streamlit run src/coreweir_app.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.coreweir import (  # noqa: E402
    COMM_SHARE,
    DEMAND_GBPS,
    GPUS_PER_NODE,
    N_NODES,
    PFC_CEILING,
    SOH_MIN,
    SiteAssumptions,
    build_fleet,
    eda_payload,
    fit_risk_model,
    run_controller,
    site_impact,
)

st.set_page_config(page_title="CoreWeir — Cross-Layer AI Control", layout="wide", initial_sidebar_state="collapsed")

# Okabe-Ito colors stay distinct under common color-vision deficiencies; every status also has an icon.
OK, WARN, BAD, BLUE, SKY, INK, MUTED = "#009E73", "#E69F00", "#D55E00", "#0072B2", "#56B4E9", "#0B1F44", "#5B6B7B"
ACCENT = "#124191"
SOH_SCALE = [[0.0, BAD], [0.6, WARN], [1.0, OK]]

STEPS = {
    "normal": ("1 · Normal load", False, False),
    "burst": ("2 · Burst + optical fault", True, False),
    "gpu": ("3 · Worn GPUs", True, False),
    "offline": ("4 · Controller link lost", True, True),
    "impact": ("5 · Yearly impact", True, False),
}

st.markdown(
    f"""
<style>
.block-container {{padding-top: 3.4rem; padding-bottom: 1rem; max-width: 1500px;}}
html, body, [class*="css"] {{font-variant-numeric: tabular-nums;}}
.hero {{display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;
  background: linear-gradient(110deg, {INK} 0%, {ACCENT} 60%, {BLUE} 100%); border-radius: 14px;
  padding: 12px 22px; color: white; margin-bottom: 12px;}}
.hero .name {{font-size: 1.7rem; font-weight: 800; letter-spacing: -0.5px;}}
.hero .sub {{font-size: 0.95rem; opacity: 0.88;}}
.tag {{display: inline-block; border: 1px solid rgba(255,255,255,0.35); border-radius: 999px;
  padding: 2px 10px; margin-left: 6px; font-size: 0.78rem;}}
.narr {{border-left: 4px solid {ACCENT}; background: #EEF3FA; border-radius: 8px; padding: 10px 14px;
  font-size: 1.05rem; color: {INK}; margin: 4px 0 12px 0;}}
.kpi {{border-radius: 12px; padding: 12px 14px; background: #F4F6F9; border-top: 5px solid {OK}; height: 100%;}}
.kpi .lbl {{font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.6px; color: {MUTED};}}
.kpi .before {{font-size: 1.05rem; color: {BAD}; text-decoration: line-through; margin-right: 6px;}}
.kpi .same {{font-size: 0.9rem; color: {MUTED}; margin-right: 6px;}}
.kpi .after {{font-size: 2rem; font-weight: 800; color: {INK}; line-height: 1.15;}}
.kpi .sub {{font-size: 0.8rem; color: {MUTED};}}
.verdicts {{display: flex; gap: 8px; flex-wrap: wrap; margin: 10px 0 4px 0;}}
.chip {{border-radius: 999px; padding: 4px 12px; font-size: 0.85rem; border: 1.5px solid; background: white;}}
.chip.pass {{border-color: {OK}; color: #00694D;}} .chip.fail {{border-color: {BAD}; color: #A34400;}}
.chip.sel {{background: {OK}; color: white; font-weight: 700;}}
.plan {{border-radius: 12px; padding: 10px 14px; margin-bottom: 8px; background: #FAFBFC; border: 2px solid #E3E8EE;}}
.plan.pass {{border-color: {OK};}} .plan.fail {{border-color: {BAD};}}
.plan.sel {{background: #E8F6F1; box-shadow: 0 0 0 3px rgba(0,158,115,0.25);}}
.plan .title {{font-weight: 700; color: {INK};}}
.plan .why {{font-size: 0.86rem; color: #A34400;}}
.plan .stats {{font-size: 0.86rem; color: #33414F;}}
.tile {{border-radius: 14px; padding: 16px; color: white; height: 100%;}}
.tile .big {{font-size: 2rem; font-weight: 800; line-height: 1.1;}}
.tile .lbl {{opacity: 0.92; font-size: 0.85rem;}}
</style>
<div class="hero">
  <div><div class="name">CoreWeir</div>
  <div class="sub">Cross-layer control for AI network fabrics <b>and</b> GPU clusters.</div></div>
  <div><span class="tag">Fabric LP</span><span class="tag">GPU SoH</span>
  <span class="tag">CUDA Green Contexts</span><span class="tag">SR Linux · Infinera 800G · EDA</span></div>
</div>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model():
    return fit_risk_model()


@st.cache_data
def get_fleet(degraded_share: float):
    return build_fleet(get_model(), degraded_share=degraded_share)


# ---------------------------------------------------------------------------
# Controls: scenario bar (main) + advanced settings (sidebar)
# ---------------------------------------------------------------------------
st.session_state.setdefault("step", "normal")


def set_step(step: str) -> None:
    st.session_state.step = step


for col, (sid, (label, _, _)) in zip(st.columns(len(STEPS)), STEPS.items()):
    col.button(label, key=f"step_{sid}", on_click=set_step, args=(sid,), width="stretch",
               type="primary" if st.session_state.step == sid else "secondary")
step = st.session_state.step
_, burst, offline = STEPS[step]

with st.sidebar:
    st.header("Advanced settings")
    k = st.slider("GPUs for synchronous training", 16, 112, 64, step=8, key="k")
    ckpt = st.slider("Checkpoint interval (min)", 15, 120, 60, step=15)
    crash_limit = st.slider("Max 24 h crash risk", 0.05, 0.60, 0.35, step=0.05)
    degraded = st.slider("Share of worn GPUs in fleet", 0.0, 0.30, 0.12, step=0.02)
    comm_share = st.slider("AllReduce share of step time", 0.05, 0.6, COMM_SHARE, step=0.05)
    st.subheader("Site (yearly impact)")
    site = SiteAssumptions(
        gpus=int(st.number_input("Site GPUs", 128, 100_000, 1024, step=128)),
        wue_l_per_kwh=st.slider("Cooling water (L/kWh)", 0.0, 2.5, 1.5, step=0.1),
        eur_per_gpu_h=st.slider("Value of a GPU-hour (€)", 0.5, 6.0, 2.2, step=0.1),
        burst_duty=st.slider("Share of year with bursts", 0.0, 1.0, 0.25, step=0.05),
    )

fleet = get_fleet(degraded)
model = get_model()
try:
    run = run_controller(fleet, burst=burst, offline=offline, k=k, crash_limit=crash_limit,
                         ckpt_min=ckpt, comm_share=comm_share)
except RuntimeError as err:
    st.error(f"🛑 {err} Lower the job size or raise the crash-risk limit in the sidebar.")
    st.stop()
impact = site_impact(run, site)
base, sel = run.baseline, run.selected

# ---------------------------------------------------------------------------
# Summary banner (computed live from the current scenario)
# ---------------------------------------------------------------------------
NARRATION = {
    "normal": f"Normal load: {DEMAND_GBPS[False]:.0f} Gbps between GPU pods. The static route peaks at "
              f"{base.route.peak_load:.0%}, below the {PFC_CEILING:.0%} limit.",
    "burst": f"A {DEMAND_GBPS[True]:.0f} Gbps training burst hits an optical trunk degraded to 110 Gbps. "
             f"The static route hits {base.route.peak_load:.1%} and pauses {base.route.paused_share:.0%} of traffic. "
             f"CoreWeir splits traffic across three paths at {sel.route.peak_load:.1%} in {run.routes['lp'].solve_ms:.0f} ms.",
    "gpu": f"First-fit scheduling puts {base.placement.n_below_soh} worn GPUs on the {k}-GPU training job: "
           f"{base.placement.crash_prob:.0%} 24 h crash risk. CoreWeir selects the healthiest GPUs: "
           f"{sel.placement.crash_prob:.0%}.",
    "offline": f"Central controller link lost. CoreWeir falls back to local switch WCMP weights: "
               f"peak {sel.route.peak_load:.1%}, {sel.route.paused_share:.0%} traffic paused, healthy GPUs kept.",
    "impact": f"For a {site.gpus:,}-GPU site, wasted compute drops from {impact['baseline_waste']:.1%} to "
              f"{impact['new_waste']:.1%}: {impact['saved_mwh']:,.0f} MWh and "
              f"{impact['saved_water_l'] / 1e6:,.2f} million litres of cooling water saved per year.",
}
st.markdown(f"<div class='narr'>{NARRATION[step]}</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# KPI row + safety-check verdict strip
# ---------------------------------------------------------------------------
def kpi(col, label: str, before: str, after: str, sub: str, good: bool) -> None:
    col.markdown(
        f"""<div class="kpi" style="border-top-color:{OK if good else BAD}"><div class="lbl">{label}</div>
        <div>{f'<span class="before" aria-label="before">{before}</span>' if before != after else '<span class="same">unchanged</span>'}
        <span class="after">{'✓' if good else '✕'} {after}</span></div><div class="sub">{sub}</div></div>""",
        unsafe_allow_html=True,
    )


c1, c2, c3, c4 = st.columns(4)
kpi(c1, "Peak link load", f"{base.route.peak_load:.1%}", f"{sel.route.peak_load:.1%}",
    f"limit {PFC_CEILING:.0%} · {DEMAND_GBPS[burst]:.0f} Gbps demand", sel.route.peak_load <= PFC_CEILING)
kpi(c2, "Traffic paused", f"{base.route.paused_share:.1%}", f"{sel.route.paused_share:.1%}",
    f"mean path delay {sel.route.mean_latency_ms:.2f} ms", sel.route.paused_share == 0)
kpi(c3, "Training crash risk (24 h)", f"{base.placement.crash_prob:.1%}", f"{sel.placement.crash_prob:.1%}",
    f"{k} GPUs · weakest SoH {base.placement.min_soh:.0f}% → {sel.placement.min_soh:.0f}%",
    sel.placement.crash_prob <= crash_limit)
kpi(c4, "Wasted compute now", f"{base.wasted_share:.1%}", f"{sel.wasted_share:.1%}",
    f"{'local fallback' if offline else 'via Nokia EDA'} · decided in {run.total_ms:.0f} ms", True)

chips = "".join(
    f"<span class='chip {'pass' if c.passed else 'fail'}{' sel' if c is sel else ''}'>"
    f"{'★' if c is sel else ('✓' if c.passed else '✕')} {c.label.split(':')[0]}</span>"
    for c in run.checks
)
st.markdown(f"<div class='verdicts'><b style='color:{MUTED};font-size:0.85rem;padding-top:5px'>Safety check:</b>{chips}</div>",
            unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------
POS = {
    "GPU-Pod-A": (0, 0.5), "Leaf-01": (1, 0.85), "Leaf-02": (1, 0.15),
    "Opt-800G-Pri": (2, 1.05), "Spine-SRLinux": (2, 0.5), "Opt-800G-Prot": (2, -0.05), "GPU-Pod-B": (3, 0.5),
}


def load_color(load: float) -> str:
    return BAD if load > PFC_CEILING else (WARN if load > 0.6 else OK)


def fabric_fig(route, title: str) -> go.Figure:
    fig = go.Figure()
    demand = sum(f for (u, _), f in route.flows_gbps.items() if u == "GPU-Pod-A")
    for (u, v), flow in route.flows_gbps.items():
        (x0, y0), (x1, y1) = POS[u], POS[v]
        load, active = route.loads[(u, v)], flow > 1e-6
        fig.add_trace(go.Scatter(
            x=[x0, x1], y=[y0, y1], mode="lines", hoverinfo="text",
            line=dict(width=2 + 16 * flow / demand if active else 1.5, color=load_color(load) if active else "#C9D1DA",
                      dash="solid" if active else "dot"),
            text=f"{u} → {v}<br>{flow:.1f} / {route.capacities_gbps[(u, v)]:.0f} Gbps ({load:.1%})",
        ))
        if active:
            mark = "⚠ " if load > PFC_CEILING else ""
            fig.add_annotation(x=(x0 + x1) / 2, y=(y0 + y1) / 2, text=f"<b>{mark}{load:.0%}</b>", showarrow=False,
                               bgcolor="white", bordercolor=load_color(load), borderwidth=2,
                               font=dict(color=INK, size=13))
    fig.add_trace(go.Scatter(
        x=[p[0] for p in POS.values()], y=[p[1] for p in POS.values()], mode="markers+text",
        marker=dict(size=30, color=INK, line=dict(color="white", width=2)),
        text=list(POS), textposition="bottom center", textfont=dict(size=12, color=INK), hoverinfo="skip",
    ))
    fig.update_layout(title=dict(text=title, font=dict(size=17)), showlegend=False, height=370,
                      margin=dict(l=10, r=10, t=50, b=10), plot_bgcolor="white",
                      xaxis=dict(visible=False, range=[-0.35, 3.35]), yaxis=dict(visible=False, range=[-0.35, 1.3]))
    return fig


def panel_network() -> None:
    a, b = st.columns(2)
    icon = "✕" if base.route.peak_load > PFC_CEILING else "✓"
    a.plotly_chart(fabric_fig(base.route, f"{icon} Static route baseline — peak {base.route.peak_load:.1%}"),
                   width="stretch", key="fab_base")
    b.plotly_chart(fabric_fig(sel.route, f"✓ {sel.route.label} — peak {sel.route.peak_load:.1%}"),
                   width="stretch", key="fab_sel")
    with st.expander("Link-by-link load for every routing option"):
        names = [f"{u}→{v}" for u, v in base.route.loads]
        bars = go.Figure()
        for rid, color in (("ospf", BAD), ("lp", OK), ("wcmp", BLUE)):
            r = run.routes[rid]
            bars.add_bar(name=r.label, x=names, y=[100 * v for v in r.loads.values()], marker_color=color)
        bars.add_hline(y=100 * PFC_CEILING, line_dash="dash", line_color=BAD,
                       annotation_text="80% lossless limit (RoCEv2 PFC)", annotation_position="top left")
        bars.update_layout(barmode="group", height=330, yaxis_title="Link load (%)", margin=dict(t=30, b=10),
                           legend=dict(orientation="h", y=1.15))
        st.plotly_chart(bars, width="stretch", key="bars")


def soh_heatmap(plan, title: str) -> go.Figure:
    z = fleet["soh"].to_numpy().reshape(N_NODES, GPUS_PER_NODE).T
    text = fleet["gpu"].to_numpy().reshape(N_NODES, GPUS_PER_NODE).T
    fig = go.Figure(go.Heatmap(
        z=z, x=[f"n{n:02d}" for n in range(N_NODES)], y=[f"g{s}" for s in range(GPUS_PER_NODE)],
        zmin=50, zmax=100, colorscale=SOH_SCALE, text=text, xgap=2, ygap=2,
        hovertemplate="%{text}<br>SoH %{z:.1f}%<extra></extra>", colorbar=dict(title="SoH %", thickness=12),
    ))
    chosen = fleet.iloc[plan.gpu_idx]
    bad = chosen[chosen["soh"] < SOH_MIN]
    for df, symbol, size in ((chosen, "circle-open", 13), (bad, "x-thin-open", 15)):
        fig.add_trace(go.Scatter(x=[f"n{n:02d}" for n in df["node"]], y=[f"g{s}" for s in df["slot"]], mode="markers",
                                 marker=dict(symbol=symbol, size=size, color=INK, line=dict(width=2.5, color=INK)),
                                 hoverinfo="skip"))
    fig.update_layout(title=dict(text=title, font=dict(size=16)), height=310, showlegend=False,
                      margin=dict(l=10, r=10, t=50, b=10), xaxis_title="Node (Pod A n00–n07 · Pod B n08–n15)")
    return fig


def panel_gpu() -> None:
    st.caption("○ GPU on the training job · ✕ worn GPU (SoH below 85%) on the training job")
    a, b = st.columns(2)
    for col, plan, icon in ((a, base.placement, "✕"), (b, sel.placement, "✓")):
        col.plotly_chart(soh_heatmap(plan, f"{icon} {plan.label}: crash risk {plan.crash_prob:.1%}"),
                         width="stretch", key=f"heat_{plan.plan_id}")
    with st.expander("How State of Health is estimated"):
        a, b = st.columns([3, 2])
        scatter = go.Figure(go.Scatter(
            x=fleet["temp_headroom_c"], y=fleet["ecc_rate_log"], mode="markers", text=fleet["gpu"],
            marker=dict(size=8 + 30 * fleet["p7"], color=fleet["soh"], cmin=50, cmax=100, colorscale=SOH_SCALE,
                        line=dict(width=0.5, color=INK)),
            hovertemplate="%{text}<br>headroom %{x:.1f} °C<br>ECC log-rate %{y:.2f}<extra></extra>",
        ))
        scatter.update_layout(title="Temperature headroom vs memory-error rate (size = fault risk)", height=340,
                              xaxis_title="Headroom to throttle temperature (°C)",
                              yaxis_title="log(1 + corrected ECC errors/day)", margin=dict(t=50, b=10))
        a.plotly_chart(scatter, width="stretch", key="scatter")
        with b:
            st.markdown(f"**SoH = 100 × (1 − predicted 7-day fault probability).** Logistic regression on 5 wear "
                        f"signals. Trained on {model.n_train_gpus} GPUs, tested on {model.n_test_gpus} disjoint GPUs.")
            m1, m2, m3 = st.columns(3)
            m1.metric("AUROC", f"{model.auroc:.3f}")
            m2.metric("Brier", f"{model.brier:.3f}")
            m3.metric("Fault rate", f"{model.base_rate:.1%}")
            st.caption("Seeded reference fleet: scores check end-to-end calibration; fit on live DCGM / NVML data in production.")
            # Plotly, not st.bar_chart: Altair fails to import on Python 3.14.
            coef = go.Figure(go.Bar(x=[abs(c) for c in model.coefficients.values()], y=list(model.coefficients),
                                    orientation="h", marker_color=BLUE))
            coef.update_layout(title="|weight| per standardized signal", height=220,
                               margin=dict(t=40, b=10, l=10, r=10))
            st.plotly_chart(coef, width="stretch", key="coef")


def panel_twin() -> None:
    st.markdown("Each candidate plan (route **+** GPU placement) is checked on a digital twin first. "
                "Unsafe plans never reach a live switch or GPU.")
    left, right = st.columns([3, 2])
    with left:
        for c in run.checks:
            cls = ("pass" if c.passed else "fail") + (" sel" if c is sel else "")
            badge = "SELECTED" if c is sel else ("PASS" if c.passed else "BLOCKED")
            why = "".join(f"<div class='why'>• {r}</div>" for r in c.reasons)
            st.markdown(
                f"""<div class="plan {cls}"><div class="title">{badge} — {c.label}</div>
                <div class="stats">peak {c.route.peak_load:.1%} · paused {c.route.paused_share:.1%} ·
                crash risk {c.placement.crash_prob:.1%} · worn GPUs on job {c.placement.n_below_soh} ·
                wasted {c.wasted_share:.2%} · {'needs controller' if c.needs_controller else 'runs on switches'}</div>
                {why}</div>""",
                unsafe_allow_html=True,
            )
    with right:
        st.markdown("**Change set sent to the network (dry run)**")
        st.code(json.dumps(eda_payload(run, fleet), indent=2)[:2500], language="json")


def tile(col, big: str, label: str, color: str) -> None:
    col.markdown(f"<div class='tile' style='background:{color}'><div class='big'>{big}</div>"
                 f"<div class='lbl'>{label}</div></div>", unsafe_allow_html=True)


def panel_impact() -> None:
    t1, t2, t3, t4 = st.columns(4)
    tile(t1, f"{impact['saved_mwh']:,.0f} MWh", "electricity saved per year", ACCENT)
    tile(t2, f"{impact['saved_water_l'] / 1e6:,.2f} M L", f"cooling water saved per year ({site.wue_l_per_kwh} L/kWh)", BLUE)
    tile(t3, f"€{impact['saved_eur'] / 1e6:,.2f} M", "value of recovered GPU-hours per year", "#00785A")
    tile(t4, f"{impact['saved_gpu_h'] / 1e3:,.0f} k", "GPU-hours freed per year", INK)
    st.write("")
    a, b = st.columns([3, 2])
    parts_b, parts_n = impact["parts_baseline"], impact["parts_new"]
    fig = go.Figure()
    fig.add_bar(name="Baseline", y=list(parts_b), x=[100 * v for v in parts_b.values()], orientation="h",
                marker_color=BAD, text=[f"{100 * v:.1f}%" for v in parts_b.values()], textposition="outside")
    fig.add_bar(name="CoreWeir", y=list(parts_n), x=[100 * v for v in parts_n.values()], orientation="h",
                marker_color=OK, text=[f"{100 * v:.1f}%" for v in parts_n.values()], textposition="outside")
    fig.update_layout(title="Where compute is wasted (% of GPU-hours per year)", barmode="group", height=300,
                      xaxis_title="% of GPU-hours", margin=dict(t=50, b=10), legend=dict(orientation="h", y=1.18))
    a.plotly_chart(fig, width="stretch", key="waste")
    with b:
        st.success(f"Moving {site.nordic_shift_share:.0%} of site energy (batch jobs) to free-air Nordic hubs "
                   f"avoids another ~{impact['nordic_water_l'] / 1e6:,.1f} M L of evaporative water per year.")
        st.caption(f"Assumptions (sidebar): bursts {site.burst_duty:.0%} of the year, AllReduce {comm_share:.0%} of "
                   f"step time, {site.kw_per_gpu} kW per GPU all-in. Idle GPUs during stalls count at full power, "
                   f"so the energy figure is an upper bound.")


PANELS = {"normal": panel_network, "burst": panel_network, "gpu": panel_gpu, "offline": panel_twin,
          "impact": panel_impact}
PANELS[step]()
