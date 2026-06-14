"""Streamlit dashboard for the 2026 World Cup predictor.

Six tabs:
  * Fixtures & Results — every WC fixture with the model's call vs the real result.
  * Match Predictor   — W/D/L odds, expected goals, scoreline grid for any pairing.
  * Trophy Odds       — Monte Carlo per-team probabilities + a bar chart.
  * Predicted Bracket — the model's single best-guess bracket as a two-sided graphic.
  * Group Tables      — simulated group standings and qualification odds.
  * Match Preview     — the LLM-written preview (falls back to the stats table
                        when no API key is configured).

Deployable free on Streamlit Community Cloud: push the repo, point the app at
`app.py`, and add ANTHROPIC_API_KEY in the app secrets if you want previews.
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from data import load_results, training_frame, world_cup_2026
from flags import with_flag
from model import DixonColes
from simulate import TournamentSimulator

st.set_page_config(page_title="2026 World Cup Predictor", page_icon="⚽", layout="wide")

AS_OF = "2026-06-14"

# --------------------------------------------------------------------------- #
# Global styling
# --------------------------------------------------------------------------- #
NAVY, GREEN, GOLD = "#0f1f3a", "#0b8c5a", "#e0a423"
st.markdown(f"""
<style>
  .block-container {{ padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1400px; }}
  /* Hero banner */
  .hero {{
    background: linear-gradient(110deg, {NAVY} 0%, #123a5e 45%, {GREEN} 100%);
    border-radius: 16px; padding: 22px 28px; margin-bottom: 18px; color: #fff;
    box-shadow: 0 8px 24px rgba(15,31,58,.18);
  }}
  .hero h1 {{ margin: 0; font-size: 30px; font-weight: 800; letter-spacing: -.01em; }}
  .hero p {{ margin: 6px 0 0; color: #c9d7ea; font-size: 13.5px; }}
  .chips {{ display: flex; flex-wrap: wrap; gap: 10px; margin-top: 16px; }}
  .chip {{
    background: rgba(255,255,255,.10); border: 1px solid rgba(255,255,255,.18);
    border-radius: 999px; padding: 6px 14px; font-size: 12.5px; color: #eaf1fb;
    backdrop-filter: blur(2px);
  }}
  .chip b {{ color: #fff; }}
  .chip .g {{ color: {GOLD}; font-weight: 700; }}
  /* Metric cards */
  [data-testid="stMetric"] {{
    background: #fff; border: 1px solid #e6ecf4; border-radius: 12px;
    padding: 12px 16px; box-shadow: 0 1px 3px rgba(15,31,58,.05);
  }}
  [data-testid="stMetricValue"] {{ font-size: 26px; font-weight: 800; color: {NAVY}; }}
  [data-testid="stMetricLabel"] {{ color: #64748b; }}
  /* Tabs */
  .stTabs [data-baseweb="tab-list"] {{ gap: 4px; }}
  .stTabs [data-baseweb="tab"] {{
    background: #eef2f8; border-radius: 9px 9px 0 0; padding: 9px 16px; font-weight: 600;
  }}
  .stTabs [aria-selected="true"] {{ background: {GREEN} !important; color: #fff !important; }}
  /* Probability bar */
  .pbar {{ display:flex; height: 30px; border-radius: 8px; overflow:hidden;
    font-size: 12px; font-weight: 700; color:#fff; margin: 6px 0 2px; }}
  .pbar div {{ display:flex; align-items:center; justify-content:center; white-space:nowrap; }}
  .plegend {{ display:flex; gap:18px; font-size:12px; color:#475569; margin-bottom:10px; }}
  .plegend i {{ width:11px; height:11px; border-radius:3px; display:inline-block; margin-right:5px; }}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Cached heavy objects
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Loading match data…")
def get_data():
    return load_results()


@st.cache_resource(show_spinner="Fitting the Dixon-Coles model…")
def get_model(as_of: str):
    raw = get_data()
    return DixonColes.fit(training_frame(raw, as_of=as_of), as_of=as_of)


@st.cache_resource(show_spinner="Reading the 2026 fixtures…")
def get_tournament():
    return world_cup_2026(get_data())


@st.cache_data(show_spinner="Simulating 10,000 tournaments…")
def get_simulation(as_of: str, n_sims: int):
    model = get_model(as_of)
    tour = get_tournament()
    sim = TournamentSimulator(model, tour, n_sims=n_sims, seed=42)
    res = sim.run()
    return res.probs, res.group_tables, res.bracket


# --------------------------------------------------------------------------- #
# Sidebar + hero header
# --------------------------------------------------------------------------- #
model = get_model(AS_OF)
tour = get_tournament()
teams = sorted(tour.team_group)

with st.sidebar:
    st.markdown("### ⚙️ Model")
    st.metric("Home advantage", f"{model.home_adv:.3f}")
    st.metric("Dixon-Coles ρ", f"{model.rho:.3f}")
    st.caption("Held-out backtest (walk-forward CV): RPS ≈ 0.167 vs 0.228 base rate.")
    st.divider()
    n_sims = st.select_slider("Simulations", options=[2000, 5000, 10000, 20000], value=10000)
    st.caption("More simulations → smoother probabilities, slower refresh.")

# Live numbers for the hero chips.
from fixtures import accuracy as _accuracy, fixtures_table as _fixtures_table

_probs, _gtab, _bracket = get_simulation(AS_OF, n_sims)
_fav = _probs.iloc[0]
_acc = _accuracy(_fixtures_table(model, tour))
_played_chip = (
    f"<span class='chip'>📅 {_acc['played']} played · "
    f"<span class='g'>{_acc['hit_rate']*100:.0f}% called right</span></span>"
    if _acc["played"] else "<span class='chip'>📅 tournament not yet started</span>"
)

st.markdown(f"""
<div class="hero">
  <h1>⚽ 2026 FIFA World Cup — Predictor &amp; Simulator</h1>
  <p>Time-weighted Dixon-Coles Poisson model · {n_sims:,} Monte-Carlo tournaments · live as of {AS_OF}</p>
  <div class="chips">
    <span class="chip">🏆 Favourite: <b>{with_flag(_fav['team'])}</b> <span class="g">{_fav['win_cup']*100:.0f}%</span></span>
    <span class="chip">🗺️ Predicted champion: <b>{with_flag(_bracket['champion'])}</b></span>
    {_played_chip}
    <span class="chip">🎯 Held-out RPS <span class="g">0.167</span></span>
  </div>
</div>
""", unsafe_allow_html=True)

tab_fix, tab_pred, tab_trophy, tab_bracket, tab_groups, tab_preview = st.tabs(
    ["📅 Fixtures & Results", "🎯 Match Predictor", "🏆 Trophy Odds",
     "🗺️ Predicted Bracket", "📊 Group Tables", "📝 Match Preview"]
)


# --------------------------------------------------------------------------- #
# Tab 0 — Fixtures & Results (predictions vs reality)
# --------------------------------------------------------------------------- #
with tab_fix:
    from fixtures import accuracy, fixtures_table, knockout_table

    fx = fixtures_table(model, tour)
    acc = accuracy(fx)
    c1, c2, c3 = st.columns(3)
    c1.metric("Matches played", acc["played"])
    c2.metric("Model called correctly", acc["hits"])
    c3.metric("Hit rate", "—" if acc["played"] == 0 else f"{acc['hit_rate']*100:.0f}%")

    show_played = st.toggle("Show only upcoming fixtures", value=False)
    view = fx if not show_played else fx[fx["result"].isna()]

    disp = pd.DataFrame({
        "Date": view["date"].astype(str),
        "Grp": view["group"],
        "Match": view["home"].map(with_flag) + "  v  " + view["away"].map(with_flag),
        "Home %": (view["p_home"] * 100).round(0),
        "Draw %": (view["p_draw"] * 100).round(0),
        "Away %": (view["p_away"] * 100).round(0),
        "Pred": view["pred_score"],
        "Pick": view["pick"].map(lambda t: with_flag(t) if t != "Draw" else "Draw"),
        "Result": view["result"].fillna("—"),
        "Call": view["hit"].map({True: "✓", False: "✗"}).fillna(""),
    })

    def _row_style(row):
        if row["Call"] == "✓":
            return ["background-color: #dcfce7"] * len(row)
        if row["Call"] == "✗":
            return ["background-color: #fee2e2"] * len(row)
        return [""] * len(row)

    st.dataframe(
        disp.style.apply(_row_style, axis=1),
        use_container_width=True, hide_index=True, height=560,
    )
    st.caption("Green = the model's pick (its most-likely outcome) matched the real result; "
               "red = missed. Percentages are the model's pre-match win/draw/loss odds.")

    # --- Predicted knockout stage (from the best-guess bracket) --- #
    st.divider()
    _p, _g, bracket = get_simulation(AS_OF, n_sims)
    st.subheader(f"Predicted knockout stage → champions: {with_flag(bracket['champion'])}")
    ko = knockout_table(model, bracket)
    kdisp = pd.DataFrame({
        "Stage": ko["stage"],
        "Match": ko["home"].map(with_flag) + "  v  " + ko["away"].map(with_flag),
        "Home %": (ko["p_home"] * 100).round(0),
        "Draw %": (ko["p_draw"] * 100).round(0),
        "Away %": (ko["p_away"] * 100).round(0),
        "Pred": ko["pred_score"],
        "Advances ▶": ko["advances"].map(with_flag),
    })
    st.dataframe(kdisp, use_container_width=True, hide_index=True, height=560)
    st.caption("The model's projected knockout matchups from the best-guess bracket — "
               "'Advances ▶' is the side it expects to win. These are predictions only "
               "(no games played yet). The 🗺️ Predicted Bracket tab shows the full bracket graphic.")


# --------------------------------------------------------------------------- #
# Tab 1 — Match Predictor
# --------------------------------------------------------------------------- #
with tab_pred:
    c1, c2, c3 = st.columns([2, 2, 1])
    home = c1.selectbox("Home / Team A", teams, index=teams.index("Brazil"),
                        format_func=with_flag)
    away = c2.selectbox("Away / Team B", teams, index=teams.index("Morocco"),
                        format_func=with_flag)
    neutral = c3.toggle("Neutral venue", value=True)

    if home == away:
        st.warning("Pick two different teams.")
    else:
        pred = model.predict(home, away, neutral=neutral)
        ph, pdr, pa = pred["p_home"] * 100, pred["p_draw"] * 100, pred["p_away"] * 100

        # Stacked win/draw/loss probability bar.
        def _seg(pct, color, label):
            txt = f"{label} {pct:.0f}%" if pct >= 9 else ""
            return f"<div style='width:{pct}%;background:{color}'>{txt}</div>"
        st.markdown(
            "<div class='pbar'>"
            + _seg(ph, GREEN, with_flag(home))
            + _seg(pdr, "#94a3b8", "Draw")
            + _seg(pa, NAVY, with_flag(away))
            + "</div>"
            "<div class='plegend'>"
            f"<span><i style='background:{GREEN}'></i>{with_flag(home)} win</span>"
            f"<span><i style='background:#94a3b8'></i>Draw</span>"
            f"<span><i style='background:{NAVY}'></i>{with_flag(away)} win</span>"
            "</div>",
            unsafe_allow_html=True,
        )

        m1, m2, m3 = st.columns(3)
        m1.metric(f"{with_flag(home)} win", f"{ph:.1f}%")
        m2.metric("Draw", f"{pdr:.1f}%")
        m3.metric(f"{with_flag(away)} win", f"{pa:.1f}%")

        m4, m5, m6 = st.columns(3)
        m4.metric(f"{with_flag(home)} xG", f"{pred['xg_home']:.2f}")
        m5.metric(f"{with_flag(away)} xG", f"{pred['xg_away']:.2f}")
        m6.metric("Likeliest score", f"{pred['ml_score'][0]}–{pred['ml_score'][1]}")

        # Scoreline heatmap
        grid = model.score_matrix(home, away, neutral=neutral, max_goals=6)
        gdf = pd.DataFrame(
            [{"home_goals": i, "away_goals": j, "prob": grid[i, j]}
             for i in range(7) for j in range(7)]
        )
        heat = (
            alt.Chart(gdf)
            .mark_rect()
            .encode(
                x=alt.X("away_goals:O", title=f"{away} goals"),
                y=alt.Y("home_goals:O", title=f"{home} goals", sort="descending"),
                color=alt.Color("prob:Q", title="P", scale=alt.Scale(scheme="blues")),
                tooltip=[alt.Tooltip("prob:Q", format=".3f")],
            )
            .properties(height=320, title="Scoreline probabilities")
        )
        st.altair_chart(heat, use_container_width=True)


# --------------------------------------------------------------------------- #
# Tab 2 — Trophy Odds
# --------------------------------------------------------------------------- #
with tab_trophy:
    probs, group_tables, _bracket = get_simulation(AS_OF, n_sims)
    st.subheader("Who wins the World Cup?")

    top = probs.head(20).copy()
    top["label"] = top["team"].map(with_flag)
    base = alt.Chart(top).encode(
        x=alt.X("win_cup:Q", title="P(win the cup)", axis=alt.Axis(format="%")),
        y=alt.Y("label:N", sort="-x", title=None),
    )
    bars = base.mark_bar(cornerRadiusEnd=4).encode(
        color=alt.Color("win_cup:Q", scale=alt.Scale(scheme="yellowgreen"), legend=None),
        tooltip=["team", alt.Tooltip("win_cup:Q", format=".1%")],
    )
    labels = base.mark_text(align="left", dx=4, color="#334155", fontSize=11).encode(
        text=alt.Text("win_cup:Q", format=".1%")
    )
    chart = (bars + labels).properties(height=560, title="Top 20 — trophy odds")
    st.altair_chart(chart, use_container_width=True)

    show = probs.copy()
    show["team"] = show["team"].map(with_flag)
    pct_cols = ["win_group", "advance_top2", "reach_R16", "reach_QF",
                "reach_SF", "reach_final", "win_cup"]
    for c in pct_cols:
        show[c] = (show[c] * 100).round(1)
    st.dataframe(
        show[["team", "group"] + pct_cols].rename(columns={
            "win_group": "Win group %", "advance_top2": "Top 2 %",
            "reach_R16": "R16 %", "reach_QF": "QF %", "reach_SF": "SF %",
            "reach_final": "Final %", "win_cup": "Win cup %",
        }),
        use_container_width=True, hide_index=True, height=480,
    )


# --------------------------------------------------------------------------- #
# Tab 3 — Predicted Bracket
# --------------------------------------------------------------------------- #
with tab_bracket:
    import streamlit.components.v1 as components
    from bracket_view import BRACKET_PX_HEIGHT, bracket_html

    _probs, _gt, bracket = get_simulation(AS_OF, n_sims)
    st.subheader(f"The model's predicted bracket — champions: {bracket['champion']}")
    st.caption(
        "Single best-guess bracket: each group's projected top two (plus the eight best "
        "third-placed teams) advance into the **real 2026 knockout draw**, then the model's "
        "favourite wins each tie. Percentages are each side's win probability for that match. "
        "This is the most-likely path, not a probability forecast — see the Trophy Odds tab for those."
    )
    components.html(bracket_html(bracket), height=BRACKET_PX_HEIGHT, scrolling=True)


# --------------------------------------------------------------------------- #
# Tab 4 — Group Tables
# --------------------------------------------------------------------------- #
with tab_groups:
    probs, group_tables, _bracket = get_simulation(AS_OF, n_sims)
    st.subheader("Simulated group standings")
    st.caption("Average points and qualification probabilities across all simulations.")
    cols = st.columns(3)
    for i, (lbl, gt) in enumerate(sorted(group_tables.items())):
        with cols[i % 3]:
            st.markdown(f"**Group {lbl}**")
            disp = gt.copy()
            disp["team"] = disp["team"].map(with_flag)
            disp["avg_points"] = disp["avg_points"].round(2)
            for c in ["P(win group)", "P(top 2)", "P(3rd)"]:
                disp[c] = (disp[c] * 100).round(0).astype(int).astype(str) + "%"
            st.dataframe(disp.rename(columns={"team": "Team", "avg_points": "xPts"}),
                         use_container_width=True, hide_index=True)


# --------------------------------------------------------------------------- #
# Tab 5 — Match Preview (LLM)
# --------------------------------------------------------------------------- #
with tab_preview:
    from previews import build_stats, generate_preview, render_stats_table

    st.subheader("Auto-generated match preview")
    pc1, pc2, pc3 = st.columns([2, 2, 1])
    ph = pc1.selectbox("Home / Team A ", teams, index=teams.index("Spain"), key="ph")
    pa = pc2.selectbox("Away / Team B ", teams, index=teams.index("England"), key="pa")
    pn = pc3.toggle("Neutral venue", value=True, key="pn")

    if ph == pa:
        st.warning("Pick two different teams.")
    elif st.button("Generate preview", type="primary"):
        stats = build_stats(model, ph, pa, neutral=pn)
        left, right = st.columns([1, 2])
        with left:
            st.markdown("**Model numbers**")
            st.code(render_stats_table(stats), language=None)
        with right:
            st.markdown("**Preview**")
            try:
                with st.spinner("Writing preview…"):
                    st.write(generate_preview(stats))
            except RuntimeError as e:
                st.info(f"{e}\n\nShowing the model's numbers above — set "
                        "`ANTHROPIC_API_KEY` in the environment or Streamlit secrets "
                        "to enable written previews.")
