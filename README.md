# ⚽ 2026 FIFA World Cup — Match Predictor & Tournament Simulator

An end-to-end, Python football-forecasting pipeline that:

1. **Predicts any match** — win/draw/loss odds, expected goals, and the likeliest scoreline.
2. **Simulates the whole 48-team tournament** — Monte Carlo across the group stage and
   knockout bracket to get each team's odds of advancing, reaching the final, and lifting
   the trophy.
3. **Writes match previews with an LLM** — short, model-grounded previews via the Anthropic
   API, with stats and prose kept cleanly separated.
4. **Ties it together in a Streamlit dashboard** — deployable free on Streamlit Cloud.

The forecasting core is a **time-weighted Dixon-Coles Poisson model**, and — crucially — it
is **backtested with walk-forward time-series cross-validation** so its accuracy is a measured
number, not a claim.

---

## Headline results

| | |
|---|---|
| **Held-out RPS** (primary metric) | **0.167** vs **0.228** for a base-rate prior — **27% better**, and ahead of both baselines in all 14 folds |
| **Held-out log-loss** | **0.859** vs 1.052 base rate |
| **Sanity checks** | home advantage **0.231** (≈0.25 expected), Dixon-Coles ρ **−0.059** (≈−0.04 expected) |
| **Top-rated sides** | Argentina, Spain, England, Brazil, Portugal, France, Colombia |
| **Trophy favourites** (10k sims, real bracket) | Argentina 22%, Spain 15%, England 10%, Brazil 9%, Portugal 6.5%, France 6% |

Ranked Probability Score (RPS) is the standard football-forecasting metric because W/D/L is an
*ordered* outcome — a draw sits between a home and away win — and RPS rewards probability mass
placed *near* the truth, not just on it.

---

## Live snapshot — group stage (as of 2026-06-14)

With the first 8 group matches played (scores fixed, rest re-simulated):

| | |
|---|---|
| **Model record** | called **5 / 8** correct (63%) — only misses were three June-13 draws/upsets (Switzerland and Brazil both held, Australia beat Turkey against the odds) |
| **Trophy odds now** | 🇦🇷 Argentina 23% · 🇪🇸 Spain 15% · 🏴 England 10% · 🇧🇷 Brazil 9% · 🇵🇹 Portugal 7% · 🇫🇷 France 6% |
| **Predicted champion** (chalk bracket) | 🇦🇷 Argentina, beating 🇪🇸 Spain in the final |

Re-run `data.load_results(refresh=True)` (or the dashboard) after each matchday and every number
above updates automatically.

---

## The model

For a match, expected goals are

```
mu (home goals) = exp( home_adv·[venue not neutral] + attack_home − defence_away )
nu (away goals) = exp(                                attack_away − defence_home )
```

with goals drawn from independent Poissons, corrected by the **Dixon-Coles low-score term
`τ(x, y; ρ)`** on the 0-0 / 1-0 / 0-1 / 1-1 cells (which fixes the well-known under-dispersion
of low scores). Each team carries an **attack** and **defence** rating.

Fitting details, all per spec:

- **Window:** matches from **2015-01-01** onward; teams with **< 12** matches in the window are
  dropped (iteratively, since dropping a team can push others below the threshold).
- **Recency weighting:** `weight = exp(−ln2 · age_days / 730)` — a ~2-year half-life, so recent
  form dominates.
- **Home advantage** applies **only** when `neutral == False`. Almost all World Cup games are
  neutral; the hosts (USA/Canada/Mexico) get it in their home matches.
- **MLE** via `scipy.optimize.minimize` (L-BFGS-B) with an **analytic gradient** (verified
  against finite differences to ~1e-6), so a full fit on ~10.6k matches takes ~1.3s. Attack
  ratings are centred for identifiability and a small ridge term is added for stability.

From the predicted score matrix the code derives P(home/draw/away), expected goals, and the
most-likely scoreline.

---

## Backtesting (why it's credible)

`backtest.py` runs **walk-forward cross-validation**: at each cut date it trains only on
matches *before* that date and scores the matches in the following window — never leaking the
future. It reports the model against two baselines (empirical base rate, and a fixed home-edge
prior) on **RPS** (primary) and **log-loss**. Establishing the baseline number first is what
makes any later enhancement provably worth keeping.

```bash
python backtest.py
```

---

## The simulator

`simulate.py` Monte Carlo–simulates the 2026 format — **12 groups of 4 → 12 winners + 12
runners-up + 8 best third-placed teams → Round of 32 → R16 → QF → SF → Final**:

- **Group stage** is sampled from each fixture's full Dixon-Coles score matrix and tabulated
  vectorised across all simulations at once; standings use FIFA tiebreakers
  (points → goal difference → goals for → drawing of lots).
- **Already-played matches are fixed to their real scores**, so the projection always reflects
  the tournament as it actually stands. Re-run after each matchday to update the odds.
- **The real 2026 knockout bracket.** The dataset doesn't store group letters, so
  `data.py` recovers FIFA's official labels (A–L) from each group's anchor team (Mexico→A,
  Canada→B, …) — the dataset's draw matches the December 2025 draw exactly. The simulator then
  wires up the **actual FIFA bracket** (matches 73–104): the real Round-of-32 pairings, and the
  **best-third allocation** (which third-placed group fills which slot) computed by a bipartite
  matching over each slot's official allowed-group set — equivalent to FIFA's 495-row lookup
  table, verified to admit a valid assignment for all 495 combinations. By construction no two
  same-group teams meet in the Round of 32.
- **Knockout** uses a precomputed 48×48 "P(i beats j)" matrix (draws resolved in
  extra-time/penalties, stronger side favoured), so each round resolves as one vectorised draw.
  10,000 full tournaments run in well under a second.

Sanity-checked: per-team probabilities conserve exactly across rounds (Σ win = 1, Σ finalists = 2,
Σ semi-finalists = 4, …, Σ knockout qualifiers = 32).

It also produces a **single best-guess "chalk" bracket** — each group's projected top two (plus the
eight best thirds) advance into the real draw and the favourite wins each tie — which the dashboard
renders as a classic two-sided World Cup bracket graphic (with the champion in the middle).

---

## LLM previews

`previews.py` keeps **stats and prose cleanly separated**: every number is computed by the model
in Python and handed to the LLM as a structured JSON payload; the LLM (Anthropic API, default
`claude-opus-4-8`, override with `PREVIEW_MODEL`) only writes the words. It never invents a stat,
score, or result. Without an API key the dashboard simply shows the audited stats table.

---

## Project layout

```
data.py        Load/cache the dataset, build the training window, reconstruct the 12 groups
model.py       Time-weighted Dixon-Coles Poisson model (fit + predict)
backtest.py    Walk-forward CV — RPS + log-loss vs baselines
simulate.py    Monte Carlo group + knockout tournament simulator
fixtures.py    Predictions for every real WC fixture + the model's call vs the result
previews.py    Anthropic LLM match previews (stats computed in Python, prose by the model)
bracket_view.py  Renders the predicted knockout bracket as a two-sided HTML/CSS graphic
app.py         Streamlit dashboard
data/          Cached results.csv
```

Data source: [martj42/international_results](https://github.com/martj42/international_results) —
already includes the 2026 group-stage fixtures (NA scores for unplayed games).

---

## Setup & run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python data.py        # fetch data, show the reconstructed groups
python model.py       # fit + print top team ratings and home_adv / rho
python backtest.py    # walk-forward validation
python simulate.py    # 10k-tournament trophy odds

streamlit run app.py  # the dashboard
```

For LLM previews, set your key first: `export ANTHROPIC_API_KEY=...`
(on Streamlit Cloud, add it under the app's **Secrets**).

### Deploy free on Streamlit Cloud
Push the repo to GitHub, create an app pointing at `app.py`, and (optionally) add
`ANTHROPIC_API_KEY` in **Settings → Secrets**.

---

## Possible enhancements

Add features one at a time, keeping each **only if it improves held-out RPS** (the backtest
harness is already in place to judge):

1. Blend in **Club Elo** team ratings (via `soccerdata`).
2. Add a **squad-quality** feature from FIFA-game player ratings (league-strength adjusted).
3. Add an **availability adjustment** for injured/suspended key players (matchday only — lineups
   are known ~1h pre-match, so this helps in-tournament predictions, not the pre-tournament sim).

---

*Built as a portfolio project demonstrating ML modelling, data analytics/visualisation, and LLM
integration, end to end in Python.*
