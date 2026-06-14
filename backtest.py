"""Time-series cross-validation for the Dixon-Coles model.

The only honest way to know whether the model works is to make it predict
matches it has never seen, walking forward through time so we never train on the
future. We cut the history at a series of dates; at each cut we fit on everything
before it and score the matches in the window after it.

Scoring metrics (lower is better for both):

  * **Ranked Probability Score (RPS)** — the primary metric. W/D/L is an
    *ordered* outcome (a draw sits between a home and away win), and RPS rewards
    probability mass placed near the true outcome, not just on it. This is the
    standard metric for football forecasting (Constantinou & Fenton, 2012).
  * **Log-loss** — the usual proper scoring rule, included for comparison.

We always report two baselines so the model's number means something:

  * **Bookmaker-free naive**: the empirical base rate of home/draw/away.
  * **Elo-lite "home edge"**: a fixed (0.45, 0.27, 0.28) prior.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from data import filter_min_matches, load_results, played_matches
from model import DixonColes

# Canonical ordered outcome index: 0 = home win, 1 = draw, 2 = away win.
OUTCOMES = ("home", "draw", "away")


def outcome_index(home_score: int, away_score: int) -> int:
    if home_score > away_score:
        return 0
    if home_score == away_score:
        return 1
    return 2


def rps(probs: np.ndarray, outcome: int) -> float:
    """Ranked Probability Score for one ordered 3-way forecast.

    RPS = (1/(K-1)) * sum_{i=1}^{K-1} (CDF_pred(i) - CDF_obs(i))^2
    """
    obs = np.zeros(3)
    obs[outcome] = 1.0
    cdf_p = np.cumsum(probs)
    cdf_o = np.cumsum(obs)
    return float(np.sum((cdf_p[:-1] - cdf_o[:-1]) ** 2) / (len(probs) - 1))


def log_loss(probs: np.ndarray, outcome: int) -> float:
    return float(-np.log(max(probs[outcome], 1e-12)))


def _score_set(prob_rows: list[np.ndarray], outcomes: list[int]) -> dict:
    rps_vals = [rps(p, o) for p, o in zip(prob_rows, outcomes)]
    ll_vals = [log_loss(p, o) for p, o in zip(prob_rows, outcomes)]
    return {
        "n": len(outcomes),
        "rps": float(np.mean(rps_vals)),
        "log_loss": float(np.mean(ll_vals)),
    }


def walk_forward(
    df: pd.DataFrame,
    fold_dates: list[str],
    horizon_days: int = 180,
    train_start: str = "2015-01-01",
    min_matches: int = 12,
    verbose: bool = True,
) -> pd.DataFrame:
    """Walk-forward CV.

    For each cut date ``d`` in ``fold_dates``: fit on played matches in
    [train_start, d) and predict matches in [d, d + horizon). Both the model and
    two baselines are scored on the same held-out matches.
    """
    all_played = played_matches(df, start=None)
    rows = []

    for d in fold_dates:
        cut = pd.Timestamp(d)
        train = all_played[
            (all_played["date"] >= pd.Timestamp(train_start)) & (all_played["date"] < cut)
        ]
        train = filter_min_matches(train, min_matches=min_matches)
        known = set(train["home_team"]) | set(train["away_team"])

        test = all_played[
            (all_played["date"] >= cut) & (all_played["date"] < cut + pd.Timedelta(days=horizon_days))
        ]
        # Only score matches where both teams were modellable at fit time.
        test = test[test["home_team"].isin(known) & test["away_team"].isin(known)]
        if len(test) == 0:
            continue

        model = DixonColes.fit(train, as_of=cut)

        # Empirical base rate from the *training* outcomes (no leakage).
        tr_out = [outcome_index(h, a) for h, a in zip(train["home_score"], train["away_score"])]
        base_rate = np.bincount(tr_out, minlength=3) / len(tr_out)
        home_edge = np.array([0.45, 0.27, 0.28])

        model_probs, base_probs, edge_probs, outcomes = [], [], [], []
        for _, r in test.iterrows():
            pred = model.predict(r["home_team"], r["away_team"], neutral=bool(r["neutral"]))
            model_probs.append(np.array([pred["p_home"], pred["p_draw"], pred["p_away"]]))
            base_probs.append(base_rate)
            edge_probs.append(home_edge)
            outcomes.append(outcome_index(r["home_score"], r["away_score"]))

        m = _score_set(model_probs, outcomes)
        b = _score_set(base_probs, outcomes)
        e = _score_set(edge_probs, outcomes)
        rows.append({
            "fold": d, "n": m["n"],
            "rps_model": m["rps"], "rps_baserate": b["rps"], "rps_homeedge": e["rps"],
            "ll_model": m["log_loss"], "ll_baserate": b["log_loss"], "ll_homeedge": e["log_loss"],
        })
        if verbose:
            print(f"  {d}: n={m['n']:4d}  RPS model={m['rps']:.4f}  "
                  f"base={b['rps']:.4f}  edge={e['rps']:.4f}  | "
                  f"LL model={m['log_loss']:.4f} base={b['log_loss']:.4f}")

    return pd.DataFrame(rows)


def summarise(folds: pd.DataFrame) -> pd.DataFrame:
    """Match-count-weighted aggregate across folds."""
    n = folds["n"].to_numpy()
    def wmean(col):
        return float(np.average(folds[col], weights=n))
    metrics = {
        "RPS (model)": wmean("rps_model"),
        "RPS (base rate)": wmean("rps_baserate"),
        "RPS (home edge)": wmean("rps_homeedge"),
        "LogLoss (model)": wmean("ll_model"),
        "LogLoss (base rate)": wmean("ll_baserate"),
        "LogLoss (home edge)": wmean("ll_homeedge"),
    }
    return pd.DataFrame({"metric": metrics.keys(), "value": metrics.values()})


if __name__ == "__main__":
    raw = load_results()
    # Walk forward across recent years; each fold predicts the next 6 months.
    folds = [f"{y}-{m:02d}-01" for y in range(2019, 2026) for m in (1, 7)]
    print(f"Running walk-forward CV over {len(folds)} folds...\n")
    results = walk_forward(raw, folds)
    print("\n=== Held-out summary (match-weighted across folds) ===")
    summary = summarise(results)
    print(summary.to_string(index=False))

    skill = 100 * (1 - summary.loc[summary.metric == "RPS (model)", "value"].iloc[0]
                   / summary.loc[summary.metric == "RPS (base rate)", "value"].iloc[0])
    print(f"\nModel improves RPS over the base-rate prior by {skill:.1f}%.")
