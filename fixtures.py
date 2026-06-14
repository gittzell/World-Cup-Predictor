"""Predictions for the actual 2026 World Cup fixtures, with results.

For every group-stage match in the dataset this builds a row with the model's
W/D/L odds, expected goals and likeliest scoreline. For matches that have already
been played it also shows the real result and whether the model's call (its
most-likely outcome) was correct — a live, honest scoreboard of the model vs
reality as the tournament unfolds.
"""

from __future__ import annotations

import pandas as pd

from model import DixonColes
from data import Tournament

OUTCOME_LABEL = {0: "home", 1: "draw", 2: "away"}


def _called_outcome(p: dict) -> int:
    probs = [p["p_home"], p["p_draw"], p["p_away"]]
    return int(max(range(3), key=lambda i: probs[i]))


def _actual_outcome(hs: float, as_: float) -> int:
    if hs > as_:
        return 0
    return 1 if hs == as_ else 2


def fixtures_table(model: DixonColes, tour: Tournament) -> pd.DataFrame:
    """One row per 2026 WC group fixture: prediction + result (if played)."""
    rows = []
    for _, r in tour.fixtures.sort_values("date").iterrows():
        home, away = r["home_team"], r["away_team"]
        neutral = bool(r["neutral"])
        p = model.predict(home, away, neutral=neutral)
        called = _called_outcome(p)
        played = pd.notna(r["home_score"])

        row = {
            "date": r["date"].date(),
            "group": tour.team_group.get(home, "?"),
            "home": home,
            "away": away,
            "p_home": p["p_home"],
            "p_draw": p["p_draw"],
            "p_away": p["p_away"],
            "pred_score": f"{p['ml_score'][0]}-{p['ml_score'][1]}",
            "pick": {0: home, 1: "Draw", 2: away}[called],
        }
        if played:
            hs, as_ = int(r["home_score"]), int(r["away_score"])
            actual = _actual_outcome(hs, as_)
            row["result"] = f"{hs}-{as_}"
            row["hit"] = (called == actual)
        else:
            row["result"] = None
            row["hit"] = None
        rows.append(row)
    return pd.DataFrame(rows)


def _round_label(mno: int) -> str:
    if 73 <= mno <= 88:
        return "R32"
    if 89 <= mno <= 96:
        return "R16"
    if 97 <= mno <= 100:
        return "QF"
    if mno in (101, 102):
        return "SF"
    return "Final"


def knockout_table(model: DixonColes, bracket: dict) -> pd.DataFrame:
    """Predicted knockout matchups (R32 -> Final) from the best-guess bracket.

    Each row is the model's projected pairing for that slot, its 90-minute
    W/D/L odds and likeliest scoreline, and the side it expects to advance.
    """
    rows = []
    for mno in sorted(bracket["matches"]):
        m = bracket["matches"][mno]
        home, away = m["a"], m["b"]
        p = model.predict(home, away, neutral=True)
        rows.append({
            "stage": _round_label(mno),
            "match_no": mno,
            "home": home,
            "away": away,
            "p_home": p["p_home"],
            "p_draw": p["p_draw"],
            "p_away": p["p_away"],
            "pred_score": f"{p['ml_score'][0]}-{p['ml_score'][1]}",
            "advances": m["w"],
        })
    return pd.DataFrame(rows)


def accuracy(df: pd.DataFrame) -> dict:
    """Hit-rate of the model's call on matches played so far."""
    played = df[df["result"].notna()]
    if len(played) == 0:
        return {"played": 0, "hits": 0, "hit_rate": float("nan")}
    hits = int(played["hit"].sum())
    return {"played": len(played), "hits": hits, "hit_rate": hits / len(played)}


if __name__ == "__main__":
    from data import load_results, training_frame, world_cup_2026
    from simulate import TournamentSimulator

    raw = load_results()
    model = DixonColes.fit(training_frame(raw, as_of="2026-06-14"), as_of="2026-06-14")
    tour = world_cup_2026(raw)
    df = fixtures_table(model, tour)

    def fmt(r):
        odds = f"{r.p_home*100:4.0f}/{r.p_draw*100:4.0f}/{r.p_away*100:4.0f}"
        match = f"{r.home} v {r.away}"
        if r.result is None:
            tag = ""
            res = "—"
        else:
            tag = "✓" if r.hit else "✗"
            res = r.result
        return (f"{str(r.date):<11}{('('+r.group+')'):<4}{match:<34}"
                f"{odds:>16}  pred {r.pred_score:<5} pick {r.pick:<14} "
                f"actual {res:<5}{tag}")

    played = df[df.result.notna()]
    upcoming = df[df.result.isna()]

    print("PLAYED — model call vs result  (H/D/A % | predicted score | pick | actual)\n")
    for _, r in played.iterrows():
        print("  " + fmt(r))
    acc = accuracy(df)
    print(f"\n  Model called {acc['hits']}/{acc['played']} correct so far "
          f"({acc['hit_rate']*100:.0f}%).\n")

    print("NEXT 12 UPCOMING FIXTURES\n")
    for _, r in upcoming.head(12).iterrows():
        print("  " + fmt(r))

    # Predicted knockout stage from the best-guess bracket.
    res = TournamentSimulator(model, tour, n_sims=10000, seed=42).run()
    ko = knockout_table(model, res.bracket)
    print("\nPREDICTED KNOCKOUT STAGE (model's best-guess bracket)\n")
    last_stage = None
    for _, r in ko.iterrows():
        if r.stage != last_stage:
            print(f"  --- {r.stage} ---")
            last_stage = r.stage
        odds = f"{r.p_home*100:4.0f}/{r.p_draw*100:4.0f}/{r.p_away*100:4.0f}"
        print(f"    {r.home+' v '+r.away:<34}{odds:>16}  pred {r.pred_score:<5} -> {r.advances}")
    print(f"\n  CHAMPIONS: {res.bracket['champion']}")
