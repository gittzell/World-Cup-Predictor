"""Data loading and preparation for the 2026 World Cup predictor.

The single source of truth is martj42's `international_results` dataset, which
already contains the 2026 World Cup group-stage fixtures (with NA scores for
unplayed games). We load it once, cache it locally, and expose helpers to:

  * pull the modelling window (matches from a cutoff date onward),
  * iteratively drop low-data teams,
  * isolate the 2026 World Cup fixtures, and
  * reconstruct the 12 groups straight from the fixture list.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import pandas as pd

DATA_URL = (
    "https://raw.githubusercontent.com/martj42/"
    "international_results/master/results.csv"
)
LOCAL_CSV = os.path.join(os.path.dirname(__file__), "data", "results.csv")

# Modelling window + minimum matches per team, per the project spec.
TRAIN_START = "2015-01-01"
MIN_MATCHES = 12


def load_results(refresh: bool = False) -> pd.DataFrame:
    """Load the full results dataset, caching a local copy.

    Set ``refresh=True`` to re-download (e.g. to pick up new real results).
    """
    if refresh or not os.path.exists(LOCAL_CSV):
        os.makedirs(os.path.dirname(LOCAL_CSV), exist_ok=True)
        df = pd.read_csv(DATA_URL, parse_dates=["date"])
        df.to_csv(LOCAL_CSV, index=False)
    else:
        df = pd.read_csv(LOCAL_CSV, parse_dates=["date"])

    # `neutral` is stored as TRUE/FALSE strings in the CSV; normalise to bool.
    if df["neutral"].dtype == object:
        df["neutral"] = df["neutral"].map(
            {"TRUE": True, "FALSE": False, True: True, False: False}
        )
    df["neutral"] = df["neutral"].astype(bool)
    return df


def played_matches(df: pd.DataFrame, start: str | None = TRAIN_START) -> pd.DataFrame:
    """Matches with known scores, optionally restricted to a start date."""
    out = df[df["home_score"].notna() & df["away_score"].notna()].copy()
    if start is not None:
        out = out[out["date"] >= pd.Timestamp(start)]
    out["home_score"] = out["home_score"].astype(int)
    out["away_score"] = out["away_score"].astype(int)
    return out.sort_values("date").reset_index(drop=True)


def filter_min_matches(df: pd.DataFrame, min_matches: int = MIN_MATCHES) -> pd.DataFrame:
    """Iteratively drop teams with fewer than ``min_matches`` in the window.

    Dropping a team removes its matches, which can push *other* teams below the
    threshold, so we repeat until the set of teams is stable.
    """
    cur = df
    while True:
        counts = pd.concat([cur["home_team"], cur["away_team"]]).value_counts()
        keep = set(counts[counts >= min_matches].index)
        mask = cur["home_team"].isin(keep) & cur["away_team"].isin(keep)
        if mask.all():
            return cur.reset_index(drop=True)
        cur = cur[mask]


def training_frame(
    df: pd.DataFrame,
    start: str | None = TRAIN_START,
    min_matches: int = MIN_MATCHES,
    as_of: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Build the frame the model fits on.

    ``as_of`` caps the training data at a date (exclusive of the future) — used
    by the backtest to avoid leakage and to re-fit as real results come in.
    """
    out = played_matches(df, start=start)
    if as_of is not None:
        out = out[out["date"] < pd.Timestamp(as_of)]
    return filter_min_matches(out, min_matches=min_matches)


# --------------------------------------------------------------------------- #
# 2026 World Cup fixtures + group reconstruction
# --------------------------------------------------------------------------- #

@dataclass
class Tournament:
    """The 2026 World Cup as read from the dataset."""

    fixtures: pd.DataFrame          # all 72 group-stage matches
    groups: dict[str, list[str]]    # group label -> 4 team names
    team_group: dict[str, str]      # team -> group label


def world_cup_2026(df: pd.DataFrame) -> Tournament:
    """Isolate the 72 group-stage fixtures and reconstruct the 12 groups.

    Group membership isn't a column, but in a round-robin each team plays
    exactly its three group-mates — so the fixture graph splits cleanly into
    twelve 4-team connected components.
    """
    wc = df[(df["tournament"] == "FIFA World Cup") & (df["date"] >= "2026-01-01")].copy()
    wc = wc.sort_values("date").reset_index(drop=True)

    # Union-find over the fixture graph to recover groups.
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        parent[find(a)] = find(b)

    for _, r in wc.iterrows():
        union(r["home_team"], r["away_team"])

    comps: dict[str, list[str]] = {}
    for team in set(wc["home_team"]) | set(wc["away_team"]):
        comps.setdefault(find(team), []).append(team)

    members_by_group = [sorted(g) for g in comps.values()]

    # Assign the official FIFA group letters (the dataset doesn't store them).
    # Each official group has one unmistakable anchor team from the December 2025
    # draw; we label a reconstructed group by whichever anchor it contains. This
    # is what lets the simulator use the real 2026 knockout bracket, whose slots
    # are defined by group *letter* (e.g. "Winner Group A vs best 3rd of B/E/F/I/J").
    OFFICIAL_ANCHOR = {
        "A": "Mexico", "B": "Canada", "C": "Brazil", "D": "United States",
        "E": "Germany", "F": "Netherlands", "G": "Belgium", "H": "Spain",
        "I": "France", "J": "Argentina", "K": "Portugal", "L": "England",
    }
    groups: dict[str, list[str]] = {}
    for lbl, anchor in OFFICIAL_ANCHOR.items():
        match = [m for m in members_by_group if anchor in m]
        if match:
            groups[lbl] = match[0]

    if len(groups) != len(members_by_group):
        # Dataset draw differs from the known official draw — fall back to a
        # stable alphabetical labelling (the official bracket won't apply).
        ordered = sorted(members_by_group, key=lambda g: min(g))
        groups = {chr(ord("A") + i): g for i, g in enumerate(ordered)}

    groups = {lbl: groups[lbl] for lbl in sorted(groups)}
    team_group = {t: lbl for lbl, members in groups.items() for t in members}
    return Tournament(fixtures=wc, groups=groups, team_group=team_group)


if __name__ == "__main__":
    raw = load_results()
    print(f"Loaded {len(raw):,} matches, {raw.date.min().date()} -> {raw.date.max().date()}")
    train = training_frame(raw)
    n_teams = pd.concat([train.home_team, train.away_team]).nunique()
    print(f"Training window: {len(train):,} matches, {n_teams} teams (>= {MIN_MATCHES} matches since {TRAIN_START})")
    wc = world_cup_2026(raw)
    print(f"2026 World Cup: {len(wc.fixtures)} fixtures, {len(wc.groups)} groups")
    for lbl, members in wc.groups.items():
        print(f"  Group {lbl}: {', '.join(members)}")
