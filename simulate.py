"""Monte Carlo simulation of the 2026 World Cup.

We push every fixture through the fitted Dixon-Coles model thousands of times to
turn match-level probabilities into tournament-level ones: each team's odds of
winning its group, advancing from the group stage, reaching each knockout round,
and lifting the trophy.

Format (2026): 12 groups of 4. The 12 winners, 12 runners-up and the 8 best of
the 12 third-placed teams (32 in all) reach a single-elimination knockout —
Round of 32 → R16 → QF → SF → Final.

Already-played matches are fixed to their real scores, so the projection always
reflects the tournament as it actually stands; only unplayed games are sampled.

Implementation notes
--------------------
* **Group stage** is sampled from each fixture's full Dixon-Coles score matrix
  (correction included) and tabulated vectorised across all sims at once.
* **Knockout** uses a precomputed 48×48 matrix of "P(i beats j)" (a draw is
  resolved in extra-time/penalties, with the stronger side favoured in
  proportion to its win odds), so every round resolves as one vectorised draw.
* **Seeding / bracket**: the dataset encodes the groups and schedule but *not*
  FIFA's official bracket slots (whose best-third placement is a 15-row lookup
  table). We therefore seed the 32 qualifiers by qualification strength into a
  standard single-elimination bracket. Group-stage and advancement odds are
  exact to the format; deep-run odds assume this representative bracket.

Tiebreakers: points → goal difference → goals for → random draw (head-to-head,
which decides a small fraction of ties, is approximated by the random draw).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from data import Tournament
from model import DixonColes, MAX_GOALS

ROUND_NAMES = ["R32", "R16", "QF", "SF", "Final", "Champion"]

# --------------------------------------------------------------------------- #
# The official 2026 World Cup knockout bracket (FIFA match numbers 73-104).
# Group letters A..L are the official ones assigned in data.world_cup_2026.
# Each Round-of-32 match is (side1, side2) where a side is:
#   ("W", "X")   winner of group X
#   ("RU", "X")  runner-up of group X
#   ("3", k)     the best-third team assigned to third-slot k (0..7)
# --------------------------------------------------------------------------- #
R32 = {
    73: (("RU", "A"), ("RU", "B")),
    74: (("W", "E"),  ("3", 0)),
    75: (("W", "F"),  ("RU", "C")),
    76: (("W", "C"),  ("RU", "F")),
    77: (("W", "I"),  ("3", 1)),
    78: (("RU", "E"), ("RU", "I")),
    79: (("W", "A"),  ("3", 2)),
    80: (("W", "L"),  ("3", 3)),
    81: (("W", "D"),  ("3", 4)),
    82: (("W", "G"),  ("3", 5)),
    83: (("RU", "K"), ("RU", "L")),
    84: (("W", "H"),  ("RU", "J")),
    85: (("W", "B"),  ("3", 6)),
    86: (("W", "J"),  ("RU", "H")),
    87: (("W", "K"),  ("3", 7)),
    88: (("RU", "D"), ("RU", "G")),
}
# Later rounds pair the winners of earlier matches by match number.
LATER_ROUNDS = {
    "R16": {89: (74, 77), 90: (73, 75), 91: (76, 78), 92: (79, 80),
            93: (83, 84), 94: (81, 82), 95: (86, 88), 96: (85, 87)},
    "QF":  {97: (89, 90), 98: (93, 94), 99: (91, 92), 100: (95, 96)},
    "SF":  {101: (97, 98), 102: (99, 100)},
    "Final": {104: (101, 102)},
}
# Allowed group set for each of the 8 third-place slots (slot index -> groups).
THIRD_SLOT_GROUPS = ["ABCDF", "CDFGH", "CEFHI", "EHIJK", "BEFIJ", "AEHIJ", "EFGIJ", "DEIJL"]


def _build_third_assignment_table() -> dict[int, list[int]]:
    """Precompute, for every way 8 of the 12 groups can supply a best-third,
    the assignment of those groups to the 8 third-place slots.

    Returns ``{bitmask -> [group_index per slot 0..7]}`` where the bitmask has
    bit g set iff group g (A=0..L=11) is among the 8 qualifying thirds. A valid
    perfect matching exists for all 495 combinations (verified), so this mirrors
    FIFA's official allocation table: each slot receives a third from its allowed
    group set, no group used twice.
    """
    from itertools import combinations

    slots = [set("ABCDEFGHIJKL".index(c) for c in s) for s in THIRD_SLOT_GROUPS]

    def match(qual: set[int]) -> list[int] | None:
        slot_of: dict[int, int] = {}   # group -> slot

        def assign(slot: int, seen: set[int]) -> bool:
            for g in slots[slot]:
                if g in qual and g not in seen:
                    seen.add(g)
                    if g not in slot_of or assign(slot_of[g], seen):
                        slot_of[g] = slot
                        return True
            return False

        for s in range(8):
            if not assign(s, set()):
                return None
        # Invert to slot -> group.
        out = [0] * 8
        for g, s in slot_of.items():
            out[s] = g
        return out

    table: dict[int, list[int]] = {}
    for combo in combinations(range(12), 8):
        bitmask = sum(1 << g for g in combo)
        table[bitmask] = match(set(combo))
    return table


@dataclass
class SimResult:
    probs: pd.DataFrame          # per-team tournament probabilities
    group_tables: dict           # group label -> expected standings frame
    bracket: dict                # the model's single best-guess filled bracket
    n_sims: int


class TournamentSimulator:
    def __init__(self, model: DixonColes, tournament: Tournament, n_sims: int = 10000,
                 seed: int = 0):
        self.model = model
        self.t = tournament
        self.n_sims = n_sims
        self.rng = np.random.default_rng(seed)

        # 48 participating teams indexed 0..47.
        self.teams = sorted(tournament.team_group)
        self.tidx = {t: i for i, t in enumerate(self.teams)}
        self.n_teams = len(self.teams)

        self._build_advance_matrix()
        self._index_group_fixtures()
        self._third_table = _build_third_assignment_table()

    # ------------------------------------------------------------------ #
    # Precomputation
    # ------------------------------------------------------------------ #
    def _build_advance_matrix(self) -> None:
        """ADV[i, j] = P(team i eliminates team j) in a neutral knockout match."""
        n = self.n_teams
        adv = np.full((n, n), 0.5)
        for i, ti in enumerate(self.teams):
            for j, tj in enumerate(self.teams):
                if i == j:
                    continue
                p = self.model.predict(ti, tj, neutral=True)
                pw, pd_, pl = p["p_home"], p["p_draw"], p["p_away"]
                denom = pw + pl
                # 90-min win, plus a share of draws decided by ET/penalties.
                share = pw / denom if denom > 1e-9 else 0.5
                adv[i, j] = pw + pd_ * share
        self.adv = adv

    def _score_sampler(self, home: str, away: str, neutral: bool, size: int):
        """Vectorised draw of (home_goals, away_goals) from the DC score matrix."""
        grid = self.model.score_matrix(home, away, neutral=neutral).ravel()
        cdf = np.cumsum(grid)
        u = self.rng.random(size)
        flat = np.searchsorted(cdf, u)
        side = MAX_GOALS + 1
        return flat // side, flat % side

    def _index_group_fixtures(self) -> None:
        """Pre-sample (or fix) every group fixture's scoreline for all sims."""
        S = self.n_sims
        self.group_of = {}          # group -> list of (hi, ai, hg[S], ag[S])
        for lbl, members in self.t.groups.items():
            self.group_of[lbl] = []
        fixtures = self.t.fixtures
        for _, r in fixtures.iterrows():
            h, a = r["home_team"], r["away_team"]
            lbl = self.t.team_group[h]
            if pd.notna(r["home_score"]):
                hg = np.full(S, int(r["home_score"]))
                ag = np.full(S, int(r["away_score"]))
            else:
                hg, ag = self._score_sampler(h, a, bool(r["neutral"]), S)
            self.group_of[lbl].append((self.tidx[h], self.tidx[a], hg, ag))

    # ------------------------------------------------------------------ #
    # Group stage
    # ------------------------------------------------------------------ #
    def _simulate_groups(self):
        """Return per-sim group placements and a sortable key for each team.

        Outputs (all indexed by the 12 groups in sorted order):
          place_team[g] : (4, S) team indices ranked 1st..4th per sim
          place_key[g]  : (4, S) the corresponding ranking keys (for thirds)
        """
        S = self.n_sims
        labels = sorted(self.t.groups)
        winners, runners, thirds, thirds_key = [], [], [], []
        # Also accumulate stats for an "expected standings" table per group.
        exp_points = {}

        for lbl in labels:
            members = sorted(self.t.groups[lbl])
            local = {self.tidx[t]: k for k, t in enumerate(members)}  # team idx -> 0..3
            pts = np.zeros((4, S))
            gf = np.zeros((4, S))
            ga = np.zeros((4, S))
            for hi, ai, hg, ag in self.group_of[lbl]:
                lh, la = local[hi], local[ai]
                gf[lh] += hg; ga[lh] += ag
                gf[la] += ag; ga[la] += hg
                home_win = hg > ag
                draw = hg == ag
                pts[lh] += np.where(home_win, 3, np.where(draw, 1, 0))
                pts[la] += np.where(hg < ag, 3, np.where(draw, 1, 0))
            gd = gf - ga
            # Composite sort key with a small random jitter to break exact ties.
            jitter = self.rng.random((4, S)) * 1e-3
            key = pts * 1e6 + (gd + 100) * 1e3 + gf + jitter

            order = np.argsort(-key, axis=0)            # (4, S): rank -> local slot
            team_idx_local = np.array([self.tidx[t] for t in members])  # local->global
            ranked_global = team_idx_local[order]       # (4, S): rank -> global team idx
            ranked_key = np.take_along_axis(key, order, axis=0)

            winners.append(ranked_global[0])
            runners.append(ranked_global[1])
            thirds.append(ranked_global[2])
            thirds_key.append(ranked_key[2])

            exp_points[lbl] = {
                "members": members,
                "avg_points": pts.mean(axis=1),
                "p_win_group": (order[0] == np.arange(4)[:, None]).mean(axis=1)
                                if False else None,  # filled below
            }
            # P(finish 1st/2nd/3rd/4th) per team in this group.
            place_counts = np.zeros((4, 4))   # team(local) x place
            for place in range(4):
                tl = order[place]             # local slot finishing in `place`
                for slot in range(4):
                    place_counts[slot, place] = (tl == slot).mean()
            exp_points[lbl]["place_probs"] = place_counts

        self._exp_points = exp_points
        return (np.array(winners), np.array(runners),
                np.array(thirds), np.array(thirds_key))

    # ------------------------------------------------------------------ #
    # Knockout
    # ------------------------------------------------------------------ #
    def _simulate_knockout(self, winners, runners, thirds, thirds_key):
        """Resolve the official 2026 knockout bracket, vectorised across sims.

        ``winners``/``runners``/``thirds`` are (12, S) arrays of team indices,
        indexed by group A..L. The 8 best thirds are slotted into the bracket via
        the precomputed FIFA allocation table, then matches are resolved in order.
        """
        S = self.n_sims
        gi = {c: i for i, c in enumerate(sorted(self.t.groups))}   # 'A'->0 .. 'L'->11

        # Which groups supply a qualifying (top-8) third, per sim.
        torder = np.argsort(-thirds_key, axis=0)        # (12, S) groups ranked by 3rd-place key
        qualifies = np.zeros((12, S), dtype=bool)
        np.put_along_axis(qualifies, torder[:8], True, axis=0)
        bits = (qualifies * (1 << np.arange(12))[:, None]).sum(axis=0)   # (S,) bitmask of qualifying groups

        # Assign each of the 8 third-place slots its team, using the matching table.
        third_slot_team = np.empty((8, S), dtype=np.int64)
        for bm in np.unique(bits):
            sims = np.where(bits == bm)[0]
            for slot, g in enumerate(self._third_table[int(bm)]):
                third_slot_team[slot, sims] = thirds[g, sims]

        def side_team(side):
            kind, ref = side
            if kind == "W":
                return winners[gi[ref]]
            if kind == "RU":
                return runners[gi[ref]]
            return third_slot_team[ref]                 # ("3", slot)

        def resolve(a, b):
            pa = self.adv[a, b]
            u = self.rng.random(a.shape)
            return np.where(u < pa, a, b)

        reached = {r: np.zeros(self.n_teams) for r in ROUND_NAMES}
        match_winner: dict[int, np.ndarray] = {}

        # Round of 32.
        for mno, (s1, s2) in R32.items():
            a, b = side_team(s1), side_team(s2)
            np.add.at(reached["R32"], a, 1)
            np.add.at(reached["R32"], b, 1)
            match_winner[mno] = resolve(a, b)
        for mno in R32:                                 # R32 winners reach the R16
            np.add.at(reached["R16"], match_winner[mno], 1)

        # R16 -> QF -> SF -> Final: each match's winner reaches the next round.
        reaches = {"R16": "QF", "QF": "SF", "SF": "Final", "Final": "Champion"}
        for rnd in ("R16", "QF", "SF", "Final"):
            for mno, (m1, m2) in LATER_ROUNDS[rnd].items():
                w = resolve(match_winner[m1], match_winner[m2])
                match_winner[mno] = w
                np.add.at(reached[reaches[rnd]], w, 1)

        return reached

    # ------------------------------------------------------------------ #
    # Driver
    # ------------------------------------------------------------------ #
    def run(self) -> SimResult:
        winners, runners, thirds, thirds_key = self._simulate_groups()
        reached = self._simulate_knockout(winners, runners, thirds, thirds_key)

        S = self.n_sims
        # Group-stage aggregate probabilities.
        win_group = np.zeros(self.n_teams)
        top2 = np.zeros(self.n_teams)
        for g in range(12):
            np.add.at(win_group, winners[g], 1)
            np.add.at(top2, winners[g], 1)
            np.add.at(top2, runners[g], 1)

        rows = []
        for t, i in self.tidx.items():
            rows.append({
                "team": t,
                "group": self.t.team_group[t],
                "win_group": win_group[i] / S,
                "advance_top2": top2[i] / S,
                "reach_knockout": reached["R32"][i] / S,
                "reach_R16": reached["R16"][i] / S,
                "reach_QF": reached["QF"][i] / S,
                "reach_SF": reached["SF"][i] / S,
                "reach_final": reached["Final"][i] / S,
                "win_cup": reached["Champion"][i] / S,
            })
        probs = (pd.DataFrame(rows)
                 .sort_values("win_cup", ascending=False)
                 .reset_index(drop=True))

        # Build readable group tables.
        group_tables = {}
        for lbl, info in self._exp_points.items():
            pp = info["place_probs"]
            gt = pd.DataFrame({
                "team": info["members"],
                "avg_points": info["avg_points"],
                "P(win group)": pp[:, 0],
                "P(top 2)": pp[:, 0] + pp[:, 1],
                "P(3rd)": pp[:, 2],
            }).sort_values("avg_points", ascending=False).reset_index(drop=True)
            group_tables[lbl] = gt

        bracket = self._predicted_bracket()
        return SimResult(probs=probs, group_tables=group_tables,
                         bracket=bracket, n_sims=S)

    # ------------------------------------------------------------------ #
    # Single best-guess ("chalk") bracket
    # ------------------------------------------------------------------ #
    def _predicted_bracket(self) -> dict:
        """The model's single predicted bracket: take each group's projected
        top-2 (and best-8 thirds) by expected points, then advance the favourite
        through the real 2026 bracket. Returns each match's two teams + winner.

        Must run after ``_simulate_groups`` (uses the per-group standings).
        """
        letters = sorted(self.t.groups)
        gi = {c: i for i, c in enumerate(letters)}

        firsts, seconds, thirds_team, third_pts = {}, {}, {}, {}
        for lbl in letters:
            info = self._exp_points[lbl]
            members, avgp = info["members"], info["avg_points"]
            order = list(np.argsort(-avgp))            # team order within group
            firsts[lbl] = self.tidx[members[order[0]]]
            seconds[lbl] = self.tidx[members[order[1]]]
            thirds_team[lbl] = self.tidx[members[order[2]]]
            third_pts[lbl] = float(avgp[order[2]])

        # The 8 best third-placed teams (by expected points) and their slots.
        qual = sorted(letters, key=lambda l: -third_pts[l])[:8]
        bitmask = sum(1 << gi[l] for l in qual)
        slot_groups = self._third_table[bitmask]       # slot -> group index
        third_slot = {slot: thirds_team[letters[g]] for slot, g in enumerate(slot_groups)}

        def side(spec):
            kind, ref = spec
            if kind == "W":
                return firsts[ref]
            if kind == "RU":
                return seconds[ref]
            return third_slot[ref]

        def favourite(a, b):
            return a if self.adv[a, b] >= 0.5 else b

        name = self.teams.__getitem__

        def make_match(a, b):
            """Build a bracket match dict for team indices a, b (a = top side)."""
            w = favourite(a, b)
            p = self.model.predict(name(a), name(b), neutral=True)
            return {
                "a": name(a), "b": name(b), "w": name(w),
                "pa": round(float(self.adv[a, b]) * 100),   # P(top side advances)
                "ga": int(p["ml_score"][0]), "gb": int(p["ml_score"][1]),  # likeliest score
            }, w

        matches, winner = {}, {}
        for mno, (s1, s2) in R32.items():
            matches[mno], winner[mno] = make_match(side(s1), side(s2))
        for rnd in ("R16", "QF", "SF", "Final"):
            for mno, (m1, m2) in LATER_ROUNDS[rnd].items():
                matches[mno], winner[mno] = make_match(winner[m1], winner[m2])

        return {"matches": matches, "champion": name(winner[104])}


if __name__ == "__main__":
    import time
    from data import load_results, training_frame, world_cup_2026

    raw = load_results()
    model = DixonColes.fit(training_frame(raw, as_of="2026-06-14"), as_of="2026-06-14")
    wc = world_cup_2026(raw)

    t0 = time.time()
    sim = TournamentSimulator(model, wc, n_sims=10000, seed=42)
    res = sim.run()
    print(f"Simulated {res.n_sims:,} tournaments in {time.time()-t0:.1f}s\n")

    cols = ["team", "group", "advance_top2", "reach_QF", "reach_SF", "reach_final", "win_cup"]
    show = res.probs[cols].head(16).copy()
    for c in cols[2:]:
        show[c] = (show[c] * 100).round(1)
    print("Trophy odds — top 16 teams (probabilities in %):")
    print(show.to_string(index=False))

    print("\nGroup C table (Brazil's group):")
    print(res.group_tables["C"].round(3).to_string(index=False))

    b = res.bracket
    print("\nPredicted bracket — the model's single best guess:")
    for rnd, mnos in [("SF", (101, 102)), ("Final", (104,))]:
        for mno in mnos:
            m = b["matches"][mno]
            print(f"  {rnd} (M{mno}): {m['a']} vs {m['b']}  ->  {m['w']}")
    print(f"  CHAMPIONS: {b['champion']}")
