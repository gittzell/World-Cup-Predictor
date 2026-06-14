"""Time-weighted Dixon-Coles Poisson model for international football.

Each team carries an *attack* and *defence* rating. For a match the expected
goals are

    mu (home) = exp(home_adv * [not neutral] + atk_home - def_away)
    nu (away) = exp(                            atk_away - def_home)

and the scoreline probabilities are the product of two independent Poissons,
nudged by the Dixon-Coles low-score correction ``tau(x, y; rho)`` which fixes
the well-known under-dispersion in the 0-0 / 1-0 / 0-1 / 1-1 cells.

Fitting maximises a recency-weighted log-likelihood (≈2-year half-life) by
L-BFGS-B, with attack ratings centred for identifiability and a small ridge
penalty for numerical stability.

Reference: Dixon & Coles (1997), "Modelling Association Football Scores and
Inefficiencies in the Football Betting Market".
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

HALF_LIFE_DAYS = 730.0   # ~2 years
RIDGE = 1e-3             # ridge penalty on attack/defence ratings
MAX_GOALS = 10           # scoreline grid truncation (P(>10 goals) ~ 0)


# --------------------------------------------------------------------------- #
# Dixon-Coles low-score correction
# --------------------------------------------------------------------------- #

def _tau(x, y, mu, nu, rho):
    """Vectorised DC correction for goal pairs (x, y)."""
    x = np.asarray(x)
    y = np.asarray(y)
    out = np.ones(np.broadcast(x, y, mu, nu).shape, dtype=float)
    m00 = (x == 0) & (y == 0)
    m01 = (x == 0) & (y == 1)
    m10 = (x == 1) & (y == 0)
    m11 = (x == 1) & (y == 1)
    out = np.where(m00, 1.0 - mu * nu * rho, out)
    out = np.where(m01, 1.0 + mu * rho, out)
    out = np.where(m10, 1.0 + nu * rho, out)
    out = np.where(m11, 1.0 - rho, out)
    return out


@dataclass
class DixonColes:
    """A fitted time-weighted Dixon-Coles model."""

    teams: list[str]
    attack: dict[str, float]
    defence: dict[str, float]
    home_adv: float
    rho: float

    # ---- fitting --------------------------------------------------------- #
    @classmethod
    def fit(
        cls,
        matches: pd.DataFrame,
        as_of: pd.Timestamp | str | None = None,
        half_life: float = HALF_LIFE_DAYS,
        ridge: float = RIDGE,
    ) -> "DixonColes":
        """Fit by MLE on a frame with columns
        home_team, away_team, home_score, away_score, date, neutral.

        ``as_of`` sets the reference date for recency weights (defaults to the
        most recent match). It should match the prediction date so the freshest
        form is weighted most heavily.
        """
        m = matches.reset_index(drop=True)
        teams = sorted(set(m["home_team"]) | set(m["away_team"]))
        idx = {t: i for i, t in enumerate(teams)}
        n = len(teams)

        hi = m["home_team"].map(idx).to_numpy()
        ai = m["away_team"].map(idx).to_numpy()
        hg = m["home_score"].to_numpy(dtype=float)
        ag = m["away_score"].to_numpy(dtype=float)
        at_home = (~m["neutral"].to_numpy(dtype=bool)).astype(float)

        ref = pd.Timestamp(as_of) if as_of is not None else m["date"].max()
        age = (ref - m["date"]).dt.days.to_numpy(dtype=float)
        weights = np.exp(-math.log(2) * age / half_life)

        # Parameter vector: [attack(n), defence(n), home_adv, rho].
        def unpack(p):
            atk = p[:n]
            dfc = p[n:2 * n]
            return atk, dfc, p[2 * n], p[2 * n + 1]

        log_fact_h = np.array([math.lgamma(g + 1) for g in hg])
        log_fact_a = np.array([math.lgamma(g + 1) for g in ag])

        # Boolean masks for the four DC-corrected low-score cells (precomputed).
        m00 = (hg == 0) & (ag == 0)
        m01 = (hg == 0) & (ag == 1)
        m10 = (hg == 1) & (ag == 0)
        m11 = (hg == 1) & (ag == 1)

        def neg_ll_and_grad(p):
            atk, dfc, home_adv, rho = unpack(p)
            log_mu = home_adv * at_home + atk[hi] - dfc[ai]
            log_nu = atk[ai] - dfc[hi]
            mu = np.exp(log_mu)
            nu = np.exp(log_nu)
            ll_h = hg * log_mu - mu - log_fact_h
            ll_a = ag * log_nu - nu - log_fact_a
            tau = _tau(hg, ag, mu, nu, rho)
            tau = np.clip(tau, 1e-12, None)
            ll = weights * (ll_h + ll_a + np.log(tau))
            penalty = ridge * (np.sum(atk ** 2) + np.sum(dfc ** 2)) + 100.0 * atk.mean() ** 2
            f = -ll.sum() + penalty

            # --- analytic gradient -------------------------------------- #
            # d log(tau) / d{log_mu, log_nu, rho} per match (0 outside cells).
            dlt_dlmu = np.zeros_like(mu)
            dlt_dlnu = np.zeros_like(mu)
            dlt_drho = np.zeros_like(mu)
            dlt_dlmu[m00] = -mu[m00] * nu[m00] * rho / tau[m00]
            dlt_dlnu[m00] = -mu[m00] * nu[m00] * rho / tau[m00]
            dlt_drho[m00] = -mu[m00] * nu[m00] / tau[m00]
            dlt_dlmu[m01] = mu[m01] * rho / tau[m01]
            dlt_drho[m01] = mu[m01] / tau[m01]
            dlt_dlnu[m10] = nu[m10] * rho / tau[m10]
            dlt_drho[m10] = nu[m10] / tau[m10]
            dlt_drho[m11] = -1.0 / tau[m11]

            g_lmu = weights * (hg - mu + dlt_dlmu)   # d LL / d log_mu
            g_lnu = weights * (ag - nu + dlt_dlnu)   # d LL / d log_nu
            g_rho = weights * dlt_drho

            grad_atk = np.zeros(n)
            grad_dfc = np.zeros(n)
            np.add.at(grad_atk, hi, g_lmu)
            np.add.at(grad_atk, ai, g_lnu)
            np.add.at(grad_dfc, ai, -g_lmu)
            np.add.at(grad_dfc, hi, -g_lnu)
            grad_h = float((g_lmu * at_home).sum())
            grad_r = float(g_rho.sum())

            # Negate (we minimise) and add penalty gradients.
            grad_atk = -grad_atk + 2 * ridge * atk + (200.0 * atk.mean() / n)
            grad_dfc = -grad_dfc + 2 * ridge * dfc
            grad = np.concatenate([grad_atk, grad_dfc, [-grad_h, -grad_r]])
            return f, grad

        x0 = np.concatenate([np.zeros(2 * n), [0.25, -0.04]])
        bounds = [(-3, 3)] * (2 * n) + [(0.0, 1.5), (-0.2, 0.2)]
        res = minimize(neg_ll_and_grad, x0, method="L-BFGS-B", jac=True,
                       bounds=bounds, options={"maxiter": 500, "ftol": 1e-9})

        atk, dfc, home_adv, rho = unpack(res.x)
        atk = atk - atk.mean()   # hard-centre for clean, comparable ratings
        return cls(
            teams=teams,
            attack=dict(zip(teams, atk)),
            defence=dict(zip(teams, dfc)),
            home_adv=float(home_adv),
            rho=float(rho),
        )

    # ---- prediction ------------------------------------------------------ #
    def expected_goals(self, home: str, away: str, neutral: bool = True):
        """Return (mu, nu): expected home and away goals."""
        ha = self.home_adv * (0.0 if neutral else 1.0)
        mu = math.exp(ha + self.attack[home] - self.defence[away])
        nu = math.exp(self.attack[away] - self.defence[home])
        return mu, nu

    def score_matrix(self, home: str, away: str, neutral: bool = True,
                     max_goals: int = MAX_GOALS) -> np.ndarray:
        """Joint probability grid P[x, y] for home x goals, away y goals."""
        mu, nu = self.expected_goals(home, away, neutral)
        gh = np.arange(max_goals + 1)
        ph = poisson.pmf(gh, mu)
        pa = poisson.pmf(gh, nu)
        grid = np.outer(ph, pa)
        # Apply DC correction to the 2x2 low-score block.
        xs, ys = np.meshgrid(gh, gh, indexing="ij")
        grid = grid * _tau(xs, ys, mu, nu, self.rho)
        grid /= grid.sum()   # renormalise (correction perturbs total mass)
        return grid

    def predict(self, home: str, away: str, neutral: bool = True) -> dict:
        """Full prediction: W/D/L probs, expected goals, likeliest scoreline."""
        grid = self.score_matrix(home, away, neutral)
        p_home = float(np.tril(grid, -1).sum())   # home goals > away goals
        p_away = float(np.triu(grid, 1).sum())
        p_draw = float(np.trace(grid))
        mu, nu = self.expected_goals(home, away, neutral)
        ml = np.unravel_index(grid.argmax(), grid.shape)
        return {
            "home": home,
            "away": away,
            "p_home": p_home,
            "p_draw": p_draw,
            "p_away": p_away,
            "xg_home": mu,
            "xg_away": nu,
            "ml_score": (int(ml[0]), int(ml[1])),
            "ml_prob": float(grid[ml]),
        }

    # ---- introspection --------------------------------------------------- #
    def ratings_table(self) -> pd.DataFrame:
        """Teams ranked by overall strength (attack - defence proxy)."""
        rows = [
            {
                "team": t,
                "attack": self.attack[t],
                "defence": self.defence[t],
                "overall": self.attack[t] + self.defence[t],
            }
            for t in self.teams
        ]
        return (
            pd.DataFrame(rows)
            .sort_values("overall", ascending=False)
            .reset_index(drop=True)
        )


if __name__ == "__main__":
    from data import load_results, training_frame

    raw = load_results()
    train = training_frame(raw, as_of="2026-06-14")
    print(f"Fitting on {len(train):,} matches...")
    model = DixonColes.fit(train, as_of="2026-06-14")
    print(f"home_adv = {model.home_adv:.3f}   rho = {model.rho:.3f}\n")

    table = model.ratings_table()
    print("Top 15 teams by overall rating:")
    print(table.head(15).to_string(index=False))
