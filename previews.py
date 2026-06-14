"""LLM-generated match previews from the model's numbers.

Design principle: **stats and prose are cleanly separated.** Every number — win
probabilities, expected goals, likeliest scoreline, the attack/defence edges that
define the key matchup — is computed by the Dixon-Coles model in Python. The LLM
receives that structured payload and only writes the prose around it; it is never
asked to invent or estimate a figure. This keeps previews factually anchored to
the model and makes the stats independently auditable.

Uses the Anthropic SDK (`anthropic`). Set ANTHROPIC_API_KEY in the environment.
The model defaults to Claude Opus 4.8 and is overridable via PREVIEW_MODEL.
"""

from __future__ import annotations

import json
import os

from model import DixonColes

PREVIEW_MODEL = os.environ.get("PREVIEW_MODEL", "claude-opus-4-8")

SYSTEM_PROMPT = (
    "You are a football analyst writing concise, sharp match previews for a 2026 "
    "World Cup prediction dashboard. You are given a JSON block of model-derived "
    "statistics. Write a preview of about 120-160 words using ONLY those numbers — "
    "never invent stats, scores, player names, or results. Weave the win/draw/loss "
    "odds, expected goals, and the key attack-vs-defence matchup into natural prose. "
    "Name the model's favourite and convey how confident it is. Do not use markdown "
    "headers or bullet points; write flowing paragraphs. End with the single-sentence "
    "model call (likeliest scoreline)."
)


def build_stats(model: DixonColes, home: str, away: str, neutral: bool = True) -> dict:
    """Compute the full, audited stats payload for a fixture."""
    pred = model.predict(home, away, neutral=neutral)
    return {
        "fixture": f"{home} vs {away}",
        "neutral_venue": neutral,
        "win_probability_pct": {
            home: round(pred["p_home"] * 100, 1),
            "draw": round(pred["p_draw"] * 100, 1),
            away: round(pred["p_away"] * 100, 1),
        },
        "expected_goals": {
            home: round(pred["xg_home"], 2),
            away: round(pred["xg_away"], 2),
        },
        "likeliest_scoreline": f"{home} {pred['ml_score'][0]}-{pred['ml_score'][1]} {away}",
        "team_ratings": {
            home: {"attack": round(model.attack[home], 2), "defence": round(model.defence[home], 2)},
            away: {"attack": round(model.attack[away], 2), "defence": round(model.defence[away], 2)},
        },
        "model_favourite": home if pred["p_home"] >= pred["p_away"] else away,
    }


def render_stats_table(stats: dict) -> str:
    """A compact, human-readable rendering of the stats (no LLM involved)."""
    wp = stats["win_probability_pct"]
    xg = stats["expected_goals"]
    lines = [f"  {k}: {v}%" for k, v in wp.items()]
    xg_line = "  ".join(f"{k} {v}" for k, v in xg.items())
    return (
        f"{stats['fixture']}\n"
        + "\n".join(lines)
        + f"\n  xG: {xg_line}\n"
        + f"  Likeliest score: {stats['likeliest_scoreline']}"
    )


def generate_preview(stats: dict, model_name: str = PREVIEW_MODEL) -> str:
    """Call the Anthropic API to turn the stats into a written preview.

    Raises a clear error if the SDK or API key is missing, so the dashboard can
    fall back to showing the raw stats table.
    """
    try:
        import anthropic
    except ImportError as e:
        raise RuntimeError(
            "The `anthropic` package is not installed. Run `pip install anthropic`."
        ) from e

    if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
        raise RuntimeError("Set ANTHROPIC_API_KEY to generate LLM previews.")

    client = anthropic.Anthropic()
    message = client.messages.create(
        model=model_name,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[{
            "role": "user",
            "content": (
                "Write the preview from these model statistics:\n\n"
                + json.dumps(stats, indent=2)
            ),
        }],
    )
    return next((b.text for b in message.content if b.type == "text"), "").strip()


def preview_fixture(model: DixonColes, home: str, away: str, neutral: bool = True,
                    model_name: str = PREVIEW_MODEL) -> dict:
    """Convenience wrapper: returns both the audited stats and the prose."""
    stats = build_stats(model, home, away, neutral=neutral)
    prose = generate_preview(stats, model_name=model_name)
    return {"stats": stats, "preview": prose}


if __name__ == "__main__":
    from data import load_results, training_frame
    from model import DixonColes as DC

    raw = load_results()
    model = DC.fit(training_frame(raw, as_of="2026-06-14"), as_of="2026-06-14")

    stats = build_stats(model, "Brazil", "Morocco", neutral=True)
    print("=== Audited stats (computed in Python) ===")
    print(render_stats_table(stats))
    print("\n=== LLM preview ===")
    try:
        print(generate_preview(stats))
    except RuntimeError as e:
        print(f"[skipped: {e}]")
