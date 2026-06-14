"""Render the predicted knockout bracket as a two-sided HTML/CSS graphic.

Takes the `bracket` dict from `simulate.SimResult` (each FIFA match number 73-104
mapped to {a, b, w, pa}) and lays it out as the classic World Cup bracket: two
halves of 16 teams converging on the final, with the model's predicted winner of
each match highlighted and the champion in the middle.

The layout is a recursive flex tree — each match centres vertically against its
two feeder matches, and connector lines are drawn with CSS. No JS, no images.
"""

from __future__ import annotations

from flags import flag

# Which two earlier matches feed each match (None => Round-of-32 leaf).
FEEDERS = {
    89: (74, 77), 90: (73, 75), 91: (76, 78), 92: (79, 80),
    93: (83, 84), 94: (81, 82), 95: (86, 88), 96: (85, 87),
    97: (89, 90), 98: (93, 94), 99: (91, 92), 100: (95, 96),
    101: (97, 98), 102: (99, 100),
}

_CSS = """
<style>
.bk{--line:#9fb0c9;--win:#fde68a;--winbd:#d4a017;
  font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
  display:flex;align-items:center;justify-content:center;padding:12px 4px;background:#fff;}
.bk .node{display:flex;align-items:center;}
.bk .r .node{flex-direction:row-reverse;}
.bk .children{display:flex;flex-direction:column;align-self:stretch;}
.bk .children>.node{flex:1 1 0;}
.bk .box{width:172px;box-sizing:border-box;margin:3px 0;background:#fff;
  border:1px solid #cbd5e1;border-radius:5px;overflow:hidden;
  font-size:11px;box-shadow:0 1px 2px rgba(0,0,0,.06);}
.bk .team{padding:3px 7px;display:flex;align-items:center;gap:5px;
  white-space:nowrap;color:#475569;}
.bk .team+.team{border-top:1px solid #eef2f7;}
.bk .team.w{background:var(--win);color:#1f2937;font-weight:700;}
.bk .team .nm{flex:1;overflow:hidden;text-overflow:ellipsis;}
.bk .team .fl{margin-right:4px;}
.bk .team .gl{width:14px;text-align:center;font-weight:700;
  font-variant-numeric:tabular-nums;color:#334155;}
.bk .team.w .gl{color:#92670a;}
.bk .team .pc{width:30px;text-align:right;color:#94a3b8;font-size:10px;
  font-variant-numeric:tabular-nums;}
.bk .team.w .pc{color:#a87b12;}
.bk .conn{width:22px;align-self:stretch;position:relative;flex:none;}
.bk .conn i{position:absolute;background:var(--line);}
.bk .conn .v{width:2px;left:50%;top:25%;height:50%;}
.bk .conn .h1{height:2px;top:25%;left:0;width:50%;}
.bk .conn .h2{height:2px;top:75%;left:0;width:50%;}
.bk .conn .hp{height:2px;top:50%;left:50%;width:50%;}
.bk .r .conn .h1,.bk .r .conn .h2{left:50%;}
.bk .r .conn .hp{left:0;}
.bk .centre{display:flex;flex-direction:column;align-items:center;justify-content:center;
  margin:0 6px;gap:8px;}
.bk .final{width:170px;border:2px solid var(--winbd);border-radius:6px;background:#fffdf5;}
.bk .champ{font-size:13px;font-weight:800;color:#1f2937;letter-spacing:.04em;
  background:var(--win);border:1px solid var(--winbd);border-radius:6px;
  padding:8px 16px;text-align:center;}
.bk .champ small{display:block;font-size:9px;font-weight:600;color:#92670a;letter-spacing:.12em;}
.bk .rndlbl{font-size:9px;font-weight:700;color:#94a3b8;letter-spacing:.08em;text-align:center;}
</style>
"""


def _team_row(name: str, goals: int, is_winner: bool, pct: int | None) -> str:
    cls = "team w" if is_winner else "team"
    fl = flag(name)
    nm = f"<span class='fl'>{fl}</span>{name}" if fl else name
    gl = f"<span class='gl'>{goals}</span>" if goals is not None else ""
    pc = f"<span class='pc'>{pct}%</span>" if pct is not None else ""
    return f"<div class='{cls}'><span class='nm'>{nm}</span>{gl}{pc}</div>"


def _box(match: dict) -> str:
    """A match box: each team with its predicted goals (likeliest scoreline) and
    advance probability; the predicted winner is highlighted."""
    a, b, w, pa = match["a"], match["b"], match["w"], match["pa"]
    ga, gb = match.get("ga"), match.get("gb")
    pw_a, pw_b = (pa, 100 - pa) if w == a else (100 - pa, pa)
    return (
        "<div class='box'>"
        + _team_row(a, ga, w == a, pw_a)
        + _team_row(b, gb, w == b, pw_b)
        + "</div>"
    )


def _node(mno: int, matches: dict, side: str) -> str:
    box = _box(matches[mno])
    feeders = FEEDERS.get(mno)
    if feeders is None:                       # Round-of-32 leaf
        return f"<div class='node'>{box}</div>"
    c1 = _node(feeders[0], matches, side)
    c2 = _node(feeders[1], matches, side)
    conn = "<div class='conn'><i class='v'></i><i class='h1'></i><i class='h2'></i><i class='hp'></i></div>"
    return (
        "<div class='node'>"
        f"<div class='children'>{c1}{c2}</div>"
        f"{conn}"
        f"<div class='parent'>{box}</div>"
        "</div>"
    )


def bracket_html(bracket: dict) -> str:
    """Full HTML (with styles) for the predicted bracket."""
    matches = bracket["matches"]
    left = f"<div class='half l'>{_node(101, matches, 'l')}</div>"
    right = f"<div class='half r'>{_node(102, matches, 'r')}</div>"
    centre = (
        "<div class='centre'>"
        "<div class='rndlbl'>FINAL</div>"
        f"<div class='final'>{_box(matches[104])}</div>"
        f"<div class='champ'><small>CHAMPIONS</small>{flag(bracket['champion'])} {bracket['champion']}</div>"
        "</div>"
    )
    return _CSS + f"<div class='bk'>{left}{centre}{right}</div>"


# Approximate pixel height for the Streamlit iframe (16 R32 boxes per side).
BRACKET_PX_HEIGHT = 1180
