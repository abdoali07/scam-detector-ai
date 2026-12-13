"""Figure 1: Initial State and Goal States of the Scam Detection agent.

Run from the project root:  python src/diagrams.py
All numbers come from the real project code (preprocessor + search_engine),
so the figure always matches what the app does.

Arabic text: uses arabic-reshaper + python-bidi when installed
(pip install arabic-reshaper python-bidi), otherwise a small built-in fallback.
"""
import os
import sys
import textwrap
import unicodedata
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from preprocessor import extract_features
from search_engine import ScamSearchProblem, run_astar, THRESHOLD

# ---------------- Arabic display helper ----------------
try:
    import arabic_reshaper
    from bidi.algorithm import get_display

    def ar(text):
        return get_display(arabic_reshaper.reshape(text))
except ImportError:
    _FORMS, _LIGA = {}, {}
    for _cp in range(0xFE70, 0xFEFF):
        _d = unicodedata.decomposition(chr(_cp)).split()
        if len(_d) == 2 and _d[0].startswith("<"):
            _FORMS.setdefault(chr(int(_d[1], 16)), {})[_d[0].strip("<>")] = chr(_cp)
        elif len(_d) == 3 and _d[0] in ("<isolated>", "<final>"):
            _LIGA.setdefault((chr(int(_d[1], 16)), chr(int(_d[2], 16))), {})[_d[0].strip("<>")] = chr(_cp)

    def _shape(text):
        out, i, n = [], 0, len(text)
        joins_next = lambda c: c in _FORMS and "initial" in _FORMS[c]
        for i, c in enumerate(text):
            pass
        i = 0
        while i < n:
            c = text[i]
            prev_ok = bool(out) and out[-1][1]          # previous letter connects to us
            if c == "ل" and i + 1 < n and (c, text[i + 1]) in _LIGA:
                lig = _LIGA[(c, text[i + 1])]
                out.append((lig["final"] if prev_ok and "final" in lig else lig["isolated"], False))
                i += 2
                continue
            if c in _FORMS:
                nxt_ok = joins_next(c) and i + 1 < n and text[i + 1] in _FORMS and "final" in _FORMS[text[i + 1]]
                f = _FORMS[c]
                if prev_ok and nxt_ok and "medial" in f:
                    form = f["medial"]
                elif prev_ok and "final" in f:
                    form = f["final"]
                elif nxt_ok and "initial" in f:
                    form = f["initial"]
                else:
                    form = f.get("isolated", c)
                out.append((form, nxt_ok))
            else:
                out.append((c, False))
            i += 1
        return [ch for ch, _ in out]

    def ar(text):
        chars = _shape(text)
        runs, cur, cur_ltr = [], "", None
        for ch in chars:                              # Latin letters / digits stay left-to-right
            ltr = ch.isascii() and ch.isalnum()
            if cur_ltr is None or ltr == cur_ltr:
                cur += ch
            else:
                runs.append((cur, cur_ltr))
                cur = ch
            cur_ltr = ltr
        if cur:
            runs.append((cur, cur_ltr))
        return "".join(r if ltr else r[::-1] for r, ltr in reversed(runs))


def wrap_ar(text, width):
    """Wrap first (logical order), then shape every line separately."""
    return "\n".join(ar(line) for line in textwrap.wrap(text, width))


# ---------------- Example messages (all three languages) ----------------
ENTRIES = [
    ("AR", "مبروك كسبت 5000 جنيه! ابعت صورة البطاقة على 01012345678"),
    ("Franco", "mabrouk kasebt 5000 geneh! eb3at sora el bta2a 3ala 01012345678"),
    ("EN", "Congratulations! You have won 5000 EGP. Send your card details to 01012345678"),
]
SAFE_MSG = "كود التحقق الخاص بك هو 894120 لا تشاركه مع احد"

SHORT = ["NLP", "Link", "Secret", "Lure", "Phone"]
NAVY, BLUE, RED, GREEN, GRAY = "#0f172a", "#1d4ed8", "#b91c1c", "#15803d", "#475569"
MONO, SANS = "DejaVu Sans Mono", "DejaVu Sans"


def analyse(msg):
    """Run the real pipeline and replay A*'s final state."""
    feats = extract_features(msg)
    prob = ScamSearchProblem(feats)
    res = run_astar(prob)
    names = [c[0] for c in prob.checks]
    done, risk = [], prob.start_risk
    for step in res["steps"]:
        name, pts = step.rsplit(" (+", 1)
        done.append(names.index(name))
        risk += int(pts.rstrip(")"))
    left = [i for i in range(len(prob.checks)) if i not in done]
    return feats, prob, res, sorted(done), risk, sum(prob.checks[i][2] for i in left)


def box(ax, x, y, w, h, edge, face="white", lw=2.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=1.2",
                                ec=edge, fc=face, lw=lw))


def title(ax, x, y, s, color):
    ax.text(x, y, s, fontsize=13, fontweight="bold", color=color, va="top")


def arrow(ax, p1, p2, color=GRAY):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=22, lw=2.2, color=color))


def main():
    runs = [(tag, msg) + analyse(msg) for tag, msg in ENTRIES]
    _, _, f1, p1, r1, d1, risk1, rem1 = runs[0]           # Arabic message drives the detailed panels
    f2, p2, r2, d2, risk2, rem2 = analyse(SAFE_MSG)

    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")
    ax.text(50, 55, "Scam Detection Agent: Initial State and Goal States",
            ha="center", va="top", fontsize=19, fontweight="bold", color=NAVY)

    # ---- column 1: input messages in 3 languages + features ----
    box(ax, 2, 24, 28, 27, GRAY)
    title(ax, 3.2, 50, "INPUT  (AR / Franco / EN)", GRAY)
    y = 46.2
    for tag, msg, feats, prob, res, done, risk, rem in runs:
        ax.text(3.2, y, tag, fontsize=9.5, fontweight="bold", color="white", va="top",
                bbox=dict(boxstyle="round,pad=0.25", fc=BLUE, ec="none"))
        if tag == "AR":
            text, lh = wrap_ar(msg, 26), 1.45
            ax.text(29, y + 0.2, text, fontsize=10.5, va="top", ha="right",
                    family=SANS, color=NAVY, linespacing=1.4)
        else:
            text, lh = textwrap.fill(msg, 30), 1.3
            ax.text(9.6, y + 0.2, text, fontsize=9.5, va="top", family=MONO, color=NAVY,
                    linespacing=1.4)
        y -= text.count("\n") * lh + lh + 0.6              # height of the message block
        verdict = "SCAM" if res["is_scam"] else "SAFE"
        ex = "{" + ", ".join(SHORT[i] for i in done) + "}"
        ax.text(3.4, y, f"-> {verdict} {ex} cost {res['cost']}", fontsize=9.5, va="top",
                family=MONO, color=RED if res["is_scam"] else GREEN, fontweight="bold")
        y -= 3.0

    box(ax, 2, 3, 28, 19, GRAY)
    title(ax, 3.2, 21.2, "FEATURES  (Arabic message)", GRAY)
    rows = [("URL", f1["has_url"]), ("Asks secret data", f1["asks_secret"]),
            ("Prize / threat / money", f1["financial_lure"]), ("Phone number", f1["has_phone"]),
            ("Official notice", f1["is_legit_notice"])]
    y = 17.8
    for name, val in rows:
        ax.text(3.4, y, name, fontsize=11, va="top", color=NAVY)
        ax.text(28.6, y, "YES" if val else "no", fontsize=11, va="top", ha="right", fontweight="bold",
                color=RED if val else "#94a3b8")
        y -= 2.5
    ax.text(3.4, y - 0.2, f"ML model score: {p1.checks[0][1]} / 45", fontsize=11, va="top", color=BLUE,
            fontweight="bold")

    # ---- column 2: initial state + actions ----
    box(ax, 36, 36, 27, 15, BLUE, "#eff6ff")
    title(ax, 37.2, 50, "INITIAL STATE", BLUE)
    ax.text(37.4, 46.2, "done = { }\nrisk = 0\ncost = 0", fontsize=14, va="top", family=MONO,
            color=NAVY, linespacing=1.6)
    ax.text(37.4, 38.4, "(risk starts at -45 for official notices)", fontsize=9.5, va="top", color=GRAY)

    box(ax, 36, 3, 27, 31, GRAY)
    title(ax, 37.2, 33, "ACTIONS  (unused checks)", GRAY)
    ax.text(37.4, 29.4, f"{'check':<8}{'max pts':>8}{'cost':>6}", fontsize=12, va="top", family=MONO,
            color=GRAY)
    y = 26.2
    for i, (_, _, mx, cost) in enumerate(p1.checks):
        ax.text(37.4, y, f"{SHORT[i]:<8}{'+' + str(mx):>8}{cost:>6}", fontsize=12, va="top",
                family=MONO, color=NAVY)
        y -= 3.3
    ax.text(37.4, y - 0.4, "Path cost = sum of check costs", fontsize=10, va="top", color=GRAY,
            style="italic")

    # ---- column 3: goal states ----
    gx = 69
    box(ax, gx, 30, 29, 21, RED, "#fef2f2")
    title(ax, gx + 1.2, 50, "GOAL STATE 1:  SCAM", RED)
    ax.text(gx + 1.4, 46.3, f"risk >= {THRESHOLD}", fontsize=15, va="top", family=MONO,
            color=NAVY, fontweight="bold")
    ax.text(gx + 1.4, 42.6, "Evidence is enough, remaining\nchecks can be skipped.", fontsize=10.5,
            va="top", color=GRAY)
    ex = "{" + ", ".join(SHORT[i] for i in d1) + "}"
    ax.text(gx + 1.4, 36.6, f"Example (A*, Arabic message):\ndone = {ex}\nrisk = {risk1}   cost = {r1['cost']}",
            fontsize=11, va="top", family=MONO, color=RED, linespacing=1.5)

    box(ax, gx, 2, 29, 26, GREEN, "#f0fdf4")
    title(ax, gx + 1.2, 27, "GOAL STATE 2:  SAFE", GREEN)
    ax.text(gx + 1.4, 23.4, f"risk + remaining max < {THRESHOLD}", fontsize=13.5, va="top",
            family=MONO, color=NAVY, fontweight="bold")
    ax.text(gx + 1.4, 19.9, "Even if every unused check fired,\nthe message cannot reach scam.",
            fontsize=10.5, va="top", color=GRAY)
    ax.text(gx + 1.4, 15.6, "Example (A*, official OTP notice):", fontsize=10.5, va="top", family=MONO,
            color=GREEN)
    ax.text(gx + 27.6, 13.6, wrap_ar(SAFE_MSG, 30), fontsize=10.5, va="top", ha="right", family=SANS,
            color=NAVY, linespacing=1.4)
    ex = "{" + ", ".join(SHORT[i] for i in d2) + "}"
    ax.text(gx + 1.4, 8.6, f"done = {ex}\nrisk = {risk2} (+{rem2} left) = {risk2 + rem2}\ncost = {r2['cost']}",
            fontsize=10.5, va="top", family=MONO, color=GREEN, linespacing=1.5)

    # ---- arrows ----
    arrow(ax, (30.2, 43.5), (35.8, 43.5), BLUE)
    arrow(ax, (63.2, 31), (68.8, 37), RED)
    arrow(ax, (63.2, 20), (68.8, 14), GREEN)
    ax.text(50, 0.6, "Arabic, Franco and English go through one normalizer, so they share one state space "
            "(2^5 = 32 states).", ha="center", fontsize=11, color=GRAY)

    os.makedirs("figures", exist_ok=True)
    out = "figures/01_initial_and_goal_states.png"
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
    print("saved", out)
    for tag, msg, feats, prob, res, done, risk, rem in runs:
        print(tag, "->", "SCAM" if res["is_scam"] else "SAFE", done, "risk", risk, "cost", res["cost"])
    print("SAFE example ->", d2, risk2, rem2, r2["cost"], r2["is_scam"])


if __name__ == "__main__":
    main()