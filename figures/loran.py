"""Loran-C transmission sequence (Lab 5, section 5).

The timing follows Mazur (1971), NASA TM X-65515, Figure 1 (eight pulses 1 ms apart,
the master's ninth pulse 2 ms after the eighth), with the emission delays of the Lessay
chain (GRI 6731) from the European Loran-C Website (see LORAN_CHAINS in labs/utils.py).
"""

import sys

from style import LANGUAGES, NAVY, RED, ROOT, plt, save

sys.path.insert(0, str(ROOT / "labs"))
from utils import LORAN_CHAINS  # noqa: E402

GRI = 6731
MASTER = (0, 1, 2, 3, 4, 5, 6, 7, 9)  # pulse times in ms after the start of the group
SECONDARY = (0, 1, 2, 3, 4, 5, 6, 7)

TEXT = {
    "en": {
        "group_title": "One group: eight pulses 1 ms apart; the master adds a ninth",
        "master": "master",
        "secondary": "secondary",
        "ninth": "9th pulse,\n2 ms later",
        "time_ms": "time (ms)",
        "chain_title": "One cycle of the Lessay chain, as transmitted (GRI 6731 = 67.31 ms)",
        "ed": "emission delay {d} ms",
        "gri": "the master again after 67.31 ms",
    },
    "pt": {
        "group_title": "Um grupo: oito impulsos separados de 1 ms; a estação mestra junta um nono",
        "master": "mestra",
        "secondary": "secundária",
        "ninth": "9.º impulso,\n2 ms depois",
        "time_ms": "tempo (ms)",
        "chain_title": "Um ciclo da cadeia de Lessay, tal como é emitido (GRI 6731 = 67,31 ms)",
        "ed": "atraso de emissão {d} ms",
        "gri": "de novo a mestra, 67,31 ms depois",
    },
}


def decimal(value, lang):
    """One decimal place, with a decimal comma in Portuguese."""
    text = f"{value:.1f}"
    return text.replace(".", ",") if lang == "pt" else text


def pulses(ax, start, times, color, height=1.0, width=0.25):
    for t in times:
        ax.bar(start + t, height, width=width, align="edge", color=color)


def sequence(lang):
    text = TEXT[lang]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(12, 6.5), height_ratios=(1, 1.2))
    pulses(top, 0, MASTER, RED, width=0.12)
    pulses(top, 14, SECONDARY, NAVY, width=0.12)
    top.text(4, 1.12, text["master"], color=RED, ha="center")
    top.text(17.5, 1.12, text["secondary"], color=NAVY, ha="center")
    top.annotate(
        text["ninth"],
        xy=(9.06, 1.0),
        xytext=(10.0, 0.62),
        color=RED,
        fontsize=10,
        arrowprops={"arrowstyle": "->", "color": RED},
    )
    top.set_xlim(-0.5, 22.5)
    top.set_ylim(0, 1.35)
    top.set_yticks([])
    top.set_xticks(range(0, 23))
    top.set_xlabel(text["time_ms"])
    top.set_title(text["group_title"])

    chain = LORAN_CHAINS[GRI]
    for name, delay in chain.items():
        start = delay / 1000
        master = delay == 0
        pulses(bottom, start, MASTER if master else SECONDARY, RED if master else NAVY)
        bottom.text(start + 4, 1.1, name, ha="center", color=RED if master else NAVY)
        if not master:
            level = 1.25 + 0.25 * list(chain).index(name)
            bottom.annotate(
                "",
                xy=(start, level),
                xytext=(0, level),
                arrowprops={"arrowstyle": "->", "color": "0.3"},
            )
            bottom.text(
                start / 2, level + 0.04, text["ed"].format(d=decimal(start, lang)), ha="center"
            )
    pulses(bottom, GRI / 100, MASTER, RED)
    bottom.annotate(
        text["gri"],
        xy=(GRI / 100, 0.5),
        xytext=(51, 0.45),
        arrowprops={"arrowstyle": "->", "color": RED},
        color=RED,
        fontsize=10,
    )
    bottom.set_xlim(-1, 80)
    bottom.set_ylim(0, 2.25)
    bottom.set_yticks([])
    bottom.set_xlabel(text["time_ms"])
    bottom.set_title(text["chain_title"], pad=14)
    for ax in (top, bottom):
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    fig.tight_layout()
    save(fig, "loran_sequence", lang, folder="loran")


if __name__ == "__main__":
    for language in LANGUAGES:
        sequence(language)
