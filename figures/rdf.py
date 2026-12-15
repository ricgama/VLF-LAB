"""Illustrations of radio direction finding with crossed loops (Lab 6).

Diagrams only, no recording: a loop and its figure eight, two crossed loops, front and
back with the vertical antenna, the Watson-Watt display, and the real directions of the
Todmorden loops.
"""

import numpy as np
from matplotlib.patches import FancyArrowPatch
from style import LANGUAGES, NAVY, RED, plt, save

GREY = "0.55"

TEXT = {
    "en": {
        "loop_title": "A loop seen from above",
        "loop_wire": "loop (the wire is\nin this plane)",
        "axis": "axis",
        "max": "along the axis:\nlargest signal",
        "null": "at 90°: no signal\n(a null)",
        "angle": "at angle A:\nfraction cos A",
        "eight_title": "Signal for each direction: a figure eight",
        "crossed_title": "Two crossed loops share the wave between them",
        "ns": "north–south loop",
        "ew": "east–west loop",
        "wave": "wave from A = 60°",
        "h_ns": "H cos A = 0.50 H\n(north–south loop)",
        "h_ew": "H sin A = 0.87 H\n(east–west loop)",
        "sense_title": "Front or back: only the vertical antenna keeps its sign",
        "from": "wave from {a}°",
        "rows": ("north–south loop", "east–west loop", "vertical antenna"),
        "time": "time (one cycle)",
        "ww_title": "Watson-Watt display: east–west loop against north–south loop",
        "in_step": "loops in step (δ = 0°): a line along the direction",
        "blurred": "loops out of step (δ = 25°): the line opens into an ellipse",
        "tilt_title": "The Todmorden loops are not exactly north–south and east–west",
        "loop82": "loop 1, axis 82°",
        "loop10": "loop 2, axis 10°",
    },
    "pt": {
        "loop_title": "Um quadro visto de cima",
        "loop_wire": "quadro (o fio está\nneste plano)",
        "axis": "eixo",
        "max": "ao longo do eixo:\nsinal máximo",
        "null": "a 90°: sem sinal\n(um nulo)",
        "angle": "com ângulo A:\nfração cos A",
        "eight_title": "Sinal para cada direção: um oito",
        "crossed_title": "Dois quadros cruzados repartem a onda entre si",
        "ns": "quadro norte–sul",
        "ew": "quadro este–oeste",
        "wave": "onda vinda de A = 60°",
        "h_ns": "H cos A = 0,50 H\n(quadro norte–sul)",
        "h_ew": "H sin A = 0,87 H\n(quadro este–oeste)",
        "sense_title": "Frente ou trás: só a antena vertical mantém o sinal",
        "from": "onda vinda de {a}°",
        "rows": ("quadro norte–sul", "quadro este–oeste", "antena vertical"),
        "time": "tempo (um ciclo)",
        "ww_title": "Ecrã de Watson-Watt: quadro este–oeste contra quadro norte–sul",
        "in_step": "quadros em fase (δ = 0°): uma reta na direção da onda",
        "blurred": "quadros desfasados (δ = 25°): a reta abre numa elipse",
        "tilt_title": "Os quadros de Todmorden não estão exatamente a norte–sul e este–oeste",
        "loop82": "quadro 1, eixo a 82°",
        "loop10": "quadro 2, eixo a 10°",
    },
}


def direction(azimuth):
    """Unit vector (east, north) for an azimuth in degrees."""
    a = np.radians(azimuth)
    return np.array([np.sin(a), np.cos(a)])


def arrow(ax, start, end, color, width=2.0, style="-|>"):
    ax.add_patch(
        FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=18, color=color, lw=width)
    )


def compass(ax, lang, size=1.25):
    labels = ("N", "E", "S", "W" if lang == "en" else "O")
    for azimuth, label in zip((0, 90, 180, 270), labels, strict=False):
        x, y = direction(azimuth) * size
        ax.text(x, y, label, ha="center", va="center", fontsize=12, color=GREY, weight="bold")


def flat(ax, size=1.45):
    ax.set_aspect("equal")
    ax.set_xlim(-size, size)
    ax.set_ylim(-size, size)
    ax.axis("off")


def loop(lang):
    text = TEXT[lang]
    fig = plt.figure(figsize=(12, 5.5))
    ax = fig.add_subplot(1, 2, 1)
    flat(ax, 1.6)
    ax.plot([0, 0], [-0.45, 0.45], color=NAVY, linewidth=7, solid_capstyle="round")
    ax.plot([0, 0], [-1.2, 1.2], color=NAVY, linewidth=0.8, linestyle=":")
    ax.text(0.08, 1.15, text["axis"], color=NAVY, fontsize=10)
    ax.text(0.12, -0.75, text["loop_wire"], color=NAVY, fontsize=9)
    for azimuth, label, color, place in (
        (0, text["max"], RED, (-0.95, 1.25)),
        (90, text["null"], GREY, (0.75, 0.25)),
        (300, text["angle"], NAVY, (-1.55, 0.85)),
    ):
        start = direction(azimuth) * 1.3
        arrow(ax, start, direction(azimuth) * 0.55, color)
        ax.text(*place, label, fontsize=9.5, color=color)
    ax.set_title(text["loop_title"])
    polar = fig.add_subplot(1, 2, 2, projection="polar")
    polar.set_theta_zero_location("N")
    polar.set_theta_direction(-1)
    angle = np.radians(np.arange(361))
    polar.plot(angle, np.abs(np.cos(angle)), color=NAVY, linewidth=2)
    polar.plot(np.radians([300, 300]), [0, abs(np.cos(np.radians(300)))], color=NAVY)
    polar.plot([np.radians(300)], [abs(np.cos(np.radians(300)))], "o", color=NAVY)
    polar.set_yticks([0.5, 1])
    polar.set_title(text["eight_title"])
    save(fig, "rdf_loop", lang, folder="rdf")


def crossed(lang):
    text = TEXT[lang]
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    flat(ax)
    ax.plot([0, 0], [-0.4, 0.4], color=NAVY, linewidth=7, solid_capstyle="round")
    ax.plot([-0.4, 0.4], [0, 0], color=RED, linewidth=7, solid_capstyle="round")
    ax.text(0.06, -0.62, text["ns"], color=NAVY, fontsize=10)
    ax.text(0.45, -0.12, text["ew"], color=RED, fontsize=10)
    compass(ax, lang)
    a = 60
    tip = direction(a) * 1.0
    arrow(ax, tip * 1.15, (0, 0), "black", width=2.5)
    ax.text(*(tip * 1.18 + (0.02, 0.05)), text["wave"], fontsize=11)
    ax.plot([0, tip[0]], [tip[1], tip[1]], color=RED, linestyle="--", linewidth=1)
    ax.plot([tip[0], tip[0]], [0, tip[1]], color=NAVY, linestyle="--", linewidth=1)
    arrow(ax, (0, 0), (0, tip[1]), NAVY, width=3)
    arrow(ax, (0, 0), (tip[0], 0), RED, width=3)
    ax.text(-0.95, tip[1] / 2, text["h_ns"], color=NAVY, fontsize=10)
    ax.text(tip[0] / 2 - 0.3, -0.35, text["h_ew"], color=RED, fontsize=10)
    ax.set_title(text["crossed_title"])
    save(fig, "rdf_crossed", lang, folder="rdf")


def sense(lang):
    text = TEXT[lang]
    t = np.linspace(0, 1, 400)
    carrier = np.sin(2 * np.pi * t)
    fig, axes = plt.subplots(3, 2, figsize=(11, 6), sharex=True, sharey=True)
    for column, a in enumerate((60, 240)):
        gains = (np.cos(np.radians(a)), np.sin(np.radians(a)), 1.0)
        for row, (gain, name) in enumerate(zip(gains, text["rows"], strict=False)):
            ax = axes[row, column]
            color = (NAVY, RED, "black")[row]
            ax.plot(t, gain * carrier, color=color, linewidth=2)
            ax.axhline(0, color=GREY, linewidth=0.5)
            ax.set_yticks([])
            ax.set_xticks([])
            if column == 0:
                ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=10)
        axes[0, column].set_title(text["from"].format(a=a))
        axes[-1, column].set_xlabel(text["time"])
    fig.suptitle(text["sense_title"])
    fig.tight_layout()
    save(fig, "rdf_sense", lang, folder="rdf")


def watson_watt(lang):
    text = TEXT[lang]
    phase = np.linspace(0, 2 * np.pi, 400)
    a = 60
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.8))
    for ax, delta, title in zip(axes, (0, 25), (text["in_step"], text["blurred"]), strict=False):
        flat(ax, 1.3)
        circle = np.linspace(0, 2 * np.pi, 200)
        ax.plot(np.cos(circle) * 1.1, np.sin(circle) * 1.1, color=GREY, linewidth=0.8)
        compass(ax, lang, 1.22)
        h_ns = np.cos(np.radians(a)) * np.sin(phase)
        h_ew = np.sin(np.radians(a)) * np.sin(phase + np.radians(delta))
        ax.plot(h_ew, h_ns, color=RED, linewidth=2.5)
        ax.plot(
            *zip(-direction(a) * 1.1, direction(a) * 1.1, strict=False), color=NAVY, linestyle=":"
        )
        ax.set_title(title, fontsize=10)
    fig.suptitle(text["ww_title"])
    save(fig, "rdf_watson_watt", lang, folder="rdf")


def tilt(lang):
    text = TEXT[lang]
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    flat(ax, 1.35)
    circle = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(circle), np.sin(circle), color=GREY, linewidth=0.6)
    compass(ax, lang, 1.17)
    for azimuth in (0, 90):
        ax.plot(
            *zip(-direction(azimuth), direction(azimuth), strict=False), color=GREY, linestyle=":"
        )
    for azimuth, label, color, place in (
        (82, text["loop82"], RED, (0.35, 0.3)),
        (10, text["loop10"], NAVY, (0.2, 0.85)),
    ):
        ax.plot(
            *zip(-direction(azimuth), direction(azimuth), strict=False), color=color, linewidth=3
        )
        ax.text(*place, label, color=color, fontsize=11)
    ax.set_title(text["tilt_title"], fontsize=10.5)
    save(fig, "rdf_tilt", lang, folder="rdf")


if __name__ == "__main__":
    for language in LANGUAGES:
        loop(language)
        crossed(language)
        sense(language)
        watson_watt(language)
        tilt(language)
