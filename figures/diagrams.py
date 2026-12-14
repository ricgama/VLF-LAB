"""Diagrams of the MSF and DCF77 time codes (vector SVG, one per language).

Sources: NPL, "MSF 60 kHz Time and Date Code" (2019); PTB, "DCF77 time code".
"""

import numpy as np
from style import LANGUAGES, NAVY, RED, plt, save

TEXT = {
    "en": {
        "year": "Year",
        "month": "Month",
        "day": "Day of\nmonth",
        "weekday": "Day of\nweek",
        "hour": "Hour",
        "minute": "Minute",
        "dut1": "DUT1 (bits B)",
        "parity": "P (54B–57B): odd parity",
        "id": "Minute identifier (bits A): 01111110",
        "marker": "0: minute marker",
        "stw": "53B: summer time change soon",
        "summer": "58B: summer time",
        "msf_note": "Black: bits A        Red: bits B",
        "warning": "Weather and\ncivil warnings",
        "control": "Control\nbits",
        "dcf_marker": "0: start of minute (always 0)",
        "no_mark": "59: no pulse",
        "dcf_note": "P1, P2, P3: even parity",
        "amplitude": "Carrier amplitude",
        "value": "value {}",
        "first": "second 0",
        "last": "second 59",
        "msf_title": "MSF: carrier off at the start of each second",
        "dcf_title": "DCF77: carrier reduced at the start of each second",
    },
    "pt": {
        "year": "Ano",
        "month": "Mês",
        "day": "Dia do\nmês",
        "weekday": "Dia da\nsemana",
        "hour": "Hora",
        "minute": "Minuto",
        "dut1": "DUT1 (bits B)",
        "parity": "P (54B–57B): paridade ímpar",
        "id": "Identificador do minuto (bits A): 01111110",
        "marker": "0: marcador de minuto",
        "stw": "53B: mudança de hora próxima",
        "summer": "58B: hora de verão",
        "msf_note": "Preto: bits A        Vermelho: bits B",
        "warning": "Meteorologia e\nalertas civis",
        "control": "Bits de\ncontrolo",
        "dcf_marker": "0: início do minuto (sempre 0)",
        "no_mark": "59: sem impulso",
        "dcf_note": "P1, P2, P3: paridade par",
        "amplitude": "Amplitude da portadora",
        "value": "valor {}",
        "first": "segundo 0",
        "last": "segundo 59",
        "msf_title": "MSF: portadora desligada no início de cada segundo",
        "dcf_title": "DCF77: portadora reduzida no início de cada segundo",
    },
}


def angle(second):
    """Angle of a second on the clock face: 0 at the top, clockwise."""
    return np.radians(90 - 6 * second)


def point(radius, second):
    return radius * np.cos(angle(second)), radius * np.sin(angle(second))


def clock_face(title, note):
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-1.75, 1.75)
    ax.set_ylim(-1.75, 1.75)
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color=NAVY, linewidth=5))
    for second in range(60):
        inner, outer = (0.93, 1.07) if second % 10 == 0 else (0.96, 1.04)
        ax.plot(
            *zip(point(inner, second), point(outer, second), strict=True), color="black", lw=1.2
        )
        if second % 5 == 0:
            ax.text(*point(0.86, second), str(second), ha="center", va="center", fontsize=10)
    ax.text(0, 0.05, title, ha="center", va="center", fontsize=30)
    ax.text(0, -0.17, note, ha="center", va="center", fontsize=10)
    return fig, ax


def field(ax, first, last, label, radius=1.27, color="black", label_radius=None):
    """Arc over seconds first..last with a label."""
    seconds = np.linspace(first - 0.4, last + 0.4, 50)
    ax.plot(*point(radius, seconds), color=color, linewidth=1.5)
    for end in (first - 0.4, last + 0.4):
        ax.plot(
            *zip(point(radius - 0.04, end), point(radius + 0.04, end), strict=True),
            color=color,
            linewidth=1.2,
        )
    middle = (first + last) / 2
    x, y = point(label_radius or radius + 0.1, middle)
    horizontal = "left" if x > 0.25 else "right" if x < -0.25 else "center"
    ax.text(x, y, label, ha=horizontal, va="center", fontsize=12, color=color)


def weights(ax, first, values, radius=1.14, color="black"):
    for offset, value in enumerate(values):
        x, y = point(radius, first + offset)
        ax.text(x, y, str(value), ha="center", va="center", fontsize=8, color=color)


def msf_code(lang):
    t = TEXT[lang]
    fig, ax = clock_face("MSF", t["msf_note"])
    for first, last, name, values in (
        (17, 24, "year", [80, 40, 20, 10, 8, 4, 2, 1]),
        (25, 29, "month", [10, 8, 4, 2, 1]),
        (30, 35, "day", [20, 10, 8, 4, 2, 1]),
        (36, 38, "weekday", [4, 2, 1]),
        (39, 44, "hour", [20, 10, 8, 4, 2, 1]),
        (45, 51, "minute", [40, 20, 10, 8, 4, 2, 1]),
    ):
        weights(ax, first, values)
        field(ax, first, last, t[name])
    field(ax, 1, 16, t["dut1"], color=RED)
    weights(ax, 1, [*range(1, 9), *range(-1, -9, -1)], color=RED)
    weights(ax, 54, ["P", "P", "P", "P"], color=RED)
    field(ax, 54, 57, "", radius=1.22, color=RED)
    field(ax, 52, 59, "", radius=1.42)
    ax.text(-0.5, 1.53, t["id"], ha="center", fontsize=11)
    ax.text(0, 1.68, t["marker"], ha="center", fontsize=11)
    ax.plot([0, 0], [1.08, 1.64], color="black", linewidth=0.8, linestyle=":")
    weights(ax, 53, ["53B"], radius=0.73, color=RED)
    weights(ax, 58, ["58B"], radius=0.73, color=RED)
    ax.text(
        0, -0.42, f"{t['stw']}\n{t['summer']}\n{t['parity']}", ha="center", fontsize=10, color=RED
    )
    save(fig, "msf_code", lang, "svg")


def dcf77_code(lang):
    t = TEXT[lang]
    fig, ax = clock_face("DCF77", t["dcf_note"])
    for first, last, name, values in (
        (21, 27, "minute", [1, 2, 4, 8, 10, 20, 40]),
        (29, 34, "hour", [1, 2, 4, 8, 10, 20]),
        (36, 41, "day", [1, 2, 4, 8, 10, 20]),
        (42, 44, "weekday", [1, 2, 4]),
        (45, 49, "month", [1, 2, 4, 8, 10]),
        (50, 57, "year", [1, 2, 4, 8, 10, 20, 40, 80]),
    ):
        weights(ax, first, values)
        field(ax, first, last, t[name])
    for second, label in ((28, "P1"), (35, "P2"), (58, "P3")):
        weights(ax, second, [label], color=RED)
    weights(ax, 15, ["R", "A1", "Z1", "Z2", "A2", "S"])
    field(ax, 15, 20, t["control"])
    field(ax, 1, 14, t["warning"])
    ax.text(0, 1.5, t["dcf_marker"], ha="center", fontsize=11)
    ax.plot([0, 0], [1.08, 1.45], color="black", linewidth=0.8, linestyle=":")
    x, y = point(1.28, 59)
    ax.text(x - 0.05, y, t["no_mark"], ha="right", fontsize=11)
    save(fig, "dcf77_code", lang, "svg")


def pulses(ax, seconds, low_level, amplitude):
    """Draw seconds side by side. Each one: (list of reduced intervals, label)."""
    for index, (reduced, label) in enumerate(seconds):
        start = index * 1.35
        time = np.linspace(0, 1, 1000, endpoint=False)
        level = np.ones_like(time)
        for begin, end in reduced:
            level[(time >= begin) & (time < end)] = low_level
        ax.fill_between(start + time, level, color=(0.7, 0.7, 1.0), linewidth=0)
        ax.plot(start + time, level, color=(0, 0, 0.85), linewidth=2)
        for edge in (start, start + 1):
            ax.axvline(edge, color="black", linestyle="--", linewidth=0.8)
        for begin, end in reduced:
            ax.text(start + (begin + end) / 2, 1.08, f"{end - begin:.1f} s", ha="center")
        ax.text(start + 0.5, -0.17, "1 s", ha="center")
        ax.text(start + 0.5, -0.45, label, ha="center", va="top", fontsize=12)
    ax.set_xlim(-0.2, len(seconds) * 1.35 - 0.2)
    ax.set_ylim(-0.02, 1.25)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.set_ylabel(amplitude)
    ax.spines[["top", "right"]].set_visible(False)


def msf_signal(lang):
    t = TEXT[lang]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5))
    pulses(
        axes[0],
        [([(0, 0.5)], t["first"]), ([(0, 0.1)], "A = 0\nB = 0")],
        0.0,
        t["amplitude"],
    )
    pulses(
        axes[1],
        [
            ([(0, 0.2)], "A = 1\nB = 0"),
            ([(0, 0.3)], "A = 1\nB = 1"),
            ([(0, 0.1), (0.2, 0.3)], "A = 0\nB = 1"),
        ],
        0.0,
        t["amplitude"],
    )
    axes[0].set_title(t["msf_title"])
    fig.tight_layout(h_pad=4)
    save(fig, "msf_signal", lang, "svg")


def dcf77_signal(lang):
    t = TEXT[lang]
    fig, ax = plt.subplots(figsize=(10, 3.2))
    pulses(
        ax,
        [
            ([(0, 0.1)], t["value"].format(0)),
            ([(0, 0.2)], t["value"].format(1)),
            ([], t["last"]),
        ],
        0.15,
        t["amplitude"],
    )
    ax.set_title(t["dcf_title"])
    save(fig, "dcf77_signal", lang, "svg")


if __name__ == "__main__":
    for language in LANGUAGES:
        for make in (msf_code, dcf77_code, msf_signal, dcf77_signal):
            make(language)
