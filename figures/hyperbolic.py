"""Illustrations of hyperbolic navigation, used by Lab 5 (Alpha) and the Loran-C activity.

Three diagrams on a flat plane (distances in km) explain the idea step by step, and a
map of Europe shows the lines of the Alpha stations, after a chart by Paul Nicholson
(abelian.org/vlf/tmp/131110b.png, mirrored by klubnl.pl) with receivers marked on it.
"""

import sys

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import numpy as np
from style import LANGUAGES, NAVY, RED, ROOT, plt, save

sys.path.insert(0, str(ROOT / "labs"))
from utils import ALPHA_STATIONS, RECEIVING_SITES, distance_map  # noqa: E402

F0 = 1e6 / 1344  # Hz, the Alpha base frequency
BEAT_KM = 299_792.458 / F0  # wavelength of F2 - F1 = F0, about 403 km

TEXT = {
    "en": {
        "difference_title": "Same difference of distance: a hyperbola",
        "circles": "circles every 100 km around A and B",
        "line": "every point here is {d:.0f} km closer to B than to A",
        "receiver": "receiver",
        "fix_title": "A third transmitter gives a second line: the receiver is where they cross",
        "ab": "lines A minus B",
        "ac": "lines A minus C",
        "lanes_title": "Phase gives the difference only up to one wavelength: lanes",
        "lane_lines": "lines one wavelength apart (phase repeats)",
        "lane_ours": "the receiver's lane",
        "lane_note": "Phase alone cannot tell these lanes apart.\n"
        "A lower beat frequency (F2 - F1) gives wider lanes and picks the right one.",
        "km": "km",
        "europe_title": "Alpha lines over Europe, one every {w:.0f} km of difference (F2 - F1)",
        "nk": "Novosibirsk minus Krasnodar",
        "kk": "Khabarovsk minus Krasnodar",
    },
    "pt": {
        "difference_title": "A mesma diferença de distâncias: uma hipérbole",
        "circles": "círculos a cada 100 km à volta de A e de B",
        "line": "cada ponto aqui está {d:.0f} km mais perto de B do que de A",
        "receiver": "recetor",
        "fix_title": "Um terceiro emissor dá uma segunda linha: o recetor está onde se cruzam",
        "ab": "linhas A menos B",
        "ac": "linhas A menos C",
        "lanes_title": "A fase só dá a diferença a menos de um comprimento de onda: faixas",
        "lane_lines": "linhas a um comprimento de onda umas das outras (a fase repete-se)",
        "lane_ours": "a faixa do recetor",
        "lane_note": "Só com a fase não se distinguem estas faixas.\n"
        "Uma frequência de batimento mais baixa (F2 - F1) dá faixas largas e escolhe a certa.",
        "km": "km",
        "europe_title": "Linhas do Alpha sobre a Europa, uma a cada {w:.0f} km de diferença (F2 - F1)",
        "nk": "Novosibirsk menos Krasnodar",
        "kk": "Khabarovsk menos Krasnodar",
    },
}

# Flat-plane layout (km)
A, B, C = np.array([-300.0, 0.0]), np.array([300.0, 0.0]), np.array([0.0, 450.0])
RECEIVER = np.array([180.0, 260.0])
X, Y = np.meshgrid(np.linspace(-800, 800, 801), np.linspace(-500, 800, 651))


def distance(point):
    return np.hypot(X - point[0], Y - point[1])


def receiver_distance(point):
    return float(np.hypot(*(RECEIVER - point)))


def plane(ax):
    ax.set_aspect("equal")
    ax.set_xlim(-800, 800)
    ax.set_ylim(-500, 800)
    ax.set_xlabel("km")
    ax.set_ylabel("km")


def transmitter(ax, point, name):
    ax.plot(*point, "^", color=NAVY, markersize=11, zorder=5)
    ax.text(point[0] + 25, point[1] + 25, name, fontsize=13, color=NAVY, weight="bold")


def mark_receiver(ax, text):
    ax.plot(*RECEIVER, "o", color=RED, markersize=9, zorder=6)
    ax.text(RECEIVER[0] + 25, RECEIVER[1] - 50, text["receiver"], color=RED, fontsize=11)


def difference(lang):
    text = TEXT[lang]
    fig, ax = plt.subplots(figsize=(9, 7.5))
    plane(ax)
    levels = np.arange(100, 1200, 100)
    ax.contour(X, Y, distance(A), levels=levels, colors="0.85", linewidths=0.7)
    ax.contour(X, Y, distance(B), levels=levels, colors="0.85", linewidths=0.7)
    d = receiver_distance(A) - receiver_distance(B)
    ax.contour(X, Y, distance(A) - distance(B), levels=[d], colors=RED, linewidths=2.2)
    for point in (A, B):
        ax.plot(*zip(point, RECEIVER, strict=False), color=NAVY, linewidth=1, linestyle="--")
    transmitter(ax, A, "A")
    transmitter(ax, B, "B")
    mark_receiver(ax, text)
    ax.plot([], [], color="0.75", label=text["circles"])
    ax.plot([], [], color=RED, linewidth=2.2, label=text["line"].format(d=d))
    ax.legend(loc="lower center", fontsize=10)
    ax.set_title(text["difference_title"])
    save(fig, "hyperbolic_difference", lang, folder="alpha")


def fix(lang):
    text = TEXT[lang]
    fig, ax = plt.subplots(figsize=(9, 7.5))
    plane(ax)
    steps = np.arange(-1000, 1001, 100)
    ab, ac = distance(A) - distance(B), distance(A) - distance(C)
    ax.contour(X, Y, ab, levels=steps, colors="0.75", linewidths=0.7, linestyles="solid")
    ax.contour(X, Y, ac, levels=steps, colors=NAVY, linewidths=0.6, linestyles="--", alpha=0.5)
    ax.contour(
        X, Y, ab, levels=[receiver_distance(A) - receiver_distance(B)], colors=RED, linewidths=2.2
    )
    ax.contour(
        X,
        Y,
        ac,
        levels=[receiver_distance(A) - receiver_distance(C)],
        colors=NAVY,
        linewidths=2.2,
        linestyles="--",
    )
    for point, name in ((A, "A"), (B, "B"), (C, "C")):
        transmitter(ax, point, name)
    mark_receiver(ax, text)
    ax.plot([], [], color=RED, linewidth=2.2, label=text["ab"])
    ax.plot([], [], color=NAVY, linewidth=2.2, linestyle="--", label=text["ac"])
    ax.legend(loc="lower center", fontsize=10)
    ax.set_title(text["fix_title"], fontsize=11)
    save(fig, "hyperbolic_fix", lang, folder="alpha")


def lanes(lang):
    text = TEXT[lang]
    wavelength = 120.0  # km, a made-up wavelength so that the lanes are visible
    fig, ax = plt.subplots(figsize=(9, 7.5))
    plane(ax)
    ab = distance(A) - distance(B)
    d = receiver_distance(A) - receiver_distance(B)
    first = d - wavelength * np.floor((d + 600) / wavelength)
    lines = np.arange(first, 600, wavelength)
    ax.contour(X, Y, ab, levels=lines, colors="0.55", linewidths=0.9, linestyles="solid")
    lane = (ab > d - wavelength / 2) & (ab < d + wavelength / 2)
    ax.contourf(X, Y, lane.astype(float), levels=[0.5, 1.5], colors=[RED], alpha=0.15)
    ax.contour(X, Y, ab, levels=[d], colors=RED, linewidths=2.2)
    transmitter(ax, A, "A")
    transmitter(ax, B, "B")
    mark_receiver(ax, text)
    ax.plot([], [], color="0.55", label=text["lane_lines"])
    ax.fill([], [], color=RED, alpha=0.15, label=text["lane_ours"])
    ax.legend(loc="lower center", fontsize=10)
    ax.text(-780, 760, text["lane_note"], fontsize=9.5, va="top")
    ax.set_title(text["lanes_title"])
    save(fig, "hyperbolic_lanes", lang, folder="alpha")


def europe(lang):
    text = TEXT[lang]
    lon, lat = np.meshgrid(np.linspace(-14, 30, 700), np.linspace(34, 64, 500))
    dist = {name: distance_map(ALPHA_STATIONS[name], lat, lon) for name in ALPHA_STATIONS}
    fig = plt.figure(figsize=(9, 8))
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent([-14, 30, 34, 64], ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#d8f5d0")
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), edgecolor="0.5", linewidth=0.5)
    levels = np.arange(-12000, 12000, BEAT_KM)
    ax.contour(
        lon,
        lat,
        dist["Novosibirsk"] - dist["Krasnodar"],
        levels=levels,
        colors=[RED],
        linewidths=1.2,
    )
    ax.contour(
        lon,
        lat,
        dist["Khabarovsk"] - dist["Krasnodar"],
        levels=levels,
        colors=[NAVY],
        linewidths=1.2,
        linestyles="--",
    )
    for name in ("São Cristóvão", "Todmorden", "Slagelse"):
        plat, plon = RECEIVING_SITES[name]
        ax.plot(plon, plat, "o", markerfacecolor="white", markeredgecolor="black", markersize=8)
        ax.text(plon + 0.6, plat + 0.4, name, fontsize=11)
    ax.plot([], [], color=RED, linewidth=1.2, label=text["nk"])
    ax.plot([], [], color=NAVY, linewidth=1.2, linestyle="--", label=text["kk"])
    ax.legend(loc="lower right", fontsize=10)
    ax.gridlines(draw_labels=["left", "bottom"], color="black", linewidth=0.2, linestyle=":")
    ax.set_title(text["europe_title"].format(w=BEAT_KM), fontsize=11)
    save(fig, "alpha_lanes_europe", lang, folder="alpha")


if __name__ == "__main__":
    for language in LANGUAGES:
        difference(language)
        fix(language)
        lanes(language)
        europe(language)
