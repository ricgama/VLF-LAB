"""Illustrations of how VLF travels and of the direction of a transmitter (Lab 2).

`waveguide` is a diagram: the wave between the ground and the ionosphere, by day and by
night. `azimuth` is a map centred on Viseu, where every straight line from the centre is a
great circle, so distance and azimuth can be read directly.
"""

import sys

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import numpy as np
from matplotlib.patches import Arc
from style import LANGUAGES, NAVY, RED, ROOT, plt, save

sys.path.insert(0, str(ROOT / "labs"))
from utils import (  # noqa: E402
    RECEIVING_SITES,
    TRANSMITTERS,
    calculate_azimuth,
    great_circle_distance,
)

LILAC = "#9b9bbe"
LIGHT = "#f0f0f1"
LAND = "#d8f5d0"
DAY, NIGHT = 70, 85  # km, lower edge of the ionosphere: https://doi.org/10.1029/2024JA033610
HOPS = 3

TEXT = {
    "en": {
        "waveguide_title": "VLF waves are guided between the ground and the ionosphere",
        "day": "Day: the lower edge of the ionosphere is at about 70 km",
        "night": "Night: the lower edge rises to about 85 km",
        "ionosphere": "ionosphere",
        "ground": "ground or sea",
        "transmitter": "transmitter",
        "receiver": "receiver",
        "height": "height (km)",
        "distance": "distance along the ground: thousands of km (not to scale)",
        "azimuth_title": "Seen from Viseu: DHO38 is {distance:.0f} km away, at azimuth {angle:.0f}°",
        "north": "north (0°)",
        "ring": "{km} km",
    },
    "pt": {
        "waveguide_title": "As ondas VLF são guiadas entre o solo e a ionosfera",
        "day": "Dia: o limite inferior da ionosfera está a cerca de 70 km",
        "night": "Noite: o limite inferior sobe para cerca de 85 km",
        "ionosphere": "ionosfera",
        "ground": "solo ou mar",
        "transmitter": "emissor",
        "receiver": "recetor",
        "height": "altura (km)",
        "distance": "distância ao longo do solo: milhares de km (sem escala)",
        "azimuth_title": "Visto de Viseu: o DHO38 está a {distance:.0f} km, no azimute {angle:.0f}°",
        "north": "norte (0°)",
        "ring": "{km} km",
    },
}


def waveguide(lang):
    text = TEXT[lang]
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.5), sharex=True, layout="constrained")
    for ax, title, height in ((axes[0], text["day"], DAY), (axes[1], text["night"], NIGHT)):
        ax.axhspan(height, 115, color=LILAC)
        ax.axhspan(-14, 0, color=LIGHT)
        ax.axhline(0, color="black", linewidth=1.5)
        ax.axhline(height, color=NAVY, linewidth=1.5, linestyle="--")
        # the wave goes up and down between the two surfaces
        x = np.linspace(0, 10, 2 * HOPS + 1)
        ax.plot(x, [0, height] * HOPS + [0], color=NAVY, linewidth=2)
        for start, end, up in zip(x[:-1], x[1:], [True, False] * HOPS, strict=True):
            y = (0.45 * height, 0.55 * height) if up else (0.55 * height, 0.45 * height)
            ax.annotate(
                "",
                xy=(start + 0.55 * (end - start), y[1]),
                xytext=(start + 0.45 * (end - start), y[0]),
                arrowprops={"arrowstyle": "-|>", "color": NAVY, "mutation_scale": 22},
            )
        ax.plot(0, 0, marker="^", color=RED, markersize=17, zorder=3)
        ax.plot(10, 0, "o", markersize=11, zorder=3, mfc="white", mec="black", mew=1.5)
        ax.text(0.25, 5, text["transmitter"], color=RED, fontsize=12, ha="left")
        ax.text(9.85, -7, text["receiver"], fontsize=12, ha="right", va="center")
        ax.text(5, 0.5 * (height + 115), text["ionosphere"], fontsize=14, ha="center", va="center")
        ax.text(5, -7, text["ground"], fontsize=11, ha="center", va="center")
        ax.set_title(title, loc="left", fontsize=13)
        ax.set_ylabel(text["height"], fontsize=12)
        ax.set_yticks([0, height])
        ax.set_xticks([])
        ax.set_xlim(-0.5, 10.7)
        ax.set_ylim(-14, 115)
    axes[1].set_xlabel(text["distance"], fontsize=12)
    fig.suptitle(text["waveguide_title"], fontsize=15)
    save(fig, "vlf_waveguide", lang, folder="vlf")


def azimuth(lang):
    text = TEXT[lang]
    viseu, station = RECEIVING_SITES["Viseu"], TRANSMITTERS["DHO38"]
    distance = great_circle_distance(viseu, station)
    angle = calculate_azimuth(viseu, station)
    # in this projection the plane distance and direction from the centre are the real ones
    projection = ccrs.AzimuthalEquidistant(viseu[1], viseu[0])
    fig = plt.figure(figsize=(9, 9))
    ax = fig.add_subplot(1, 1, 1, projection=projection)
    size = 2.3e6
    ax.set_extent([-size, size, -0.6 * size, 1.4 * size], crs=projection)
    ax.add_feature(cfeature.LAND, facecolor=LAND)
    ax.add_feature(cfeature.OCEAN, facecolor="white")
    ax.coastlines(linewidth=0.6, color="0.4")
    turn = np.linspace(0, 2 * np.pi, 300)
    for km in (1000, 2000, 3000):
        r = km * 1000
        ax.plot(r * np.sin(turn), r * np.cos(turn), color=LILAC, linewidth=1, linestyle="--")
        if km < 3000:
            place = np.radians(-60)
            ax.text(
                r * np.sin(place),
                r * np.cos(place),
                text["ring"].format(km=km),
                ha="center",
                va="center",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
            )
    ax.annotate(
        "",
        xy=(0, 1.15 * size),
        xytext=(0, 0),
        arrowprops={"arrowstyle": "-|>", "color": "black", "lw": 1.5, "mutation_scale": 20},
    )
    ax.text(0.06e6, 1.1 * size, text["north"], fontsize=12, ha="left")
    a = np.radians(angle)
    end = distance * 1000 * np.array([np.sin(a), np.cos(a)])
    ax.plot([0, end[0]], [0, end[1]], color=RED, linewidth=2)
    ax.plot(*end, marker="^", color=RED, markersize=13)
    ax.text(end[0] + 0.08e6, end[1], "DHO38", fontsize=13, va="center")
    ax.plot(0, 0, "o", mfc="white", mec="black", mew=1.5, markersize=11, zorder=5)
    ax.text(-0.08e6, -0.15e6, "Viseu", fontsize=13, ha="right")
    arc = 1.3e6
    ax.add_patch(Arc((0, 0), arc, arc, theta1=90 - angle, theta2=90, color=NAVY, lw=2.5))
    middle = a / 2
    ax.text(
        0.8e6 * np.sin(middle),
        0.8e6 * np.cos(middle),
        f"{angle:.0f}°",
        fontsize=15,
        color=NAVY,
        ha="center",
        va="center",
    )
    ax.set_title(text["azimuth_title"].format(distance=distance, angle=angle), fontsize=14)
    save(fig, "vlf_azimuth", lang, folder="vlf")


if __name__ == "__main__":
    for language in LANGUAGES:
        waveguide(language)
        azimuth(language)
