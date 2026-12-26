"""Maps for the one-loop, four-position observation (Lab 6, section 2).

There is only one loop: it was turned by hand between recordings, in Avelinha, on
25 February 2011. No figure shows two positions as if they were two antennas. The maps are centred
on Avelinha, in a projection where directions from the centre are true, so the figure eight
of the loop can be drawn on top of the transmitters.
"""

import sys

import cartopy.crs as ccrs
import numpy as np
import soundfile as sf
from style import LANGUAGES, NAVY, RED, ROOT, plt, save

sys.path.insert(0, str(ROOT / "labs"))
from utils import (  # noqa: E402
    RECEIVING_SITES,
    TRANSMITTERS,
    calculate_azimuth,
    carrier_power,
    direction_map,
    great_circle_distance,
)

LILAC = "#9b9bbe"
WINE = "#5d0c35"
SITE = RECEIVING_SITES["Avelinha"]
STATIONS = {
    "JXN": 16400,
    "GBZ": 19580,
    "ICV": 20270,
    "FTA": 20900,
    "HWU": 21750,
    "DHO38": 23400,
}
AXES = {"ns": 0, "nesw": 45, "ew": 90, "nwse": 135}
# Order of the recordings, from the times of the original files: 09:56, 09:59, 10:02, 10:05
RECORDED = ("nwse", "ew", "nesw", "ns")
# Label positions, in km from the transmitter, and which end of the text goes there
OFFSETS = {
    "GBZ": (-150, 0, "right"),
    "FTA": (150, 60, "left"),
    "HWU": (150, -110, "left"),
    "ICV": (0, -240, "center"),
}
BOX = {"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 1.5}

TEXT = {
    "en": {
        "map_title": "Avelinha and the six transmitters: great circles and azimuths",
        "receiver": "receiver",
        "transmitter": "transmitter",
        "setup_title": "One loop, turned to a new position for each recording",
        "recording": "Recording {}",
        "north": "N",
        "positions_title": "The same six transmitters, with one loop in four positions",
        "names": {
            "ns": "north–south",
            "nesw": "north-east to south-west",
            "ew": "east–west",
            "nwse": "north-west to south-east",
        },
        "size": "Full circle: signal in this position. Outline: strongest of the four positions.",
        "step1": "Step 1. North–south and east–west:\n37° from the north, but to which side?",
        "step2": "Step 2. The diagonals: north-east to\nsouth-west is stronger, so it is 37°",
    },
    "pt": {
        "map_title": "A Avelinha e os seis emissores: círculos máximos e azimutes",
        "receiver": "recetor",
        "transmitter": "emissor",
        "setup_title": "Um só quadro, rodado para uma nova posição em cada gravação",
        "recording": "Gravação {}",
        "north": "N",
        "positions_title": "Os mesmos seis emissores, com um só quadro em quatro posições",
        "names": {
            "ns": "norte–sul",
            "nesw": "nordeste–sudoeste",
            "ew": "este–oeste",
            "nwse": "noroeste–sudeste",
        },
        "size": "Círculo cheio: sinal nesta posição. Contorno: o mais forte das quatro posições.",
        "step1": "Passo 1. Norte–sul e este–oeste:\n37° a partir do norte, mas para que lado?",
        "step2": "Passo 2. As diagonais: nordeste–sudoeste\né mais forte, por isso são 37°",
    },
}


def xy(azimuth, distance):
    """East and north of the centre, in metres, for a distance in km."""
    a = np.radians(azimuth)
    return 1000 * distance * np.sin(a), 1000 * distance * np.cos(a)


def place(name):
    """Position of a transmitter on the map, in metres from Avelinha."""
    there = TRANSMITTERS[name]
    return xy(calculate_azimuth(SITE, there), great_circle_distance(SITE, there))


def measured_signals():
    """Signal (square root of the power) in each position, 1 for the strongest position."""
    powers = {}
    for axis in AXES:
        path = ROOT / "labs" / "media" / "lab06" / f"loop_{axis}_avelinha_20110225.wav"
        x, fs = sf.read(path)
        powers[axis] = np.array([carrier_power(x, fs, f).mean() for f in STATIONS.values()])
    signals = {axis: np.sqrt(np.maximum(p, 0)) for axis, p in powers.items()}
    best = np.max(list(signals.values()), axis=0)
    return {axis: dict(zip(STATIONS, s / best, strict=True)) for axis, s in signals.items()}


def label(ax, name, text, **style):
    x, y = place(name)
    dx, dy, side = OFFSETS.get(name, (150, 0, "left"))
    ax.text(x + 1000 * dx, y + 1000 * dy, text, ha=side, va="center", zorder=7, bbox=BOX, **style)


def crop(ax, west, east, south, north):
    """Show only part of the map; distances in km from the centre."""
    limits = [1000 * value for value in (west, east, south, north)]
    ax.set_extent(limits, crs=ax.projection)


def loop_axis(ax, azimuth, length, **style):
    """Line through the centre along the axis of the loop."""
    (x, y) = xy(azimuth, length)
    ax.plot([-x, x], [-y, y], **style)


def overview(lang):
    text = TEXT[lang]
    ax = direction_map(SITE, 3300, figsize=(8, 7.5))
    crop(ax, -1500, 2700, -650, 3250)
    for name in STATIONS:
        x, y = place(name)
        ax.plot([0, x], [0, y], color=NAVY, linewidth=1.2)
        ax.plot(x, y, "^", color=RED, markersize=10, zorder=6)
        azimuth = calculate_azimuth(SITE, TRANSMITTERS[name])
        label(ax, name, f"{name}  {azimuth:.0f}°", fontsize=11)
    ax.text(-1.2e5, 0, "Avelinha", fontsize=12, weight="bold", ha="right", va="center", bbox=BOX)
    ax.plot([], [], "o", markerfacecolor="white", markeredgecolor="black", label=text["receiver"])
    ax.plot([], [], "^", color=RED, label=text["transmitter"])
    ax.legend(loc="upper left", fontsize=10)
    ax.set_title(text["map_title"], fontsize=11)
    save(ax.figure, "rdf_four_map", lang, folder="rdf")


def positions(lang, signals):
    text = TEXT[lang]
    projection = ccrs.AzimuthalEquidistant(SITE[1], SITE[0])
    fig, axes = plt.subplots(2, 2, figsize=(12, 13), subplot_kw={"projection": projection})
    turn = np.arange(361)
    for ax, (axis, azimuth) in zip(axes.flat, AXES.items(), strict=True):
        direction_map(SITE, 3300, ax=ax)
        crop(ax, -2150, 2300, -1500, 3250)
        lobe = 2100 * np.abs(np.cos(np.radians(turn - azimuth)))
        ax.fill(*xy(turn, lobe), facecolor=LILAC, alpha=0.45, edgecolor=NAVY, zorder=2)
        loop_axis(ax, azimuth, 330, color=NAVY, linewidth=6, solid_capstyle="round", zorder=4)
        for name in STATIONS:
            x, y = place(name)
            ax.plot(x, y, "o", markersize=17, markerfacecolor="none", color=WINE, zorder=5)
            ax.plot(x, y, "o", markersize=17 * signals[axis][name], color=WINE, zorder=6)
            label(ax, name, f"{name} {100 * signals[axis][name]:.0f} %", fontsize=10)
        ax.set_title(text["names"][axis], fontsize=13, color=NAVY, weight="bold")
    fig.suptitle(text["positions_title"], fontsize=15, y=0.93)
    fig.text(0.5, 0.075, text["size"], ha="center", fontsize=11)
    fig.subplots_adjust(wspace=0.04, hspace=0.08)
    save(fig, "rdf_four_positions", lang, folder="rdf")


def setup(lang):
    """The same loop, on its mast, in the position of each recording."""
    text = TEXT[lang]
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.2), subplot_kw={"projection": "3d"})
    turn = np.radians(np.arange(361))
    for number, (ax, axis) in enumerate(zip(axes, RECORDED, strict=True), 1):
        a = np.radians(AXES[axis])
        ax.plot(1.25 * np.cos(turn), 1.25 * np.sin(turn), 0, color=LILAC, linewidth=1)
        ax.plot([0, 0], [-1.25, 1.25], [0, 0], color=LILAC, linewidth=1)
        ax.text(0, 1.55, 0, text["north"], ha="center", va="center", fontsize=12)
        ax.plot([0, 0], [0, 0], [0, 0.6], color="black", linewidth=3)
        side = np.array([-0.75, 0.75, 0.75, -0.75, -0.75])
        height = np.array([0.6, 0.6, 2.1, 2.1, 0.6])
        ax.plot(side * np.sin(a), side * np.cos(a), height, color=NAVY, linewidth=4)
        ax.plot(side[:2] * np.sin(a), side[:2] * np.cos(a), [0, 0], color=WINE, linewidth=4)
        ax.set(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1), zlim=(0, 2.1))
        ax.set_box_aspect((1, 1, 0.95), zoom=1.08)
        ax.view_init(elev=32, azim=-72)
        ax.set_axis_off()
        ax.set_title(f"{text['recording'].format(number)}\n{text['names'][axis]}", fontsize=12)
    fig.suptitle(text["setup_title"], fontsize=14)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.8, wspace=0)
    save(fig, "rdf_four_setup", lang, folder="rdf")


def loop_icon(ax, text, axis, signal):
    """The loop seen from above in one position, its figure eight and the signal received."""
    turn = np.arange(361)
    lobe = np.abs(np.cos(np.radians(turn - AXES[axis])))
    ax.fill(*xy(turn, lobe / 1000), facecolor=LILAC, alpha=0.45, edgecolor=NAVY)
    loop_axis(ax, AXES[axis], 0.00045, color=NAVY, linewidth=5, solid_capstyle="round")
    ax.set(xlim=(-1.05, 1.05), ylim=(-1.05, 1.05), aspect="equal")
    ax.set_axis_off()
    ax.set_title(f"{text['names'][axis]}\n{100 * signal:.0f} %", fontsize=11, color=NAVY)


def steps(lang, signals):
    text = TEXT[lang]
    projection = ccrs.AzimuthalEquidistant(SITE[1], SITE[0])
    fig = plt.figure(figsize=(13, 9.4))
    grid = fig.add_gridspec(2, 4, height_ratios=(1, 3), wspace=0.08, hspace=0.05)
    name = "DHO38"
    angle = np.degrees(np.arctan2(signals["ew"][name], signals["ns"][name]))
    for column, axis in enumerate(("ns", "ew", "nesw", "nwse")):
        loop_icon(fig.add_subplot(grid[0, column]), text, axis, signals[axis][name])
    for half, title in enumerate((text["step1"], text["step2"])):
        ax = fig.add_subplot(grid[1, 2 * half : 2 * half + 2], projection=projection)
        direction_map(SITE, 2500, ax=ax)
        crop(ax, -1500, 1900, -1100, 2050)
        ax.plot(*place(name), "^", color=RED, markersize=11, zorder=6)
        label(ax, name, name, fontsize=12)
        other = LILAC if half else WINE
        loop_axis(ax, angle, 2300, color=WINE, linewidth=2.5)
        loop_axis(ax, 180 - angle, 2300, color=other, linewidth=2.5, linestyle="--")
        style = {"fontsize": 14, "ha": "center", "va": "center", "bbox": BOX}
        ax.text(*xy(angle, 900), f"{angle:.0f}°", color=WINE, **style)
        ax.text(*xy(-angle, 1200), f"{180 - angle:.0f}°", color=other, **style)
        # The step title goes above the two loop positions it uses
        fig.text(0.32 + 0.39 * half, 0.94, title, fontsize=13, ha="center", weight="bold")
    save(fig, "rdf_four_steps", lang, folder="rdf")


if __name__ == "__main__":
    received = measured_signals()
    for language in LANGUAGES:
        setup(language)
        overview(language)
        positions(language, received)
        steps(language, received)
