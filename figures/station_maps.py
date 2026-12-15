"""Location maps for receivers and transmitters that appear for the first time in a lab.

Every new station comes with a map (AGENTS.md). Coordinates come from `labs/utils.py`,
where each one names its source. Great-circle paths join each receiver to the
transmitters it hears in the recording.
"""

import sys

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from pyproj import Geod
from style import LANGUAGES, NAVY, RED, ROOT, plt, save

sys.path.insert(0, str(ROOT / "labs"))
from utils import (  # noqa: E402
    ALPHA_STATIONS,
    LORAN_CHAINS,
    LORAN_STATIONS,
    RECEIVING_SITES,
    TRANSMITTERS,
)

LAND = "#d8f5d0"
GEOD = Geod(ellps="WGS84")

TEXT = {
    "en": {
        "receiver": "receiver",
        "transmitter": "transmitter",
        "leap_title": "Slagelse (Denmark), where Poul-Henning Kamp recorded the leap seconds",
        "alpha_title": "Three receivers; each line joins one to an Alpha station heard in its recording",
        "loran_title": "Two Loran-C chains (LF, closed in 2015) and the receiver in Slagelse",
        "chain": "chain {gri}: master to secondaries",
    },
    "pt": {
        "receiver": "recetor",
        "transmitter": "emissor",
        "leap_title": "Slagelse (Dinamarca), onde Poul-Henning Kamp gravou os segundos intercalares",
        "alpha_title": "Três recetores; cada linha liga um a uma estação Alpha ouvida na sua gravação",
        "loran_title": "Duas cadeias Loran-C (LF, desligadas em 2015) e o recetor em Slagelse",
        "chain": "cadeia {gri}: da mestra às secundárias",
    },
}


def path(ax, start, end, color):
    """Great circle from start to end, both (latitude, longitude)."""
    points = GEOD.npts(start[1], start[0], end[1], end[0], 100)
    lons, lats = zip((start[1], start[0]), *points, (end[1], end[0]), strict=True)
    ax.plot(lons, lats, color=color, linewidth=1.2, transform=ccrs.Geodetic())


def mark(ax, place, name, receiver, offset=(0.6, 0.4)):
    style = (
        {"marker": "o", "markerfacecolor": "white", "markeredgecolor": "black"}
        if receiver
        else {"marker": "^", "color": RED}
    )
    ax.plot(place[1], place[0], markersize=9, transform=ccrs.PlateCarree(), **style)
    ax.text(
        place[1] + offset[0],
        place[0] + offset[1],
        name,
        fontsize=11,
        transform=ccrs.PlateCarree(),
    )


def base(extent, size):
    fig = plt.figure(figsize=size)
    ax = plt.axes(projection=ccrs.PlateCarree())
    ax.set_extent(extent, ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor=LAND)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), edgecolor="0.5", linewidth=0.5)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), edgecolor="0.6", linewidth=0.4)
    ax.gridlines(draw_labels=["left", "bottom"], color="black", linewidth=0.2, linestyle=":")
    return fig, ax


def legend(ax, text, loc="lower left"):
    ax.plot([], [], "o", markerfacecolor="white", markeredgecolor="black", label=text["receiver"])
    ax.plot([], [], "^", color=RED, label=text["transmitter"])
    ax.legend(loc=loc, fontsize=10)


def leap_seconds(lang):
    """Lab 4, section 7: the Slagelse receiver and DCF77, MSF and HBG."""
    text = TEXT[lang]
    fig, ax = base([-8, 20, 43, 60], (8, 7))
    site = RECEIVING_SITES["Slagelse"]
    for name in ("DCF77", "MSF", "HBG"):
        path(ax, site, TRANSMITTERS[name], NAVY)
        mark(ax, TRANSMITTERS[name], name, receiver=False)
    mark(ax, site, "Slagelse", receiver=True)
    legend(ax, text)
    ax.set_title(text["leap_title"], fontsize=11)
    save(fig, "leap_second_map", lang, folder="time-signals")


def alpha_receivers(lang):
    """Lab 5, Exercise 6: São Cristóvão, Todmorden and Slagelse, and the Alpha stations.

    Paths join each receiver to the stations heard in its recording; Khabarovsk, heard in
    none, is used for the lines of Exercise 7.
    """
    text = TEXT[lang]
    fig, ax = base([-15, 145, 30, 72], (13, 5.5))
    heard = {
        "São Cristóvão": ("Novosibirsk", "Krasnodar"),
        "Todmorden": ("Novosibirsk", "Krasnodar"),
        "Slagelse": ("Krasnodar",),
    }
    for receiver, stations in heard.items():
        for name in stations:
            path(ax, RECEIVING_SITES[receiver], ALPHA_STATIONS[name], NAVY)
    for name in ("Novosibirsk", "Krasnodar", "Khabarovsk"):
        mark(ax, ALPHA_STATIONS[name], name, receiver=False, offset=(1.2, -2.5))
    for receiver, offset in zip(heard, ((1.2, -2.5), (-15, 1.0), (1.2, 1.0)), strict=True):
        mark(ax, RECEIVING_SITES[receiver], receiver, receiver=True, offset=offset)
    legend(ax, text)
    ax.set_title(text["alpha_title"], fontsize=11)
    save(fig, "alpha_receivers_map", lang, folder="alpha")


def loran(lang):
    """Lab 5, section 5: the Lessay (6731) and Sylt (7499) chains, and Slagelse."""
    text = TEXT[lang]
    fig, ax = base([-12, 22, 40, 64], (8, 8))
    for (gri, chain), color, style in zip(
        LORAN_CHAINS.items(), (RED, NAVY), ("-", "--"), strict=True
    ):
        master = LORAN_STATIONS[next(iter(chain))]
        for name in list(chain)[1:]:
            end = LORAN_STATIONS[name]
            points = GEOD.npts(master[1], master[0], end[1], end[0], 50)
            lons, lats = zip((master[1], master[0]), *points, (end[1], end[0]), strict=True)
            ax.plot(lons, lats, color=color, linestyle=style, transform=ccrs.Geodetic())
        ax.plot([], [], color=color, linestyle=style, label=text["chain"].format(gri=gri))
    offsets = {"Sylt": (-3.2, 0.6), "Anthorn": (-4.6, 0.5), "Værlandet": (0.6, 0.4)}
    for name, place in LORAN_STATIONS.items():
        mark(ax, place, name, receiver=False, offset=offsets.get(name, (0.6, 0.4)))
    mark(ax, RECEIVING_SITES["Slagelse"], "Slagelse", receiver=True)
    legend(ax, text, loc="lower right")
    ax.set_title(text["loran_title"], fontsize=11)
    save(fig, "loran_map", lang, folder="loran")


if __name__ == "__main__":
    for language in LANGUAGES:
        leap_seconds(language)
        alpha_receivers(language)
        loran(language)
