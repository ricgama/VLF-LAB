"""Map of the receiving site and the two time-signal transmitters.

Coastlines come from Natural Earth; cartopy downloads them the first time.
"""

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from pyproj import Geod
from style import NAVY, OUTPUT, RED, ROOT, plt

SITE = ("Avelinha", 40.883333, -8.112222)
TRANSMITTERS = (("MSF", 54.911195, -3.279302), ("DCF77", 50.015411, 9.008307))


def station_map():
    """Names are the same in every language, so there is a single file."""
    fig = plt.figure(figsize=(8, 8))
    ax = plt.axes(projection=ccrs.Mercator())
    ax.set_extent([-15, 26, 32, 58], ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), edgecolor=NAVY, linewidth=0.6)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), edgecolor=NAVY, linewidth=0.6)
    for _, lat, lon in TRANSMITTERS:
        # Points along the great circle, so that the path is drawn as a smooth curve
        path = Geod(ellps="WGS84").npts(SITE[2], SITE[1], lon, lat, 100)
        lons, lats = zip((SITE[2], SITE[1]), *path, (lon, lat), strict=True)
        ax.plot(lons, lats, color=RED, linewidth=1.8, transform=ccrs.PlateCarree())
    for name, lat, lon in (SITE, *TRANSMITTERS):
        ax.plot(lon, lat, "o", color=RED, transform=ccrs.PlateCarree())
        ax.text(lon + 0.5, lat - 0.8, name, fontsize=13, transform=ccrs.PlateCarree())
    ax.gridlines(draw_labels=["left", "bottom"], color="black", linewidth=0.2, linestyle=":")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "station_map.png"
    fig.savefig(path, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(path.relative_to(ROOT))


if __name__ == "__main__":
    station_map()
