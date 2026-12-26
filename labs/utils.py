"""VLF-LAB utility functions.

This module provides common utility functions for VLF signal analysis,
including signal processing, visualization, and geographic calculations.

Functions:
    - Geographic calculations: distance, azimuth, map plotting
    - Signal processing: spectrogram generation, FFT analysis
    - Visualization: graph setup, custom colormaps

Dependencies:
    - numpy, scipy, matplotlib, cartopy, soundfile, tqdm

Author:
    VLF-LAB Project

License:
    MIT
"""

import math
import warnings
from itertools import pairwise

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, hsv_to_rgb
from matplotlib.gridspec import GridSpec
from matplotlib.transforms import offset_copy
from scipy.signal import butter, sosfiltfilt

# Suppress specific warnings
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")

# ==============================================================================
# PLACES: receiving sites and transmitters, (latitude, longitude) in degrees
# ==============================================================================

#: Where the recordings of the labs were made, and the example town of Lab02.
RECEIVING_SITES = {
    # 2017 recordings (Lab04: msf_20170505, beta_20170828)
    "Avelinha": (40.883333, -8.112222),
    # 2 February 2011 recordings (Lab04: timesignals_20110202, Lab05: alpha_20110202),
    # Miradouro de São Cristóvão, Serra do Montemuro, 1130 m
    "São Cristóvão": (41.051944, -7.928333),
    # example town used in Lab02 and Lab03
    "Viseu": (40.6582338, -7.9123233),
    # Paul Nicholson's receiver, three-channel recording of 20 February 2012 (Lab06)
    "Todmorden": (53.703, -2.072),
    # Poul-Henning Kamp's receiver, leap seconds of 2005 and 2008 (Lab04); his notes give
    # only the town, so this is the town centre
    "Slagelse": (55.4028, 11.3542),
}

#: VLF and LF transmitters used in the labs.
TRANSMITTERS = {
    # Lab02 table (each name links to its source in the notebook)
    "JXN": (66.967, 13.883),
    "GBZ": (54.900, -3.278),
    "ICV": (40.917, 9.733),
    "FTA": (48.550, 2.567),
    "HWU": (46.717, 1.250),
    # 22.1 kHz, Skelton, England; coordinates from Wikipedia, "Skelton Transmitting Station".
    # Lists disagree on the call sign (GQD, GZQ or GVT); we keep the one of the Lab02 table
    "GQD": (54.732, -2.884),
    "DHO38": (53.083, 7.617),
    "NAA": (44.650, -67.283),
    "NML": (46.367, -98.333),
    "TBB": (37.417, 27.317),
    "TFK": (63.850, -22.467),
    "NAU": (18.400, -67.183),
    "NSY": (37.126, 14.436),
    # Lab03
    "SAQ": (57.113, 12.397),
    # Lab04; NPL gives 54°55'N 3°15'W for MSF, the BIPM 50°1'N 9°0'E for DCF77
    "MSF": (54.911195, -3.279302),
    "DCF77": (50.015411, 9.008307),
    # BIPM annual report on time signals (2025): 54°28'N 26°47'E
    "RJH69": (54.463611, 26.778889),
    # Lab04 leap seconds; Prangins, Switzerland, 75 kHz, closed 1 January 2012.
    # Wikipedia, "HBG (time signal)": 46°24'30"N 6°15'10"E
    "HBG": (46.408356, 6.252769),
}

#: Alpha (RSDN-20) transmitters, from Jacobsen (2000), http://www.vlf.it/alphatrond/alpha.htm
ALPHA_STATIONS = {
    "Novosibirsk": (55.756111, 84.447889),
    "Krasnodar": (45.404972, 38.158056),
    "Khabarovsk": (50.073306, 136.606694),
    "Revda": (68.035500, 34.683333),
    "Seyda": (39.471111, 62.718694),
}


def _dms(degrees, minutes, seconds, sign=1):
    return sign * (degrees + minutes / 60 + seconds / 3600)


#: Loran-C stations of two European chains (LF, 100 kHz, all closed on 31 December 2015).
#: European Loran-C Website, pages "GRI 6731" and "GRI 7499", copy of 25 November 2014 in
#: the Internet Archive (http://www.loran-europe.eu/viewpage.php?page_id=10 and 11).
LORAN_STATIONS = {
    "Lessay": (_dms(49, 8, 55.224), _dms(1, 30, 17.029, -1)),
    "Soustons": (_dms(43, 44, 23.099), _dms(1, 22, 49.584, -1)),
    "Anthorn": (_dms(54, 54, 40.350), _dms(3, 17, 14.210, -1)),
    "Sylt": (_dms(54, 48, 29.975), _dms(8, 17, 36.856)),
    "Værlandet": (_dms(61, 17, 49.435), _dms(4, 41, 46.618)),
}

#: Same source: for each GRI (group repetition interval, in units of 10 microseconds), the
#: master and its secondaries with their emission delays in microseconds.
LORAN_CHAINS = {
    6731: {"Lessay": 0, "Soustons": 13000, "Anthorn": 27300, "Sylt": 42100},
    7499: {"Sylt": 0, "Lessay": 14100, "Værlandet": 29500},
}

# ==============================================================================
# GEOGRAPHIC CALCULATIONS
# ==============================================================================


def great_circle_distance(origin, destination, radius=6371.0):
    """Calculate the great-circle distance between two points on Earth.

    Uses the spherical law of cosines formula. Assumes a spherical Earth model.

    Args:
        origin (tuple of (float, float)): (latitude, longitude) of the first point in decimal
            degrees.
        destination (tuple of (float, float)): (latitude, longitude) of the second point in decimal
            degrees.
        radius (float, optional): Earth radius in kilometers. Default is 6371 km (mean radius).

    Returns:
        float: Distance between the two points in kilometers.

    Examples:
        >>> lisbon = (38.7223, -9.1393)
        >>> porto = (41.1579, -8.6291)
        >>> great_circle_distance(lisbon, porto)
        274.30
    """
    lat1, lon1 = origin
    lat2, lon2 = destination

    # Convert to radians
    rlat1 = math.radians(lat1)
    rlon1 = math.radians(lon1)
    rlat2 = math.radians(lat2)
    rlon2 = math.radians(lon2)

    # Spherical law of cosines
    # cos(d/R) = sin(lat1)*sin(lat2) + cos(lat1)*cos(lat2)*cos(lon2-lon1)
    a = math.sin(rlat1) * math.sin(rlat2) + math.cos(rlat1) * math.cos(rlat2) * math.cos(
        rlon2 - rlon1
    )

    # Clamp to [-1, 1] to avoid numerical errors
    a = max(-1.0, min(1.0, a))

    distance = radius * math.acos(a)
    return distance


def calculate_azimuth(origin, destination):
    """Calculate the initial azimuth (bearing) from origin to destination.

    Azimuth is the angle clockwise from true north to the great-circle path
    connecting the two points, measured at the origin point.

    Args:
        origin (tuple of (float, float)): (latitude, longitude) of the starting point in decimal
            degrees.
        destination (tuple of (float, float)): (latitude, longitude) of the target point in decimal
            degrees.

    Returns:
        float: Azimuth in degrees (0-360), where 0° = North, 90° = East, 180° = South, 270° = West.

    Notes:
        Uses the atan2 formula for azimuth calculation on a sphere.
        The result is normalized to [0, 360) degrees.

    Examples:
        >>> lisbon = (38.7223, -9.1393)
        >>> porto = (41.1579, -8.6291)
        >>> calculate_azimuth(lisbon, porto)
        8.96  # Slightly east of north
    """
    lat1, lon1 = origin
    lat2, lon2 = destination

    # Convert to radians
    rlat1 = math.radians(lat1)
    rlon1 = math.radians(lon1)
    rlat2 = math.radians(lat2)
    rlon2 = math.radians(lon2)

    # Calculate differences
    dlon = rlon2 - rlon1

    # Azimuth formula using atan2
    # X = cos(lat1)*sin(lat2) - sin(lat1)*cos(lat2)*cos(dlon)
    # Y = sin(dlon)*cos(lat2)
    X = math.cos(rlat1) * math.sin(rlat2) - math.sin(rlat1) * math.cos(rlat2) * math.cos(dlon)
    Y = math.sin(dlon) * math.cos(rlat2)

    # atan2 returns angle in radians, convert to degrees
    azimuth = math.degrees(math.atan2(Y, X))

    # Normalize to [0, 360)
    azimuth = (azimuth + 360) % 360

    return azimuth


def distance_map(point, lat, lon, radius=6371.0):
    """Great-circle distance from one point to every point of a grid.

    Args:
        point (tuple of (float, float)): (latitude, longitude) in decimal degrees.
        lat (numpy.ndarray): Latitudes of the grid in decimal degrees.
        lon (numpy.ndarray): Longitudes of the grid in decimal degrees, same shape as ``lat``.
        radius (float, optional): Earth radius in kilometers. Default is 6371 km.

    Returns:
        numpy.ndarray: Distances in kilometers, with the shape of ``lat``.
    """
    lat1, lon1 = np.radians(point)
    lat2, lon2 = np.radians(lat), np.radians(lon)
    cos_angle = np.sin(lat1) * np.sin(lat2) + np.cos(lat1) * np.cos(lat2) * np.cos(lon2 - lon1)
    return radius * np.arccos(np.clip(cos_angle, -1.0, 1.0))


def _map_extent(lats, lons, margin=8):
    """Limits (lon, lon, lat, lat) that hold all the points, with a margin in degrees."""
    return [
        max(np.min(lons) - margin, -180),
        min(np.max(lons) + margin, 180),
        max(np.min(lats) - margin, -90),
        min(np.max(lats) + margin, 90),
    ]


def plot_transmitter_map(transmitter_dict, extent=None, figsize=(12, 8), labels_right=()):
    """Plot VLF/LF transmitter locations on a world map.

    Creates a Cartopy map with transmitter positions marked and labeled.

    Args:
        transmitter_dict (dict): Dictionary mapping transmitter names/callsigns to (latitude,
            longitude) tuples.
            Example: {'DHO38': (53.083, 7.617), 'SAQ': (57.113, 12.397)}
        extent (list of [min_lon, max_lon, min_lat, max_lat], optional): Map extent in PlateCarree
            coordinates. Default: an area that holds all the transmitters.
        figsize (tuple, optional): Figure size in inches (width, height). Default is (12, 8).
        labels_right (sequence of str, optional): Transmitters with the label on the right, to
            keep it away from a neighbour.

    Returns:
        matplotlib.figure.Figure: The created figure object.

    Examples:
        >>> transmitters = {'SAQ': (57.113, 12.397), 'DHO38': (53.083, 7.617)}
        >>> fig = plot_transmitter_map(transmitters)
        >>> plt.show()
    """
    lons = [coord[1] for coord in transmitter_dict.values()]
    lats = [coord[0] for coord in transmitter_dict.values()]
    if extent is None:
        extent = _map_extent(lats, lons)

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    ax.set_extent(extent, ccrs.PlateCarree())

    # Plot transmitters
    ax.scatter(lons, lats, c="red", s=50, zorder=5, transform=ccrs.PlateCarree())

    # Add map features
    ax.stock_img()
    ax.add_feature(cfeature.BORDERS, linewidth=0.5)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
    ax.gridlines(draw_labels=True, linewidth=0.5, alpha=0.5)

    # Add labels with offset
    geodetic_transform = ccrs.Geodetic()._as_mpl_transform(ax)

    for name, (lat, lon) in transmitter_dict.items():
        ax.text(
            lon,
            lat,
            name,
            verticalalignment="center",
            horizontalalignment="left" if name in labels_right else "right",
            transform=offset_copy(
                geodetic_transform, units="dots", x=15 if name in labels_right else -15
            ),
            clip_on=True,  # no label for a transmitter outside the map
            bbox={"facecolor": "sandybrown", "alpha": 0.7, "boxstyle": "round", "pad": 0.3},
            fontsize=9,
            zorder=10,
        )

    return fig


def plot_great_circle_path(origin, destination, names=None, extent=None, figsize=(12, 8)):
    """Plot the great-circle path between two points on a map.

    Args:
        origin (tuple of (float, float)): (latitude, longitude) of the starting point.
        destination (tuple of (float, float)): (latitude, longitude) of the ending point.
        names (list of str, optional): Labels for the two points. Default is ['Point 1', 'Point 2'].
        extent (list of [min_lon, max_lon, min_lat, max_lat], optional): Map extent in PlateCarree
            coordinates. Default: an area that holds the whole path.
        figsize (tuple, optional): Figure size in inches (width, height). Default is (12, 8).

    Returns:
        matplotlib.figure.Figure: The created figure object.

    Examples:
        >>> saq = (57.113, 12.397)
        >>> viseu = (40.658, -7.912)
        >>> fig = plot_great_circle_path(saq, viseu, names=['SAQ', 'Viseu'])
        >>> plt.show()
    """
    if names is None:
        names = ["Point 1", "Point 2"]
    lat1, lon1 = origin
    lat2, lon2 = destination

    # Many points along the great circle, so that it is drawn as a smooth curve
    steps = np.linspace(0, great_circle_distance(origin, destination), 200)
    path_lat, path_lon = destination_point(origin, calculate_azimuth(origin, destination), steps)
    if extent is None:
        extent = _map_extent(path_lat, path_lon)

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    ax.set_extent(extent, ccrs.PlateCarree())

    # Add map features
    ax.stock_img()
    ax.add_feature(cfeature.BORDERS, linewidth=0.5)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
    ax.gridlines(draw_labels=True, linewidth=0.5, alpha=0.5)

    # Plot great circle path
    lons = [lon1, lon2]
    lats = [lat1, lat2]
    ax.plot(path_lon, path_lat, c="red", linewidth=2, transform=ccrs.PlateCarree(), zorder=5)
    ax.scatter(lons, lats, c="red", s=50, zorder=5, transform=ccrs.PlateCarree())

    # Add labels with offset
    geodetic_transform = ccrs.Geodetic()._as_mpl_transform(ax)
    text_transform = offset_copy(geodetic_transform, units="dots", x=-25)

    ax.text(
        lon1,
        lat1,
        names[0],
        verticalalignment="center",
        horizontalalignment="right",
        transform=text_transform,
        bbox={"facecolor": "sandybrown", "alpha": 0.7, "boxstyle": "round", "pad": 0.3},
        fontsize=10,
        zorder=10,
    )
    ax.text(
        lon2,
        lat2,
        names[1],
        verticalalignment="center",
        horizontalalignment="right",
        transform=text_transform,
        bbox={"facecolor": "sandybrown", "alpha": 0.7, "boxstyle": "round", "pad": 0.3},
        fontsize=10,
        zorder=10,
    )

    return fig


# ==============================================================================
# VISUALIZATION UTILITIES
# ==============================================================================


def setup_plot(title="", xlabel="", ylabel="", ylim=None, figsize=None):
    """Create a standardized plot with common formatting.

    Args:
        title (str, optional): Plot title. Default is empty string.
        xlabel (str, optional): X-axis label. Default is empty string.
        ylabel (str, optional): Y-axis label. Default is empty string.
        ylim (float, optional): Symmetric y-axis limits [-ylim, ylim]. Default is None (auto).
        figsize (tuple, optional): Figure size in inches (width, height). Default is None
            (matplotlib default).

    Returns:
        matplotlib.axes.Axes: The created axes object for further plotting.

    Examples:
        >>> ax = setup_plot('Signal', 'Time (s)', 'Amplitude', ylim=1.5, figsize=(12, 6))
        >>> ax.plot(time, signal)
    """
    fig = plt.figure()
    if figsize is not None:
        fig.set_size_inches(figsize[0], figsize[1])
    ax = fig.add_subplot(111)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(-ylim, ylim)
    ax.grid(True, alpha=0.3)
    return ax


def alias_frequency(freq, sample_rate):
    """Frequency that a sampled sine wave appears to have.

    A wave of frequency ``freq`` sampled ``sample_rate`` times per second gives the
    same samples as a wave whose frequency is ``freq`` minus the nearest multiple of
    ``sample_rate``. The result is between 0 and half of ``sample_rate``.

    Examples:
        >>> alias_frequency(8, 6)
        2
        >>> alias_frequency(3, 8)
        3
    """
    return abs(freq - sample_rate * round(freq / sample_rate))


SAMPLING_TEXT = {
    "en": {
        "wave": "wave of {f} Hz",
        "samples": "{fs} samples per second",
        "alias": "what the samples show: {a} Hz",
        "time": "time (seconds)",
    },
    "pt": {
        "wave": "onda de {f} Hz",
        "samples": "{fs} amostras por segundo",
        "alias": "o que as amostras mostram: {a} Hz",
        "time": "tempo (segundos)",
    },
}


def plot_sampling(freq=3, sample_rate=8, amplitude=2.0, lang="en"):
    """Draw one second of a sine wave, its samples, and the wave the samples suggest.

    Meant for an ``ipywidgets.interactive`` slider: when ``freq`` goes above half of
    ``sample_rate`` the dashed line no longer follows the original wave (aliasing).

    Args:
        freq (float): Frequency of the wave in hertz.
        sample_rate (int): Samples per second.
        amplitude (float, optional): Amplitude of the wave.
        lang ({"en", "pt"}, optional): Language of the labels.
    """
    text = SAMPLING_TEXT[lang]
    t = np.linspace(0, 1, 2000, endpoint=False)
    ts = np.arange(sample_rate) / sample_rate
    alias = alias_frequency(freq, sample_rate)
    # the samples of freq and of its alias have the same values, up to the sign
    sign = 1 if (freq - sample_rate * round(freq / sample_rate)) >= 0 else -1
    ax = setup_plot(xlabel=text["time"], ylabel="amplitude", figsize=(12, 5))
    ax.plot(t, amplitude * np.sin(2 * np.pi * freq * t), label=text["wave"].format(f=freq))
    ax.plot(
        ts,
        amplitude * np.sin(2 * np.pi * freq * ts),
        "o",
        c="r",
        label=text["samples"].format(fs=sample_rate),
    )
    ax.plot(
        t,
        sign * amplitude * np.sin(2 * np.pi * alias * t),
        "--",
        c="k",
        label=text["alias"].format(a=alias),
    )
    ax.legend(loc="upper right")
    plt.show()


# ==============================================================================
# SIGNALS: waves, waveforms, spectra and spectrograms used in Lab01 to Lab03
# ==============================================================================

PLOT_TEXT = {
    "en": {
        "time": "time (seconds)",
        "amplitude": "amplitude",
        "frequency": "frequency (Hz)",
        "power": "spectral power (dB)",
        "spectrogram": "Spectrogram",
        "signal": "Signal",
        "frequency_khz": "Frequency (kHz)",
        "minutes": "Time (minutes)",
        "level": "Power (dB)",
    },
    "pt": {
        "time": "tempo (segundos)",
        "amplitude": "amplitude",
        "frequency": "frequência (Hz)",
        "power": "potência espetral (dB)",
        "spectrogram": "Espetrograma",
        "signal": "Sinal",
        "frequency_khz": "Frequência (kHz)",
        "minutes": "Tempo (minutos)",
        "level": "Potência (dB)",
    },
}


def sine_wave(freq, duration, sample_rate, amplitude=1.0, phase=0.0):
    """Samples of a sine wave ``amplitude * sin(2 pi freq t + phase)``.

    Args:
        freq (float): Frequency in hertz.
        duration (float): Length in seconds.
        sample_rate (float): Samples per second.
        amplitude (float, optional): Amplitude of the wave.
        phase (float, optional): Phase constant in radians.

    Returns:
        tuple of numpy.ndarray: ``(t, wave)``, sample times in seconds and the wave at those times.

    Examples:
        >>> t, wave = sine_wave(3, 1, 8, amplitude=2)
        >>> len(t)
        8
    """
    t = np.linspace(0, duration, int(duration * sample_rate), endpoint=False)
    return t, amplitude * np.sin(2 * np.pi * freq * t + phase)


def plot_waveform(signal, sample_rate, title="", tmin=None, tmax=None, lang="en", figsize=(12, 6)):
    """Draw a signal against time, optionally only between ``tmin`` and ``tmax`` seconds.

    Args:
        signal (array-like): Samples.
        sample_rate (float): Samples per second.
        title (str, optional): Figure title.
        tmin (float, optional): Start of the time window in seconds. Default: start of the signal.
        tmax (float, optional): End of the time window in seconds. Default: end of the signal.
        lang ({"en", "pt"}, optional): Language of the axis labels.
        figsize (tuple, optional): Figure size in inches.

    Returns:
        matplotlib.axes.Axes: The axes with the plot.
    """
    text = PLOT_TEXT[lang]
    signal = np.asarray(signal)
    t = np.arange(len(signal)) / sample_rate
    i1 = 0 if tmin is None else int(tmin * sample_rate)
    i2 = len(signal) if tmax is None else int(tmax * sample_rate)
    ax = setup_plot(title=title, xlabel=text["time"], ylabel=text["amplitude"], figsize=figsize)
    ax.plot(t[i1:i2], signal[i1:i2])
    plt.axis("tight")
    return ax


def amplitude_spectrum(signal, sample_rate):
    """Frequencies and amplitudes of a signal, from its Fourier transform.

    The magnitude of ``numpy.fft.rfft`` is divided by the number of frequencies,
    ``N // 2 + 1``, as in Lab01 and Lab02.

    Args:
        signal (array-like): Samples.
        sample_rate (float): Samples per second.

    Returns:
        tuple of numpy.ndarray: ``(freqs, amplitudes)``, frequencies from 0 to ``sample_rate / 2``
            and their amplitudes.
    """
    signal = np.asarray(signal)
    amplitudes = np.abs(np.fft.rfft(signal)) / (len(signal) // 2 + 1)
    freqs = sample_rate / 2 * np.linspace(0, 1, len(signal) // 2 + 1)
    return freqs, amplitudes


def plot_spectrum(signal, sample_rate, title="FFT", db=False, lang="en", figsize=(12, 6)):
    """Draw the amplitude spectrum of a signal, in linear scale or in decibels.

    Args:
        signal (array-like): Samples.
        sample_rate (float): Samples per second.
        title (str, optional): Figure title.
        db (bool, optional): If True, draw ``20 log10(amplitude)``; a tiny constant avoids
            ``log10(0)``.
        lang ({"en", "pt"}, optional): Language of the axis labels.
        figsize (tuple, optional): Figure size in inches.

    Returns:
        tuple of numpy.ndarray: ``(freqs, amplitudes)``, the plotted values (in dB if ``db`` is
            True).
    """
    text = PLOT_TEXT[lang]
    freqs, amplitudes = amplitude_spectrum(signal, sample_rate)
    if db:
        amplitudes = 20 * np.log10(amplitudes + 1e-12)
    ylabel = text["power"] if db else text["amplitude"]
    ax = setup_plot(title=title, xlabel=text["frequency"], ylabel=ylabel, figsize=figsize)
    ax.plot(freqs, amplitudes)
    plt.axis("tight")
    return freqs, amplitudes


def plot_specgram(
    signal, sample_rate, nfft=256, noverlap=None, title=None, lang="en", figsize=(12, 6), **kwargs
):
    """Draw a spectrogram with ``matplotlib.pyplot.specgram`` in linear scale.

    Args:
        signal (array-like): Samples.
        sample_rate (float): Samples per second.
        nfft (int, optional): Samples per window.
        noverlap (int, optional): Samples shared by consecutive windows. Default: matplotlib's
            (``nfft // 2``).
        title (str, optional): Figure title. Default: "Spectrogram" in the chosen language.
        lang ({"en", "pt"}, optional): Language of the labels.
        figsize (tuple, optional): Figure size in inches.
        **kwargs: Passed to ``plt.specgram`` (for example ``scale="dB"`` or ``mode="magnitude"``).

    Returns:
        tuple: ``(spec, freqs, times, image)``, as returned by ``plt.specgram``.
    """
    text = PLOT_TEXT[lang]
    setup_plot(
        title=text["spectrogram"] if title is None else title,
        xlabel=text["time"],
        ylabel=text["frequency"],
        figsize=figsize,
    )
    options = {"Fs": sample_rate, "NFFT": nfft, "scale": "linear"}
    if noverlap is not None:
        options["noverlap"] = noverlap
    options.update(kwargs)
    return plt.specgram(signal, **options)


def plot_signal_and_spectrogram(
    signal, sample_rate, spec, freqs, times, lang="en", freq_step=10, time_step=10
):
    """Draw a signal (top) and its spectrogram as an image (bottom), on the same time axis.

    Args:
        signal (array-like): Samples.
        sample_rate (float): Samples per second.
        spec (numpy.ndarray): Spectrogram values (frequency x time), from ``plot_specgram``.
        freqs (numpy.ndarray): Frequencies of ``spec``, from ``plot_specgram``.
        times (numpy.ndarray): Times of ``spec``, from ``plot_specgram``.
        lang ({"en", "pt"}, optional): Language of the labels.
        freq_step (int, optional): Put a tick on every ``freq_step``-th frequency.
        time_step (int, optional): Put a tick on every ``time_step``-th time.
    """
    text = PLOT_TEXT[lang]
    fig = plt.figure(figsize=(12, 8))
    ax1 = fig.add_subplot(211)
    ax1.set_title(text["signal"])
    ax1.set_ylabel(text["amplitude"])
    ax1.plot(np.arange(len(signal)) / sample_rate, signal)
    ax1.autoscale(enable=True, axis="both", tight=True)
    ax2 = fig.add_subplot(212)
    ax2.imshow(
        spec,
        aspect="auto",
        origin="lower",
        extent=[times.min(), times.max(), freqs.min(), freqs.max()],
    )
    ax2.set_yticks(freqs[::freq_step])
    ax2.set_xticks(times[::time_step])
    ax2.set_title(text["spectrogram"])
    ax2.set_ylabel(text["frequency"])
    ax2.set_xlabel(text["time"])
    ax2.autoscale(enable=True, axis="both", tight=True)
    plt.show()


def plot_spectrum_and_waterfall(spec_db, freqs, times, lang="en", freq_step=50, time_step=100):
    """Draw the mean spectrum (top) and a waterfall, time going up (bottom).

    Args:
        spec_db (numpy.ndarray): Spectrogram in decibels (frequency x time).
        freqs (numpy.ndarray): Frequencies of ``spec_db``.
        times (numpy.ndarray): Times of ``spec_db``.
        lang ({"en", "pt"}, optional): Language of the labels.
        freq_step (int, optional): Put a tick on every ``freq_step``-th frequency.
        time_step (int, optional): Put a tick on every ``time_step``-th time.
    """
    text = PLOT_TEXT[lang]
    fig = plt.figure(figsize=(12, 8))
    ax1 = fig.add_subplot(211)
    ax1.set_ylabel(text["power"])
    ax1.plot(freqs, spec_db.mean(axis=1))
    ax1.autoscale(enable=True, axis="both", tight=True)
    ax2 = fig.add_subplot(212)
    ax2.imshow(
        spec_db.T,
        aspect="auto",
        origin="lower",
        extent=[freqs.min(), freqs.max(), times.min(), times.max()],
    )
    ax2.set_yticks(times[::time_step])
    ax2.set_xticks(freqs[::freq_step])
    ax2.set_title(text["spectrogram"])
    ax2.set_ylabel(text["time"])
    ax2.set_xlabel(text["frequency"])
    ax2.autoscale(enable=True, axis="both", tight=True)
    plt.show()


def colormap_vlf_standard():
    """Create the standard VLF-LAB colormap for spectrograms.

    A custom colormap optimized for VLF spectrogram visualization,
    transitioning from white through blue to red.

    Returns:
        matplotlib.colors.LinearSegmentedColormap: The custom colormap object.

    Examples:
        >>> cmap = colormap_vlf_standard()
        >>> plt.imshow(data, cmap=cmap)
    """
    cdict = {
        "red": (
            (0.0, 1.0, 1.0),
            (0.5, 1.0, 1.0),
            (0.6, 0.95, 0.95),
            (0.75, 0.098, 0.098),
            (1.0, 0.6, 0.0),
        ),
        "green": (
            (0.0, 1.0, 1.0),
            (0.5, 1.0, 1.0),
            (0.6, 0.95, 0.95),
            (0.75, 0.098, 0.098),
            (1.0, 0.0, 0.0),
        ),
        "blue": (
            (0.0, 1.0, 1.0),
            (0.5, 1.0, 1.0),
            (0.6, 0.95, 0.95),
            (0.75, 0.439, 0.439),
            (1.0, 0.0, 1.0),
        ),
    }
    return LinearSegmentedColormap("vlf_standard", cdict, 256)


def colormap_vlf_high_res():
    """Create the high-resolution VLF-LAB colormap for detailed spectrograms.

    Similar to the standard colormap but with sharper transitions
    for high-resolution waterfall displays.

    Returns:
        matplotlib.colors.LinearSegmentedColormap: The custom colormap object.
    """
    cdict = {
        "red": (
            (0.0, 1.0, 1.0),
            (0.75, 1.0, 1.0),
            (0.8, 0.95, 0.95),
            (0.9, 0.098, 0.098),
            (1.0, 0.6, 0.0),
        ),
        "green": (
            (0.0, 1.0, 1.0),
            (0.75, 1.0, 1.0),
            (0.8, 0.95, 0.95),
            (0.9, 0.098, 0.098),
            (1.0, 0.0, 0.0),
        ),
        "blue": (
            (0.0, 1.0, 1.0),
            (0.75, 1.0, 1.0),
            (0.8, 0.95, 0.95),
            (0.9, 0.439, 0.439),
            (1.0, 0.0, 1.0),
        ),
    }
    return LinearSegmentedColormap("vlf_high_res", cdict, 256)


# ==============================================================================
# SIGNAL PROCESSING
# ==============================================================================


def compute_spectrogram(
    data, sample_rate, nfft=16384, overlap=0.5, fmin=12000, fmax=30000, window="hamming"
):
    """Compute spectrogram of a signal using overlapped FFT segments.

    This is a low-level function that computes the spectrogram matrix
    without plotting. Use `plot_spectrogram()` for visualization.

    Args:
        data (numpy.ndarray): 1D array containing the time-domain signal samples.
        sample_rate (float): Sampling rate in Hz.
        nfft (int, optional): Number of FFT points (window size). Default is 16384.
        overlap (float, optional): Overlap fraction between consecutive windows (0 to 1). Default is
            0.5.
        fmin (float, optional): Minimum frequency to include in output (Hz). Default is 12000.
        fmax (float, optional): Maximum frequency to include in output (Hz). Default is 30000.
        window (str or array, optional): Window function. Default is 'hamming'.

    Returns:
        tuple: (frequencies, times, spectrogram) where:
            - frequencies: 1D array of frequency bin centers (kHz)
            - times: 1D array of times (minutes), from the end of the signal to the start
            - spectrogram: 2D array of shape (n_freq, n_time) in dB

    Notes:
        The spectrogram is returned in dB scale (20*log10 of magnitude).
    """
    Fs = float(sample_rate)
    nperseg = nfft
    noverlap = int(overlap * nfft)

    # Create window
    if window == "hamming":
        win = np.hamming(nperseg)
    elif window == "hann":
        win = np.hanning(nperseg)
    elif window == "blackman":
        win = np.blackman(nperseg)
    else:
        win = window  # Assume user provided array

    # Normalize window
    win = win / np.sqrt(np.sum(win**2))

    # Frequency bins
    freqs = Fs / 2 * np.linspace(0, 1, nperseg // 2 + 1)

    # Number of blocks
    step = nperseg - noverlap
    nblocks = int((len(data) - noverlap) / step)

    # Allocate spectrogram array
    spec = np.zeros((nblocks, nperseg // 2 + 1))

    # Compute FFT for each block
    for i in range(nblocks):
        start = i * step
        end = start + nperseg
        segment = data[start:end] * win
        fft_vals = np.fft.rfft(segment)
        magnitude = np.abs(fft_vals)
        spec[i, :] = 20 * np.log10(magnitude + 1e-12)

    # Time axis in minutes
    total_duration_min = len(data) / (Fs * 60)
    times = total_duration_min * np.linspace(0, 1, nblocks)
    times = times[::-1]  # Reverse so time increases downward

    # Filter frequency range
    freq_mask = (freqs >= fmin) & (freqs <= fmax)
    freqs = freqs[freq_mask] / 1000.0  # Convert to kHz
    spec = spec[:, freq_mask]

    # Flip time axis for waterfall display
    spec = spec[::-1, :]

    return freqs, times, spec.T  # Return as (freq, time) for imshow


def plot_spectrogram(
    data,
    sample_rate,
    nfft=16384,
    overlap=0.5,
    fmin=12000,
    fmax=30000,
    save=False,
    filename="spectrogram",
    figsize=(14, 6),
    title=None,
    lang="en",
):
    """Plot a VLF spectrogram (waterfall display) with average spectrum.

    Creates a two-panel figure: top panel shows average spectrum,
    bottom panel shows time-frequency waterfall.

    Args:
        data (numpy.ndarray): 1D array containing the time-domain signal samples.
        sample_rate (float): Sampling rate in Hz.
        nfft (int, optional): FFT size. Default is 16384.
        overlap (float, optional): Window overlap fraction. Default is 0.5.
        fmin (float, optional): Minimum frequency in Hz. Default is 12000.
        fmax (float, optional): Maximum frequency in Hz. Default is 30000.
        save (bool, optional): If True, save figure to file. Default is False.
        filename (str, optional): Base filename for saved figure (without extension). Default is
            'spectrogram'.
        figsize (tuple, optional): Figure size in inches. Default is (14, 6).
        title (str, optional): Figure title. Default: "Spectrogram" in the chosen language.
        lang ({"en", "pt"}, optional): Language of the labels.

    Returns:
        matplotlib.figure.Figure: The created figure object.

    Examples:
        >>> signal, sr = sf.read('recording.wav')
        >>> fig = plot_spectrogram(signal, sr, fmin=16000, fmax=22000)
        >>> plt.show()
    """
    # Compute spectrogram
    freqs, times, spec = compute_spectrogram(data, sample_rate, nfft, overlap, fmin, fmax)

    text = PLOT_TEXT[lang]

    # Average spectrum
    avg_spectrum = np.mean(spec, axis=1)

    # Create figure
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(100, 100)

    # Top panel: average spectrum
    ax1 = fig.add_subplot(gs[0:24, :])
    ax1.plot(freqs, avg_spectrum, color=(0.098, 0.098, 0.439), linewidth=1)
    ax1.set_xlim(freqs[0], freqs[-1])
    ax1.set_ylabel("dB")
    ax1.tick_params(labelbottom=False)  # same frequencies as the panel below
    ax1.grid(True, alpha=0.3)
    ax1.set_title(text["spectrogram"] if title is None else title)

    # Bottom panel: waterfall
    ax2 = fig.add_subplot(gs[25:100, :])
    cmap = plt.get_cmap(colormap_vlf_standard())

    # spec is (frequency, time): transpose so frequency runs along x and time down y
    extent = (freqs[0], freqs[-1], times[0], times[-1])
    im = ax2.imshow(
        spec.T, cmap=cmap, extent=extent, aspect="auto", interpolation="nearest", origin="lower"
    )

    ax2.set_xlabel(text["frequency_khz"])
    ax2.set_ylabel(text["minutes"])

    plt.colorbar(im, ax=[ax1, ax2], label=text["level"])

    if save:
        plt.savefig(f"{filename}.png", bbox_inches="tight", dpi=300)

    return fig


def plot_spectrogram_highres(
    data,
    sample_rate,
    nfft=16384,
    overlap=0.9,
    fmin=17000,
    fmax=18600,
    tmin=0,
    tmax=1,
    save=False,
    filename="spectrogram_hires",
    figsize=(14, 6),
    title=None,
    lang="en",
):
    """Plot a high-resolution VLF spectrogram for narrowband analysis.

    Optimized for detailed examination of specific frequency/time regions
    (e.g., Morse code decoding, narrowband transmitter analysis).

    Args:
        data (numpy.ndarray): 1D array containing the time-domain signal samples.
        sample_rate (float): Sampling rate in Hz.
        nfft (int, optional): FFT size. Default is 16384.
        overlap (float, optional): Window overlap fraction. Default is 0.9 (high overlap for time
            resolution).
        fmin (float, optional): Minimum frequency in Hz. Default is 17000.
        fmax (float, optional): Maximum frequency in Hz. Default is 18600.
        tmin (float, optional): Minimum time in minutes. Default is 0.
        tmax (float, optional): Maximum time in minutes. Default is 1.
        save (bool, optional): If True, save figure to file. Default is False.
        filename (str, optional): Base filename for saved figure. Default is 'spectrogram_hires'.
        figsize (tuple, optional): Figure size in inches. Default is (14, 6).
        title (str, optional): Figure title. Default: "Spectrogram" in the chosen language.
        lang ({"en", "pt"}, optional): Language of the labels.

    Returns:
        matplotlib.figure.Figure: The created figure object.

    Examples:
        >>> signal, sr = sf.read('SAQ_recording.wav')
        >>> fig = plot_spectrogram_highres(signal, sr, fmin=17000, fmax=17400,
        ...                                 tmin=0.5, tmax=0.9)
        >>> plt.show()
    """
    Fs = float(sample_rate)
    nperseg = nfft
    noverlap = int(overlap * nfft)
    step = nperseg - noverlap

    # Window
    win = np.hamming(nperseg)
    win = win / np.sqrt(np.sum(win**2))

    # Frequency bins
    freqs = Fs / 2 * np.linspace(0, 1, nperseg // 2 + 1)

    # Number of blocks
    nblocks = int((len(data) - noverlap) / step)

    # Compute spectrogram
    spec = np.zeros((nblocks, nperseg // 2 + 1))
    for i in range(nblocks):
        start = i * step
        end = start + nperseg
        segment = data[start:end] * win
        fft_vals = np.fft.rfft(segment)
        magnitude = 2 * np.abs(fft_vals)  # Factor of 2 for single-sided
        spec[i, :] = 20 * np.log10(magnitude + 1e-12)

    # Time axis in minutes
    total_duration_min = len(data) / (Fs * 60)
    times = total_duration_min * np.linspace(0, 1, nblocks)

    # Filter frequency range
    freq_mask = (freqs >= fmin) & (freqs <= fmax)
    freqs = freqs[freq_mask] / 1000.0  # kHz
    spec = spec[:, freq_mask]

    # Filter time range
    time_mask = (times >= tmin) & (times <= tmax)
    times = times[time_mask]
    spec = spec[time_mask, :]

    # rows are frequencies; origin="lower" puts the lowest frequency at the bottom
    spec = spec.T

    # Create plot
    fig = plt.figure(figsize=figsize)
    cmap = plt.get_cmap(colormap_vlf_high_res())

    extent = (tmin, tmax, freqs[0], freqs[-1])
    plt.imshow(
        spec, cmap=cmap, extent=extent, aspect="auto", interpolation="nearest", origin="lower"
    )

    text = PLOT_TEXT[lang]
    plt.xlabel(text["minutes"])
    plt.ylabel(text["frequency_khz"])
    plt.title(text["spectrogram"] if title is None else title)
    plt.colorbar(label=text["level"])
    plt.axis("tight")

    if save:
        plt.savefig(f"{filename}.png", bbox_inches="tight", dpi=300)

    return fig


# ==============================================================================
# TIME SIGNAL DECODING
# ==============================================================================


def decode_msf_bitstream(bit_a, bit_b):
    """Decode MSF 60 kHz time code bitstream.

    MSF uses on-off carrier modulation with two bits per second (A and B slots).
    Logic: carrier ON = 0, carrier OFF = 1.

    Args:
        bit_a (array-like of int): 60 bits for A slot (seconds 00-59). bit_a[0] and bit_a[59] are
            minute markers.
        bit_b (array-like of int): 60 bits for B slot (seconds 00-59).

    Returns:
        dict: Decoded time information with keys:
            - 'datetime': (year, month, day, hour, minute) in UK civil time
            - 'weekday': 0=Sunday .. 6=Saturday
            - 'dut1_ms': DUT1 in milliseconds (UT1 - UTC)
            - 'parity': dict with odd parity check results
            - 'dst_warning': bool, DST change imminent
            - 'dst_active': bool, summer time in effect
            - 'minute_id_ok': bool, minute identifier (01111110) verified

    Notes:
        The time code refers to the minute *following* the transmission minute.
        Source: NPL CTM001 MSF 60 kHz Time and Date Code (2019) [^npl-msf-spec].

    References:
        [^npl-msf-spec]: https://www.npl.co.uk/getattachment/2afd4c3b-fc8d-486c-b2b9-fc9a5a66394c/msf-time-date-code-2019.pdf
    """
    bit_a = np.asarray(bit_a, dtype=int)
    bit_b = np.asarray(bit_b, dtype=int)

    if len(bit_a) != 60 or len(bit_b) != 60:
        raise ValueError("MSF bitstreams must be 60 bits each (seconds 00-59)")

    # Verify minute marker (second 00): bit_a[0]=1, bit_b[0]=1
    minute_marker_ok = bit_a[0] == 1 and bit_b[0] == 1

    # Verify minute identifier in A bits 52-59: 01111110
    minute_id = bit_a[52:60]
    minute_id_ok = np.array_equal(minute_id, [0, 1, 1, 1, 1, 1, 1, 0])

    # DUT1 from B bits 1-16 (seconds 01-16)
    # Positive DUT1: bits 1-8 set consecutively from bit 1
    # Negative DUT1: bits 9-16 set consecutively from bit 9
    dut1_b = bit_b[1:17]
    dut1_ms = 0
    # Positive
    pos_count = 0
    for i in range(8):
        if dut1_b[i] == 1:
            pos_count += 1
        else:
            break
    # Negative
    neg_count = 0
    for i in range(8, 16):
        if dut1_b[i] == 1:
            neg_count += 1
        else:
            break

    if pos_count > 0:
        dut1_ms = pos_count * 100
    elif neg_count > 0:
        dut1_ms = -neg_count * 100

    # BCD decode helper
    def bcd_decode(bits, weights):
        return sum(b * w for b, w in zip(bits, weights, strict=False))

    # Time/date from A bits 17-51 (seconds 17-51)
    year = bcd_decode(bit_a[17:25], [80, 40, 20, 10, 8, 4, 2, 1])
    month = bcd_decode(bit_a[25:30], [10, 8, 4, 2, 1])
    day = bcd_decode(bit_a[30:36], [20, 10, 8, 4, 2, 1])
    weekday = bcd_decode(bit_a[36:39], [4, 2, 1])  # 0=Sun..6=Sat
    hour = bcd_decode(bit_a[39:45], [20, 10, 8, 4, 2, 1])
    minute = bcd_decode(bit_a[45:52], [40, 20, 10, 8, 4, 2, 1])

    # Parity checks (odd parity)
    parity = {
        "year": (sum(bit_a[17:25]) + bit_b[54]) % 2 == 1,
        "date": (sum(bit_a[25:36]) + bit_b[55]) % 2 == 1,
        "weekday": (sum(bit_a[36:39]) + bit_b[56]) % 2 == 1,
        "time": (sum(bit_a[39:52]) + bit_b[57]) % 2 == 1,
    }

    dst_warning = bool(bit_b[53])
    dst_active = bool(bit_b[58])

    return {
        "datetime": (year, month, day, hour, minute),
        "weekday": int(weekday),
        "dut1_ms": dut1_ms,
        "parity": parity,
        "dst_warning": dst_warning,
        "dst_active": dst_active,
        "minute_marker_ok": minute_marker_ok,
        "minute_id_ok": minute_id_ok,
    }


def decode_dcf77_bitstream(bits):
    """Decode DCF77 77.5 kHz time code bitstream.

    DCF77 uses AM with carrier reduced to ~15% for 0.1s (logic 0) or 0.2s (logic 1).
    One bit per second. Second 59 has no pulse (sync marker).

    Args:
        bits (array-like of int or None): 60 elements for seconds 00-59. bits[59] should be None (no
            pulse).
            Values: 0 or 1 for seconds 0-58.

    Returns:
        dict: Decoded time information with keys:
            - 'datetime': (year, month, day, hour, minute) in CET/CEST
            - 'weekday': 1=Monday .. 7=Sunday (ISO 8601)
            - 'utc_offset_hours': 1 (CET) or 2 (CEST)
            - 'dst_announce': bool, DST change announced
            - 'leap_announce': bool, leap second announced
            - 'reserve_antenna': bool
            - 'parity': dict with even parity check results
            - 'sync_received': bool

    Notes:
        The time code refers to the minute *following* the transmission minute.
        Year is two digits (2000+). Source: PTB DCF77 specification [^ptb-dcf77-code].

    References:
        [^ptb-dcf77-code]: https://www.ptb.de/cms/en/ptb/fachabteilungen/abt4/fb-44/ag-442/dissemination-of-legal-time/dcf77/dcf77-time-code/
    """
    bits = np.asarray([b if b is not None else -1 for b in bits], dtype=int)

    if len(bits) != 60:
        raise ValueError("DCF77 bitstream must have 60 elements (seconds 00-59)")

    # Verify minute start (bit 0 = M = always 0)
    minute_start_ok = bits[0] == 0

    # Control bits
    reserve_antenna = bool(bits[15]) if bits[15] >= 0 else False
    dst_announce = bool(bits[16]) if bits[16] >= 0 else False
    z1 = bits[17] if bits[17] >= 0 else 0
    z2 = bits[18] if bits[18] >= 0 else 0
    leap_announce = bool(bits[19]) if bits[19] >= 0 else False
    s_bit_ok = bits[20] == 1

    # Time zone (PTB): CET is Z1=0, Z2=1 (UTC+1); CEST is Z1=1, Z2=0 (UTC+2)
    utc_offset = 2 if z1 else 1
    zone_ok = z1 != z2  # exactly one of Z1 (CEST) and Z2 (CET) is set

    # BCD decode helper
    def bcd(b, w):
        return sum(bi * wi for bi, wi in zip(b, w, strict=False))

    # Minutes (21-27), parity P1 (28)
    minute = bcd(bits[21:28], [1, 2, 4, 8, 10, 20, 40])
    p1_ok = (sum(bits[21:28]) + bits[28]) % 2 == 0

    # Hours (29-34), parity P2 (35)
    hour = bcd(bits[29:35], [1, 2, 4, 8, 10, 20])
    p2_ok = (sum(bits[29:35]) + bits[35]) % 2 == 0

    # Date (36-41)
    day = bcd(bits[36:42], [1, 2, 4, 8, 10, 20])

    # Weekday (42-44): Mon=1, Sun=7
    weekday = bcd(bits[42:45], [1, 2, 4])

    # Month (45-49)
    month = bcd(bits[45:50], [1, 2, 4, 8, 10])

    # Year (50-57), parity P3 (58)
    year = bcd(bits[50:58], [1, 2, 4, 8, 10, 20, 40, 80])
    p3_ok = (sum(bits[36:58]) + bits[58]) % 2 == 0

    # Sync at second 59 (no pulse)
    sync_received = bits[59] == -1

    return {
        "datetime": (2000 + year, month, day, hour, minute),
        "weekday": int(weekday),
        "utc_offset_hours": utc_offset,
        "zone_ok": zone_ok,
        "dst_announce": dst_announce,
        "leap_announce": leap_announce,
        "reserve_antenna": reserve_antenna,
        "parity": {"P1": p1_ok, "P2": p2_ok, "P3": p3_ok},
        "sync_received": sync_received,
        "minute_start_ok": minute_start_ok,
        "s_bit_ok": s_bit_ok,
    }


def carrier_envelope(signal, sample_rate, carrier, bandwidth=40.0, rate=1000):
    """Amplitude of one carrier over time.

    The signal is multiplied by a complex wave at the carrier frequency, which
    moves the carrier to 0 Hz, and then low-pass filtered.

    Args:
        signal (array-like): Recording samples.
        sample_rate (int): Sampling rate in Hz.
        carrier (float): Carrier frequency in Hz.
        bandwidth (float, optional): Low-pass cut-off in Hz.
        rate (int, optional): Sampling rate of the returned envelope in Hz.

    Returns:
        numpy.ndarray: Envelope sampled at ``rate``.
    """
    signal = np.asarray(signal, dtype=float)
    mixed = signal * np.exp(-2j * np.pi * carrier * np.arange(len(signal)) / sample_rate)
    # Silence around the recording: without it the filter starts from the first sample alone
    # and makes a false peak at the start
    pad = int(2 * sample_rate / bandwidth)
    mixed = np.pad(mixed, pad)
    sos = butter(4, bandwidth, fs=sample_rate, output="sos")
    filtered = sosfiltfilt(sos, mixed.real) + 1j * sosfiltfilt(sos, mixed.imag)
    return np.abs(filtered[pad : len(filtered) - pad])[:: int(sample_rate) // rate]


def _carrier_low(envelope, threshold):
    """Boolean array: True while the carrier is off (or reduced)."""
    if threshold is None:
        threshold = (np.percentile(envelope, 95) + np.percentile(envelope, 2)) / 2
    return envelope < threshold


def _low_runs(low):
    """Start and length of every stretch where the carrier is low."""
    edges = np.flatnonzero(np.diff(low.astype(int))) + 1
    starts = [e for e in edges if low[e]]
    ends = [e for e in edges if not low[e]]
    return [(s, next(e for e in ends if e > s) - s) for s in starts if ends and s < ends[-1]]


def _slot(low, start, begin_ms, end_ms, rate):
    """1 if the carrier is mostly low in the given slot of a second."""
    part = low[start + begin_ms * rate // 1000 : start + end_ms * rate // 1000]
    return int(part.mean() > 0.5)


def extract_msf_bits_from_envelope(envelope, sample_rate=1000, threshold=None):
    """Extract the MSF A and B bits of every complete minute.

    Args:
        envelope (array-like): Carrier envelope, for example from ``carrier_envelope``.
        sample_rate (int, optional): Sampling rate of the envelope in Hz.
        threshold (float, optional): Carrier detection threshold. Estimated from the data if None.

    Returns:
        list of tuple: One ``(start_seconds, bit_a, bit_b)`` per minute, in order.
    """
    low = _carrier_low(np.asarray(envelope), threshold)
    minutes = []
    for start, length in _low_runs(low):
        # The minute marker is the only 500 ms gap
        if length < 0.42 * sample_rate or start + 59.5 * sample_rate > len(low):
            continue
        bit_a, bit_b = [1], [1]
        for second in range(1, 60):
            t = start + second * sample_rate
            bit_a.append(_slot(low, t, 110, 190, sample_rate))
            bit_b.append(_slot(low, t, 210, 290, sample_rate))
        minutes.append((float(start / sample_rate), bit_a, bit_b))
    return minutes


def extract_dcf77_bits_from_envelope(envelope, sample_rate=1000, threshold=None):
    """Extract the DCF77 bits of every complete minute.

    Args:
        envelope (array-like): Carrier envelope, for example from ``carrier_envelope``.
        sample_rate (int, optional): Sampling rate of the envelope in Hz.
        threshold (float, optional): Carrier detection threshold. Estimated from the data if None.

    Returns:
        list of tuple: One ``(start_seconds, bits)`` per minute, where ``bits[59]`` is None.
    """
    low = _carrier_low(np.asarray(envelope), threshold)
    starts = [s for s, length in _low_runs(low) if length > 0.05 * sample_rate]
    minutes = []
    for before, start in pairwise(starts):
        # Second 59 has no pulse, so a minute starts after a 2 s gap
        if start - before < 1.6 * sample_rate or start + 59 * sample_rate > len(low):
            continue
        bits = [_slot(low, start + k * sample_rate, 120, 180, sample_rate) for k in range(59)]
        minutes.append((float(start / sample_rate), [*bits, None]))
    return minutes


# ==============================================================================
# MORSE CODE AND FREQUENCY SHIFT KEYING
# ==============================================================================

#: International Morse code: letters and figures.
MORSE_CODE = {
    ".-": "A", "-...": "B", "-.-.": "C", "-..": "D", ".": "E", "..-.": "F", "--.": "G",
    "....": "H", "..": "I", ".---": "J", "-.-": "K", ".-..": "L", "--": "M", "-.": "N",
    "---": "O", ".--.": "P", "--.-": "Q", ".-.": "R", "...": "S", "-": "T", "..-": "U",
    "...-": "V", ".--": "W", "-..-": "X", "-.--": "Y", "--..": "Z",
    "-----": "0", ".----": "1", "..---": "2", "...--": "3", "....-": "4",
    ".....": "5", "-....": "6", "--...": "7", "---..": "8", "----.": "9",
}  # fmt: skip


def fsk_marks(signal, sample_rate, mark, space, bandwidth=20.0, rate=1000):
    """Key up or key down of a frequency shift keyed (FSK) Morse transmission.

    In FSK the transmitter never stops: it sends one frequency, ``mark``, while
    the key is down and another, ``space``, while it is up. Comparing the
    amplitude of the two frequencies tells which one is on.

    Args:
        signal (array-like): Recording samples.
        sample_rate (int): Sampling rate in Hz.
        mark (float): Frequency sent while the key is down, in Hz.
        space (float): Frequency sent while the key is up, in Hz.
        bandwidth (float, optional): Low-pass cut-off of each envelope in Hz; keep it below half the
            shift.
        rate (int, optional): Sampling rate of the result in Hz.

    Returns:
        numpy.ndarray of bool: True while the mark frequency is the stronger one.
    """
    up = carrier_envelope(signal, sample_rate, mark, bandwidth, rate)
    down = carrier_envelope(signal, sample_rate, space, bandwidth, rate)
    return up > down


def _runs(keyed):
    """Start, length and value of each run of equal values."""
    keyed = np.asarray(keyed, dtype=bool)
    edges = np.flatnonzero(np.diff(keyed.astype(int))) + 1
    starts = np.r_[0, edges]
    lengths = np.diff(np.r_[starts, len(keyed)])
    return starts, lengths, keyed[starts]


def decode_morse(keyed, rate=1000, dot=None):
    """Turn a key-down/key-up sequence into text.

    A dash lasts three dots; the gap is one dot inside a letter, three dots
    between letters and seven dots between words.

    Args:
        keyed (array-like of bool): True while the key is down, sampled ``rate`` times per second.
        rate (int, optional): Samples per second of ``keyed``.
        dot (float, optional): Length of a dot in seconds. Estimated from the marks when not given.

    Returns:
        str: Decoded words separated by spaces; ``?`` marks a sign that is not Morse.
    """
    starts, lengths, values = _runs(keyed)
    seconds = lengths / rate
    if dot is None:
        marks = seconds[values & (seconds > 0.02)]
        dot = float(np.percentile(marks, 25)) if len(marks) else 0.1
    words, letters, sign = [], [], ""
    for value, length in zip(values, seconds, strict=True):
        if value:
            if length < 0.4 * dot:
                continue  # a short noise burst
            sign += "." if length < 2 * dot else "-"
        elif length > 2 * dot:
            if sign:
                letters.append(MORSE_CODE.get(sign, "?"))
                sign = ""
            if length > 5 * dot and letters:
                words.append("".join(letters))
                letters = []
    if sign:
        letters.append(MORSE_CODE.get(sign, "?"))
    if letters:
        words.append("".join(letters))
    return " ".join(words)


def morse_keying(text, wpm=15, rate=1000):
    """Key-down/key-up sequence of a text in International Morse code.

    Timing follows Recommendation ITU-R M.1677-1: a dash is three dots; the gap is
    one dot inside a letter, three dots between letters and seven dots between words.
    The speed uses the standard word PARIS, 50 dots long, so a dot lasts
    ``60 / (50 * wpm) = 1.2 / wpm`` seconds.

    Args:
        text (str): Letters, digits and spaces; other characters are skipped.
        wpm (float, optional): Speed in words per minute.
        rate (int, optional): Samples per second of the returned sequence.

    Returns:
        numpy.ndarray of bool: True while the key is down.

    Examples:
        >>> decode_morse(morse_keying("SOS", wpm=20))
        'SOS'
    """
    code = {letter: sign for sign, letter in MORSE_CODE.items()}
    dot = int(round(1.2 / wpm * rate))
    units = []
    for w, word in enumerate(text.upper().split()):
        if w:
            units.append((False, 7))
        letters = [code[c] for c in word if c in code]
        for i, sign in enumerate(letters):
            if i:
                units.append((False, 3))
            for j, element in enumerate(sign):
                if j:
                    units.append((False, 1))
                units.append((True, 1 if element == "." else 3))
    units.append((False, 7))
    return np.concatenate([np.full(n * dot, key) for key, n in units])


def morse_audio(text, wpm=15, pitch=600.0, sample_rate=8000):
    """Morse code of a text as a tone that switches on and off (on-off keying, like SAQ).

    Args:
        text (str): Message to send.
        wpm (float, optional): Speed in words per minute (see ``morse_keying``).
        pitch (float, optional): Frequency of the tone in hertz.
        sample_rate (int, optional): Samples per second.

    Returns:
        numpy.ndarray: The sound, between -1 and 1.
    """
    keyed = morse_keying(text, wpm=wpm, rate=sample_rate)
    t = np.arange(len(keyed)) / sample_rate
    # 5 ms rise and fall, so that the clicks at each key change are soft
    ramp = np.ones(max(1, int(0.005 * sample_rate))) / max(1, int(0.005 * sample_rate))
    envelope = np.convolve(keyed.astype(float), ramp, mode="same")
    return envelope * np.sin(2 * np.pi * pitch * t)


# ==============================================================================
# RADIO DIRECTION FINDING (Lab06)
# ==============================================================================


def loops_to_north_east(h_a, h_b, azimuth_a, azimuth_b):
    """Turn the signals of two loops with any axes into north and east loop signals.

    A small loop whose axis points to azimuth ``u`` receives a wave arriving from
    azimuth ``A`` with strength ``cos(A - u) = cos(A) cos(u) + sin(A) sin(u)``.
    Two loops give two such equations, solved here for the signals of an exact
    north-south loop and an exact east-west loop.

    Args:
        h_a (complex or array of complex): Signal (for example FFT bins) of the first loop.
        h_b (complex or array of complex): Signal of the second loop.
        azimuth_a (float): Effective azimuth of the axis of the first loop, in degrees.
        azimuth_b (float): Effective azimuth of the axis of the second loop, in degrees.

    Returns:
        tuple: ``(h_ns, h_ew)``, the north-south and east-west loop signals.
    """
    a, b = np.radians(azimuth_a), np.radians(azimuth_b)
    matrix = np.array([[np.cos(a), np.sin(a)], [np.cos(b), np.sin(b)]])
    inverse = np.linalg.inv(matrix)
    h_ns = inverse[0, 0] * h_a + inverse[0, 1] * h_b
    h_ew = inverse[1, 0] * h_a + inverse[1, 1] * h_b
    return h_ns, h_ew


def watson_watt_bearing(h_ns, h_ew, e_field=None):
    """Bearing of a signal received on crossed loops, by the Watson-Watt formula.

    ``tan(2B) = 2 |Hew| |Hns| cos(delta) / (|Hns|^2 - |Hew|^2)``, where ``delta``
    is the phase between the two loop signals (P. Nicholson, personal
    communication, 2012). The loops alone give the bearing modulo 180 degrees.
    With the vertical electric field the ambiguity is removed: the loop signal
    synthesised on bearing ``B`` must be in phase with it, otherwise add 180.

    Args:
        h_ns (complex or array of complex): North-south loop signal (for example FFT bins).
        h_ew (complex or array of complex): East-west loop signal.
        e_field (complex or array of complex, optional): Vertical electric field signal at the same
            frequency.

    Returns:
        numpy.ndarray or float: Bearing in degrees: 0-180 without ``e_field``, 0-360 with it.
    """
    h_ns, h_ew = np.asarray(h_ns), np.asarray(h_ew)
    delta = np.angle(h_ns * np.conj(h_ew))
    bearing = 0.5 * np.arctan2(
        2 * np.abs(h_ew) * np.abs(h_ns) * np.cos(delta), np.abs(h_ns) ** 2 - np.abs(h_ew) ** 2
    )
    if e_field is None:
        return np.degrees(bearing) % 180
    synthesised = h_ns * np.cos(bearing) + h_ew * np.sin(bearing)
    opposite = np.abs(np.angle(synthesised * np.conj(e_field))) > np.pi / 2
    return (np.degrees(bearing) + 180 * opposite) % 360


def mean_bearing(bearings):
    """Average of bearings in degrees (0-360), taking care of the jump at 360.

    The mean of 350 and 10 degrees is 0, not 180: each bearing is turned into a
    unit arrow, the arrows are added, and the direction of the sum is returned.
    """
    angles = np.radians(np.asarray(bearings))
    return np.degrees(np.arctan2(np.sin(angles).sum(), np.cos(angles).sum())) % 360


def carrier_power(signal, sample_rate, freq, half_width=100):
    """Power received from one transmitter, second by second, without the noise.

    The power within ``half_width`` of the carrier is added up. The noise, estimated from
    the frequencies 250 to 450 Hz away on both sides, is subtracted.

    Args:
        signal (array-like): Recording samples.
        sample_rate (int): Samples per second.
        freq (float): Carrier frequency in hertz.
        half_width (float, optional): Half of the width of the signal in hertz.

    Returns:
        numpy.ndarray: One power per whole second, in arbitrary units. A signal weaker than
            the noise can give a value below zero.
    """
    size = int(sample_rate)
    pieces = np.asarray(signal)[: len(signal) // size * size].reshape(-1, size)
    power = np.abs(np.fft.rfft(pieces * np.hanning(size), axis=1)) ** 2
    away = np.abs(np.fft.rfftfreq(size, 1 / sample_rate) - freq)
    inside = away <= half_width
    noise = np.median(power[:, (away > 250) & (away < 450)], axis=1)
    return power[:, inside].sum(axis=1) - inside.sum() * noise


def four_position_bearing(p_ns, p_nesw, p_ew, p_nwse):
    """Bearing of a transmitter from the power received by one loop in four positions.

    A loop receives a fraction ``cos(A)`` of a wave at angle ``A`` from its axis, so
    ``tan(A) = sqrt(p_ew / p_ns)``. This gives two mirror directions, ``A`` and ``180 - A``;
    the diagonal position with more power tells which one is right.

    Args:
        p_ns (float or array): Power with the axis north-south.
        p_nesw (float or array): Power with the axis north-east to south-west.
        p_ew (float or array): Power with the axis east-west.
        p_nwse (float or array): Power with the axis north-west to south-east.

    Returns:
        numpy.ndarray or float: Bearing in degrees, 0-180. The opposite direction is equally
            possible.
    """
    angle = np.degrees(np.arctan2(np.sqrt(np.maximum(p_ew, 0)), np.sqrt(np.maximum(p_ns, 0))))
    return np.where(np.asarray(p_nesw) >= p_nwse, angle, 180 - angle)[()] % 180


def direction_map(origin, radius, ax=None, figsize=(8, 8)):
    """Map centred on ``origin`` where directions from the centre are true.

    In this azimuthal equidistant projection every great circle through the centre is a
    straight line, and its angle from the top of the map is its azimuth.

    Args:
        origin (tuple of (float, float)): (latitude, longitude) of the centre in decimal degrees.
        radius (float): Distance from the centre to the edge of the map in kilometres.
        ax (cartopy.mpl.geoaxes.GeoAxes, optional): Axes to draw on, already in this projection.
            Default: a new figure.
        figsize (tuple, optional): Size of the new figure in inches.

    Returns:
        cartopy.mpl.geoaxes.GeoAxes: The map. Its x and y are metres east and north of the
            centre.
    """
    if ax is None:
        projection = ccrs.AzimuthalEquidistant(origin[1], origin[0])
        ax = plt.figure(figsize=figsize).add_subplot(projection=projection)
    size = radius * 1000
    ax.set_extent((-size, size, -size, size), crs=ax.projection)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#d8f5d0")
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), edgecolor="0.5", linewidth=0.5)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), edgecolor="0.6", linewidth=0.4)
    ax.plot(0, 0, "o", markerfacecolor="white", markeredgecolor="black", markersize=9, zorder=5)
    return ax


def destination_point(origin, bearing, distance, radius=6371.0):
    """Point reached by travelling from ``origin`` along a great circle.

    Args:
        origin (tuple of (float, float)): (latitude, longitude) in decimal degrees.
        bearing (float): Initial azimuth in degrees, clockwise from north.
        distance (float or array): Distance travelled in kilometres.
        radius (float, optional): Earth radius in kilometres.

    Returns:
        tuple: ``(latitude, longitude)`` in decimal degrees.
    """
    lat1, lon1 = np.radians(origin[0]), np.radians(origin[1])
    theta = np.radians(bearing)
    d = np.asarray(distance) / radius
    lat2 = np.arcsin(np.sin(lat1) * np.cos(d) + np.cos(lat1) * np.sin(d) * np.cos(theta))
    lon2 = lon1 + np.arctan2(
        np.sin(theta) * np.sin(d) * np.cos(lat1), np.cos(d) - np.sin(lat1) * np.sin(lat2)
    )
    return np.degrees(lat2), (np.degrees(lon2) + 540) % 360 - 180


# ==============================================================================
# PULSE GROUPS (Loran-C, Lab05)
# ==============================================================================


def fold_cycles(x, period):
    """Average a signal over pieces of ``period`` samples.

    What repeats every ``period`` samples adds up in the same place; noise that
    does not repeat partly cancels (by about the square root of the number of
    pieces). The end of the signal that does not fill a whole piece is dropped.

    Returns:
        numpy.ndarray: One averaged piece, ``period`` samples long.
    """
    x = np.asarray(x, dtype=float)
    cycles = len(x) // period
    return x[: cycles * period].reshape(cycles, period).mean(axis=0)


def find_pulse_group(folded, offsets, start=0, length=None, spread=3):
    """Start of the pulse group that best fits a pattern, in a folded cycle.

    A Loran-C station sends a group of pulses at fixed offsets (eight pulses 1 ms
    apart; the master adds a ninth 2 ms after the eighth). The score of a start
    is the weakest of the pulses it would contain, so a group only scores high if
    *every* pulse is there: a strong group one pulse away does not fit.

    Args:
        folded (array): One cycle (for example from :func:`fold_cycles`); it wraps around.
        offsets (sequence of int): Pulse positions after the start, in samples.
        start (int, optional): First sample of the search.
        length (int, optional): Number of samples to search from ``start`` (wrapping). Default: all.
        spread (int, optional): Each pulse may be up to this many samples early or late.

    Returns:
        tuple of (int, float): The start, in samples, and its score.
    """
    folded = np.asarray(folded, dtype=float)
    n = len(folded)
    wide = np.max([np.roll(folded, k) for k in range(-spread, spread + 1)], axis=0)
    score = np.min([np.roll(wide, -o) for o in offsets], axis=0)
    where = (start + np.arange(n if length is None else length)) % n
    best = where[np.argmax(score[where])]
    # several starts within the spread tie: keep the one where the pulses add up most
    near = (best + np.arange(-spread, spread + 1)) % n
    exact = [folded[(k + np.asarray(offsets)) % n].sum() for k in near]
    best = near[np.argmax(exact)]
    return int(best), float(score[best])


def colormap_direction():
    """Circular palette for directions of arrival (Lab06).

    A bearing is an angle: 359 degrees is next to 0 degrees, so the palette must
    end with the colour it starts with. This is matplotlib's ``hsv`` colour
    wheel, as in the Colour Direction Finder of Spectrum Lab (DL4YHF, DF6NM):
    red is north, yellow-green east, cyan south and blue-violet west.
    """
    return plt.get_cmap("hsv")


def plot_direction_spectrogram(
    bearing, level, duration, fmin, fmax, title="", lang="en", figsize=(14, 6)
):
    """Spectrogram coloured by direction of arrival, with a compass colour wheel.

    The colour of each point is its bearing and its brightness is its level,
    so signals from different directions have different colours.

    Args:
        bearing (2-D array): Bearing in degrees (0-360), one row per time piece, one column per bin.
        level (2-D array): Level in dB, same shape as ``bearing``.
        duration (float): Time covered by the rows, in seconds.
        fmin (float): Frequency of the first column, in Hz.
        fmax (float): Frequency of the last column, in Hz.
        title (str, optional): Figure title.
        lang (str, optional): ``"en"`` or ``"pt"`` for the axis labels.
        figsize (tuple, optional): Figure size in inches.

    Returns:
        matplotlib.figure.Figure: The figure.
    """
    lo, hi = np.percentile(level, 40), np.percentile(level, 99.7)
    brightness = np.clip((level - lo) / (hi - lo), 0, 1)
    hue = np.asarray(bearing) / 360
    rgb = hsv_to_rgb(np.dstack([hue, np.ones_like(brightness), brightness]))

    text = PLOT_TEXT[lang]
    fig = plt.figure(figsize=figsize)
    ax = fig.add_axes((0.06, 0.1, 0.72, 0.82))
    ax.imshow(
        np.transpose(rgb, (1, 0, 2)),
        origin="lower",
        aspect="auto",
        extent=(0, duration, fmin / 1000, fmax / 1000),
    )
    ax.set_xlabel(text["time"])
    ax.set_ylabel(text["frequency"].replace("(Hz)", "(kHz)"))
    ax.set_title(title)

    wheel = fig.add_axes((0.8, 0.35, 0.18, 0.4), projection="polar")
    wheel.set_theta_zero_location("N")
    wheel.set_theta_direction(-1)
    theta, radius = np.meshgrid(np.radians(np.arange(361)), np.linspace(0.6, 1, 10))
    wheel.pcolormesh(
        theta, radius, theta, cmap=colormap_direction(), vmin=0, vmax=2 * np.pi, shading="auto"
    )
    wheel.set_yticks([])
    wheel.set_xticks(np.radians([0, 90, 180, 270]))
    wheel.set_xticklabels(["N", "E", "S", "W"] if lang == "en" else ["N", "E", "S", "O"])
    return fig
