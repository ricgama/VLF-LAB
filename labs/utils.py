"""
VLF-LAB Utility Functions

This module provides common utility functions for VLF signal analysis,
including signal processing, visualization, and geographic calculations.

Functions
---------
- Geographic calculations: distance, azimuth, map plotting
- Signal processing: spectrogram generation, FFT analysis
- Visualization: graph setup, custom colormaps

Dependencies
------------
- numpy, scipy, matplotlib, cartopy, soundfile, tqdm

Author
------
VLF-LAB Project

License
-------
MIT
"""

import math
import warnings

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.transforms import offset_copy

# Suppress specific warnings
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")

# ==============================================================================
# GEOGRAPHIC CALCULATIONS
# ==============================================================================


def great_circle_distance(origin, destination, radius=6371.0):
    """
    Calculate the great-circle distance between two points on Earth.

    Uses the spherical law of cosines formula. Assumes a spherical Earth model.

    Parameters
    ----------
    origin : tuple of (float, float)
        (latitude, longitude) of the first point in decimal degrees.
    destination : tuple of (float, float)
        (latitude, longitude) of the second point in decimal degrees.
    radius : float, optional
        Earth radius in kilometers. Default is 6371 km (mean radius).

    Returns
    -------
    float
        Distance between the two points in kilometers.

    Examples
    --------
    >>> lisbon = (38.7223, -9.1393)
    >>> porto = (41.1579, -8.6291)
    >>> great_circle_distance(lisbon, porto)
    274.32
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
    """
    Calculate the initial azimuth (bearing) from origin to destination.

    Azimuth is the angle clockwise from true north to the great-circle path
    connecting the two points, measured at the origin point.

    Parameters
    ----------
    origin : tuple of (float, float)
        (latitude, longitude) of the starting point in decimal degrees.
    destination : tuple of (float, float)
        (latitude, longitude) of the target point in decimal degrees.

    Returns
    -------
    float
        Azimuth in degrees (0-360), where 0° = North, 90° = East,
        180° = South, 270° = West.

    Notes
    -----
    Uses the atan2 formula for azimuth calculation on a sphere.
    The result is normalized to [0, 360) degrees.

    Examples
    --------
    >>> lisbon = (38.7223, -9.1393)
    >>> porto = (41.1579, -8.6291)
    >>> calculate_azimuth(lisbon, porto)
    350.2  # Approximately North-Northwest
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


def plot_transmitter_map(transmitter_dict, extent=None, figsize=(12, 8)):
    """
    Plot VLF/LF transmitter locations on a world map.

    Creates a Cartopy map with transmitter positions marked and labeled.

    Parameters
    ----------
    transmitter_dict : dict
        Dictionary mapping transmitter names/callsigns to (latitude, longitude) tuples.
        Example: {'DHO38': (53.083, 7.617), 'SAQ': (57.113, 12.397)}
    extent : list of [min_lon, max_lon, min_lat, max_lat], optional
        Map extent in PlateCarree coordinates. Default covers Europe/North Atlantic.
    figsize : tuple, optional
        Figure size in inches (width, height). Default is (12, 8).

    Returns
    -------
    matplotlib.figure.Figure
        The created figure object.

    Examples
    --------
    >>> transmitters = {'SAQ': (57.113, 12.397), 'DHO38': (53.083, 7.617)}
    >>> fig = plot_transmitter_map(transmitters)
    >>> plt.show()
    """
    if extent is None:
        extent = [-20, 30, 30, 75]  # Default: Europe/North Atlantic

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    ax.set_extent(extent, ccrs.PlateCarree())

    # Extract coordinates
    lons = [coord[1] for coord in transmitter_dict.values()]
    lats = [coord[0] for coord in transmitter_dict.values()]

    # Plot transmitters
    ax.scatter(lons, lats, c="red", s=50, zorder=5, transform=ccrs.PlateCarree())

    # Add map features
    ax.stock_img()
    ax.add_feature(cfeature.BORDERS, linewidth=0.5)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
    ax.gridlines(draw_labels=True, linewidth=0.5, alpha=0.5)

    # Add labels with offset
    geodetic_transform = ccrs.Geodetic()._as_mpl_transform(ax)
    text_transform = offset_copy(geodetic_transform, units="dots", x=-15)

    for name, (lat, lon) in transmitter_dict.items():
        ax.text(
            lon,
            lat,
            name,
            verticalalignment="center",
            horizontalalignment="right",
            transform=text_transform,
            bbox={"facecolor": "sandybrown", "alpha": 0.7, "boxstyle": "round", "pad": 0.3},
            fontsize=9,
            zorder=10,
        )

    return fig


def plot_great_circle_path(origin, destination, names=None, extent=None, figsize=(12, 8)):
    """
    Plot the great-circle path between two points on a map.

    Parameters
    ----------
    origin : tuple of (float, float)
        (latitude, longitude) of the starting point.
    destination : tuple of (float, float)
        (latitude, longitude) of the ending point.
    names : list of str, optional
        Labels for the two points. Default is ['Point 1', 'Point 2'].
    extent : list of [min_lon, max_lon, min_lat, max_lat], optional
        Map extent in PlateCarree coordinates.
    figsize : tuple, optional
        Figure size in inches (width, height). Default is (12, 8).

    Returns
    -------
    matplotlib.figure.Figure
        The created figure object.

    Examples
    --------
    >>> saq = (57.113, 12.397)
    >>> viseu = (40.658, -7.912)
    >>> fig = plot_great_circle_path(saq, viseu, names=['SAQ', 'Viseu'])
    >>> plt.show()
    """
    if names is None:
        names = ["Point 1", "Point 2"]
    if extent is None:
        extent = [-20, 30, 30, 75]

    lat1, lon1 = origin
    lat2, lon2 = destination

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
    ax.plot(lons, lats, c="red", linewidth=2, transform=ccrs.Geodetic(), zorder=5)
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
    """
    Create a standardized plot with common formatting.

    Parameters
    ----------
    title : str, optional
        Plot title. Default is empty string.
    xlabel : str, optional
        X-axis label. Default is empty string.
    ylabel : str, optional
        Y-axis label. Default is empty string.
    ylim : float, optional
        Symmetric y-axis limits [-ylim, ylim]. Default is None (auto).
    figsize : tuple, optional
        Figure size in inches (width, height). Default is None (matplotlib default).

    Returns
    -------
    matplotlib.axes.Axes
        The created axes object for further plotting.

    Examples
    --------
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


def colormap_vlf_standard():
    """
    Create the standard VLF-LAB colormap for spectrograms.

    A custom colormap optimized for VLF spectrogram visualization,
    transitioning from white through blue to red.

    Returns
    -------
    matplotlib.colors.LinearSegmentedColormap
        The custom colormap object.

    Examples
    --------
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
    """
    Create the high-resolution VLF-LAB colormap for detailed spectrograms.

    Similar to the standard colormap but with sharper transitions
    for high-resolution waterfall displays.

    Returns
    -------
    matplotlib.colors.LinearSegmentedColormap
        The custom colormap object.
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
    """
    Compute spectrogram of a signal using overlapped FFT segments.

    This is a low-level function that computes the spectrogram matrix
    without plotting. Use `plot_spectrogram()` for visualization.

    Parameters
    ----------
    data : numpy.ndarray
        1D array containing the time-domain signal samples.
    sample_rate : float
        Sampling rate in Hz.
    nfft : int, optional
        Number of FFT points (window size). Default is 16384.
    overlap : float, optional
        Overlap fraction between consecutive windows (0 to 1). Default is 0.5.
    fmin : float, optional
        Minimum frequency to include in output (Hz). Default is 12000.
    fmax : float, optional
        Maximum frequency to include in output (Hz). Default is 30000.
    window : str or array, optional
        Window function. Default is 'hamming'.

    Returns
    -------
    tuple
        (frequencies, times, spectrogram) where:
        - frequencies: 1D array of frequency bin centers (Hz)
        - times: 1D array of time bin centers (seconds)
        - spectrogram: 2D array of shape (n_freq, n_time) in dB

    Notes
    -----
    The spectrogram is returned in dB scale (20*log10 of magnitude).
    The time axis is in minutes for VLF convention.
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
):
    """
    Plot a VLF spectrogram (waterfall display) with average spectrum.

    Creates a two-panel figure: top panel shows average spectrum,
    bottom panel shows time-frequency waterfall.

    Parameters
    ----------
    data : numpy.ndarray
        1D array containing the time-domain signal samples.
    sample_rate : float
        Sampling rate in Hz.
    nfft : int, optional
        FFT size. Default is 16384.
    overlap : float, optional
        Window overlap fraction. Default is 0.5.
    fmin : float, optional
        Minimum frequency in Hz. Default is 12000.
    fmax : float, optional
        Maximum frequency in Hz. Default is 30000.
    save : bool, optional
        If True, save figure to file. Default is False.
    filename : str, optional
        Base filename for saved figure (without extension). Default is 'spectrogram'.
    figsize : tuple, optional
        Figure size in inches. Default is (14, 6).

    Returns
    -------
    matplotlib.figure.Figure
        The created figure object.

    Examples
    --------
    >>> signal, sr = sf.read('recording.wav')
    >>> fig = plot_spectrogram(signal, sr, fmin=16000, fmax=22000)
    >>> plt.show()
    """
    # Compute spectrogram
    freqs, times, spec = compute_spectrogram(data, sample_rate, nfft, overlap, fmin, fmax)

    # Average spectrum
    avg_spectrum = np.mean(spec, axis=1)

    # Create figure
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(100, 100)

    # Top panel: average spectrum
    ax1 = fig.add_subplot(gs[0:24, :])
    ax1.plot(freqs, avg_spectrum, color=(0.098, 0.098, 0.439), linewidth=1)
    ax1.set_xlim(freqs[0], freqs[-1])
    ax1.set_ylabel("Spectral Density (dB)")
    ax1.grid(True, alpha=0.3)
    ax1.set_title(f"Spectrogram: {filename}")

    # Bottom panel: waterfall
    ax2 = fig.add_subplot(gs[25:100, :])
    cmap = plt.get_cmap(colormap_vlf_standard())

    extent = (freqs[0], freqs[-1], times[0], times[-1])
    im = ax2.imshow(
        spec, cmap=cmap, extent=extent, aspect="auto", interpolation="nearest", origin="lower"
    )

    ax2.set_xlabel("Frequency (kHz)")
    ax2.set_ylabel("Time (minutes)")
    ax2.set_title("Waterfall Display")

    plt.colorbar(im, ax=ax2, label="Power (dB)")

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
):
    """
    Plot a high-resolution VLF spectrogram for narrowband analysis.

    Optimized for detailed examination of specific frequency/time regions
    (e.g., Morse code decoding, narrowband transmitter analysis).

    Parameters
    ----------
    data : numpy.ndarray
        1D array containing the time-domain signal samples.
    sample_rate : float
        Sampling rate in Hz.
    nfft : int, optional
        FFT size. Default is 16384.
    overlap : float, optional
        Window overlap fraction. Default is 0.9 (high overlap for time resolution).
    fmin : float, optional
        Minimum frequency in Hz. Default is 17000.
    fmax : float, optional
        Maximum frequency in Hz. Default is 18600.
    tmin : float, optional
        Minimum time in minutes. Default is 0.
    tmax : float, optional
        Maximum time in minutes. Default is 1.
    save : bool, optional
        If True, save figure to file. Default is False.
    filename : str, optional
        Base filename for saved figure. Default is 'spectrogram_hires'.
    figsize : tuple, optional
        Figure size in inches. Default is (14, 6).

    Returns
    -------
    matplotlib.figure.Figure
        The created figure object.

    Examples
    --------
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

    # Transpose and flip for waterfall
    spec = spec.T[::-1, :]

    # Create plot
    fig = plt.figure(figsize=figsize)
    cmap = plt.get_cmap(colormap_vlf_high_res())

    extent = (tmin, tmax, freqs[0], freqs[-1])
    plt.imshow(
        spec, cmap=cmap, extent=extent, aspect="auto", interpolation="nearest", origin="lower"
    )

    plt.xlabel("Time (minutes)")
    plt.ylabel("Frequency (kHz)")
    plt.title(f"High-Res Spectrogram: {filename}")
    plt.colorbar(label="Power (dB)")
    plt.axis("tight")

    if save:
        plt.savefig(f"{filename}.png", bbox_inches="tight", dpi=300)

    return fig


# ==============================================================================
# DEMONSTRATION / TEST
# ==============================================================================

if __name__ == "__main__":
    # Quick self-test

    # Test geographic functions
    viseu = (40.6582338, -7.9123233)
    saq = (57.113, 12.397)

    dist = great_circle_distance(saq, viseu)
    az = calculate_azimuth(saq, viseu)

    # Test colormaps
    cmap1 = colormap_vlf_standard()
    cmap2 = colormap_vlf_high_res()
