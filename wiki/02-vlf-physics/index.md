---
type: Bundle
title: VLF Propagation Physics
description: Physics of VLF wave propagation in Earth-ionosphere waveguide
okf_version: "0.3"
generated:
  by: human:vlf-lab-team
  at: "2026-12-12T14:00:00Z"
status: draft
tags: [waveguide, ionosphere, solar-flare, sids, propagation, modes]
sources:
  - id: thomson-2025
    resource: https://doi.org/10.1029/2024JA033610
    title: "Ionospheric D Region: Characteristics Near Dawn and Dusk"
    author: Thomson, N.R., Clilverd, M.A., Rodger, C.J. (Journal of Geophysical Research Space Physics, 130, e2024JA033610)
    last_modified: "2025-01-01"
    classification: source:official-publication
  - id: thomson-2007
    resource: https://doi.org/10.1029/2007JA012271
    title: Nighttime ionospheric D-region parameters from VLF phase and amplitude
    author: Thomson, N.R., Clilverd, M.A., McRae, W.M. (Journal of Geophysical Research, 112, A07304)
    last_modified: "2007-07-01"
    classification: source:official-publication
---

# 02-vlf-physics — VLF Propagation Physics

Physics of Very Low Frequency wave propagation in the Earth-ionosphere waveguide.

## Pages

No page has been written in this section yet. Planned topics, following Lab 2:

- The Earth-ionosphere waveguide
- Day and night: why the signal changes at sunrise and sunset
- Solar flares and sudden ionospheric disturbances

## Key Parameters

VLF waves travel between the ground and the lowest edge of the ionosphere, the D region, at
heights of about 70 km by day and about 85 km by night [^thomson-2025]. Radio scientists
describe the D region with two "Wait" parameters: a height $H'$ and a sharpness $\beta$, a measure of the
slope of the electron density in the lower D region [^thomson-2025].

| Parameter | Mid-day | Night | Unit | Source |
|-----------|---------|-------|------|--------|
| Lower edge of the ionosphere | ~70 | ~85 | km | [^thomson-2025] |
| Height $H'$ | ~70.5 | 85.1 ± 0.4 | km | [^thomson-2025] [^thomson-2007] |
| Sharpness $\beta$ | ~0.43 | 0.63 ± 0.04 | km$^{-1}$ | [^thomson-2025] [^thomson-2007] |

The mid-day values are for mid-latitudes; the night values are averages over several days for
the mid-latitude D region near solar minimum [^thomson-2007].

[^thomson-2025]: N. R. Thomson, M. A. Clilverd, C. J. Rodger, "Ionospheric D Region: Characteristics Near Dawn and Dusk", Journal of Geophysical Research: Space Physics 130 (2025), e2024JA033610, https://doi.org/10.1029/2024JA033610
[^thomson-2007]: N. R. Thomson, M. A. Clilverd, W. M. McRae, "Nighttime ionospheric D-region parameters from VLF phase and amplitude", Journal of Geophysical Research 112 (2007), A07304, https://doi.org/10.1029/2007JA012271

## Navigation

- **Parent**: [../index.md](../index.md)
- **Log**: [../log.md](../log.md)