"""
Focal-plane PSF of a multilevel Fresnel zone plate via Fourier transform.

Uses a zeroth-order Hankel transform (radial Fourier transform) for a
rotationally symmetric pupil. At focus, the ideal circular aperture gives
the Airy PSF; the 4-level FZP is modeled as wavefront error relative to the
ideal wrapped focusing phase.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapezoid
from scipy.special import j0, j1


@dataclass(frozen=True)
class Optics:
    wavelength: float = 532e-9  # m
    diameter: float = 2.5 * 0.0254  # 2.5 inch -> m
    focal_length: float = 1.0  # m
    n_levels: int = 4
    n_radial: int = 16384  # samples from 0 to D/2


def zone_radii(wavelength: float, focal_length: float, n_zones: int) -> np.ndarray:
    """Outer radii of Fresnel half-wave zones: r_n = sqrt(n * lambda * f)."""
    n = np.arange(1, n_zones + 1, dtype=float)
    return np.sqrt(n * wavelength * focal_length)


def continuous_fzp_phase(r: np.ndarray, optics: Optics) -> np.ndarray:
    """Ideal wrapped FZP / thin-lens phase (infinite quantization levels)."""
    ideal = np.pi * r**2 / (optics.wavelength * optics.focal_length)
    return np.mod(ideal, 2 * np.pi)


def multilevel_fzp_phase(r: np.ndarray, optics: Optics) -> np.ndarray:
    """Quantize ideal FZP phase to n_levels steps per 2*pi wrap."""
    wrapped = continuous_fzp_phase(r, optics)
    level = np.floor(optics.n_levels * wrapped / (2 * np.pi)).astype(int)
    level = np.clip(level, 0, optics.n_levels - 1)
    return level * (2 * np.pi / optics.n_levels)


def wavefront_error(r: np.ndarray, optics: Optics) -> np.ndarray:
    """Quantization error relative to ideal wrapped FZP phase, wrapped to (-pi, pi]."""
    delta = multilevel_fzp_phase(r, optics) - continuous_fzp_phase(r, optics)
    return np.angle(np.exp(1j * delta))


def radial_pupil(r: np.ndarray, optics: Optics, *, mode: str = "fzp") -> np.ndarray:
    """
    Aberrated pupil for the z = f Hankel PSF (focusing in the transform kernel).

    mode:
      - "fzp": circular aperture with 4-level quantization aberration
      - "ideal": diffraction-limited (no aberration)
    """
    aperture = (r <= optics.diameter / 2).astype(float)
    if mode == "fzp":
        phase = wavefront_error(r, optics)
    elif mode == "ideal":
        phase = np.zeros_like(r)
    else:
        raise ValueError(f"unknown pupil mode: {mode}")
    return aperture * np.exp(1j * phase)


def full_phase_pupil(r: np.ndarray, optics: Optics, *, mode: str = "fzp") -> np.ndarray:
    """
    Full transmitted field at the FZP surface for Fresnel propagation along z.

    mode:
      - "fzp": 4-level quantized FZP phase
      - "ideal": continuous wrapped FZP phase (infinite levels)
    """
    aperture = (r <= optics.diameter / 2).astype(float)
    if mode == "fzp":
        phase = multilevel_fzp_phase(r, optics)
    elif mode == "ideal":
        phase = continuous_fzp_phase(r, optics)
    else:
        raise ValueError(f"unknown pupil mode: {mode}")
    return aperture * np.exp(1j * phase)


def focal_radial_grid(optics: Optics, *, n_points: int = 4096, span_factor: float = 12.0) -> np.ndarray:
    """Positive focal-plane radii out to span_factor * first Airy zero."""
    r0 = airy_first_zero(optics.wavelength, optics.diameter, optics.focal_length)
    return np.linspace(0, span_factor * r0, n_points)


def defocus_radial_field(
    r: np.ndarray,
    pupil: np.ndarray,
    rho: np.ndarray,
    z: float,
    optics: Optics,
) -> np.ndarray:
    """
    Field at transverse radius rho in a plane at distance z from the FZP.

    Uses thin-lens defocus consistent with the z = f Hankel PSF model:
    quadratic phase exp(i*k*r^2/2 * (1/z - 1/f)) plus WFE pupil aberration.
    """
    if z <= 0:
        raise ValueError("propagation distance z must be positive")
    k = 2 * np.pi / optics.wavelength
    defocus = np.exp(1j * k * r**2 / 2 * (1 / z - 1 / optics.focal_length))
    j0_arg = k * rho[:, None] * r[None, :] / z
    integrand = pupil[None, :] * defocus[None, :] * j0(j0_arg) * r[None, :]
    return (2 * np.pi / (1j * optics.wavelength * z)) * trapezoid(integrand, r, axis=1)


def on_axis_field_vs_z(
    r: np.ndarray, pupil: np.ndarray, z_values: np.ndarray, optics: Optics
) -> np.ndarray:
    """On-axis complex field V(0, z) for an array of axial positions."""
    k = 2 * np.pi / optics.wavelength
    fields = np.empty(z_values.size, dtype=complex)
    for i, z in enumerate(z_values):
        if z == 0:
            # Pupil plane: on-axis transmitted field at r = 0
            fields[i] = pupil[0]
            continue
        defocus = np.exp(1j * k * r**2 / 2 * (1 / z - 1 / optics.focal_length))
        integrand = pupil * defocus * r
        fields[i] = (2 * np.pi / (1j * optics.wavelength * z)) * trapezoid(integrand, r)
    return fields


def hankel_psf_field(
    r: np.ndarray, pupil: np.ndarray, rho: np.ndarray, optics: Optics
) -> np.ndarray:
    """
    Zeroth-order Hankel transform: field at focal radius rho.

    U(rho) = (2*pi / (i*lambda*f)) * int_0^R U_pupil(r) J0(2*pi*rho*r / (lambda*f)) r dr
    """
    scale = 2 * np.pi / (optics.wavelength * optics.focal_length)
    integrand = pupil[None, :] * j0(scale * rho[:, None] * r[None, :]) * r[None, :]
    return (2 * np.pi / (1j * optics.wavelength * optics.focal_length)) * trapezoid(
        integrand, r, axis=1
    )


def intensity(field: np.ndarray) -> np.ndarray:
    return np.abs(field) ** 2


def radial_profile_from_map(
    x_f: np.ndarray, intensity_map: np.ndarray, n_bins: int = 800
) -> tuple[np.ndarray, np.ndarray]:
    """Azimuthally averaged radial intensity from a 2D focal map."""
    y_f = x_f
    xf, yf = np.meshgrid(x_f, y_f, indexing="xy")
    r = np.hypot(xf, yf)
    r_max = min(abs(x_f[0]), abs(x_f[-1])) * 0.95
    bins = np.linspace(0, r_max, n_bins + 1)
    centers = 0.5 * (bins[:-1] + bins[1:])
    digitized = np.digitize(r.ravel(), bins) - 1
    valid = (digitized >= 0) & (digitized < n_bins)
    sums = np.bincount(digitized[valid], weights=intensity_map.ravel()[valid], minlength=n_bins)
    counts = np.bincount(digitized[valid], minlength=n_bins)
    profile = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    return centers, profile


def fwhm(r: np.ndarray, profile: np.ndarray) -> float:
    peak = profile.max()
    half = 0.5 * peak
    above = profile >= half
    if not np.any(above):
        return float("nan")
    idx = np.where(above)[0]
    return 2 * r[idx[-1]]


def encircled_energy(r: np.ndarray, profile: np.ndarray, radius: float) -> float:
    mask = r <= radius
    total = trapezoid(2 * np.pi * r * profile, r)
    if total <= 0:
        return float("nan")
    inside = trapezoid(2 * np.pi * r[mask] * profile[mask], r[mask])
    return inside / total


def airy_first_zero(wavelength: float, diameter: float, focal_length: float) -> float:
    return 1.22 * wavelength * focal_length / diameter


def analytical_airy_profile(
    r: np.ndarray, wavelength: float, diameter: float, focal_length: float
) -> np.ndarray:
    xi = np.pi * diameter * r / (wavelength * focal_length)
    with np.errstate(divide="ignore", invalid="ignore"):
        amp = 2 * j1(xi) / xi
    amp[xi == 0] = 1.0
    return amp**2


def psf_to_2d(
    rho: np.ndarray, profile: np.ndarray, n_pixels: int, *, r_max: float | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build the full focal-plane intensity map I(x, y) from a radial profile I(rho).

    Returns x_coords, y_coords, intensity (same units as profile).
    """
    extent = rho[-1] if r_max is None else r_max
    coords = np.linspace(-extent, extent, n_pixels)
    x, y = np.meshgrid(coords, coords, indexing="xy")
    r = np.hypot(x, y)
    img = np.interp(r, rho, profile, left=profile[0], right=0.0)
    return x, y, img


def export_focal_plane(
    x: np.ndarray,
    y: np.ndarray,
    intensity_fzp: np.ndarray,
    intensity_airy: np.ndarray,
    optics: Optics,
    *,
    out_dir: str = ".",
) -> dict[str, str]:
    """Save focal-plane intensity grids I(x, y) at z = f."""
    import os

    os.makedirs(out_dir, exist_ok=True)
    npz_path = os.path.join(out_dir, "focal_plane_intensity.npz")
    np.savez(
        npz_path,
        x_m=x,
        y_m=y,
        intensity_fzp=intensity_fzp,
        intensity_airy=intensity_airy,
        wavelength_m=optics.wavelength,
        diameter_m=optics.diameter,
        focal_length_m=optics.focal_length,
        n_levels=optics.n_levels,
        note="Intensity at focal plane z=f. x,y in meters, origin at optical axis.",
    )
    return {"npz": npz_path}


def export_axial_intensity(
    z_values: np.ndarray,
    i_fzp: np.ndarray,
    i_ideal: np.ndarray,
    plane_z: np.ndarray,
    plane_maps_fzp: np.ndarray,
    plane_maps_ideal: np.ndarray,
    plane_extent_m: float,
    optics: Optics,
    *,
    out_dir: str = ".",
) -> dict[str, str]:
    """Save on-axis I(z) and 2D I(x,y) at selected z planes."""
    import os

    os.makedirs(out_dir, exist_ok=True)
    npz_path = os.path.join(out_dir, "axial_intensity.npz")
    np.savez(
        npz_path,
        z_m=z_values,
        intensity_on_axis_fzp=i_fzp,
        intensity_on_axis_ideal=i_ideal,
        z_planes_m=plane_z,
        intensity_planes_fzp=plane_maps_fzp,
        intensity_planes_ideal=plane_maps_ideal,
        plane_extent_m=plane_extent_m,
        wavelength_m=optics.wavelength,
        diameter_m=optics.diameter,
        focal_length_m=optics.focal_length,
        n_levels=optics.n_levels,
        note="On-axis intensity I(0,0,z) and I(x,y) at z_planes_m. Distances from FZP.",
    )
    return {"npz": npz_path}


def run_axial_propagation(
    optics: Optics,
    r: np.ndarray,
    *,
    z_min_m: float = 0.0,
    z_max_m: float = 1.15,
    n_z: int = 1151,
    plane_z_factors: tuple[float, ...] = (0.25, 0.5, 1.0, 1.04, 1.08),
) -> dict:
    """Propagate along the optical axis and build plots + npz export."""
    f = optics.focal_length
    z_values = np.linspace(z_min_m, z_max_m, n_z)

    pupil_fzp = radial_pupil(r, optics, mode="fzp")
    pupil_ideal = radial_pupil(r, optics, mode="ideal")

    field_fzp = on_axis_field_vs_z(r, pupil_fzp, z_values, optics)
    field_ideal = on_axis_field_vs_z(r, pupil_ideal, z_values, optics)
    i_fzp = intensity(field_fzp)
    i_ideal = intensity(field_ideal)

    # Peak search in focal region (paraxial model diverges for z << f)
    focal_win = (z_values >= 0.5 * f) & (z_values <= z_max_m)
    z_peak_fzp = z_values[focal_win][np.argmax(i_fzp[focal_win])]
    z_peak_ideal = z_values[focal_win][np.argmax(i_ideal[focal_win])]
    norm_fzp = i_fzp[focal_win].max()
    norm_ideal = i_ideal[focal_win].max()

    r0 = airy_first_zero(optics.wavelength, optics.diameter, optics.focal_length)
    display_radius = 8 * r0
    rho = focal_radial_grid(optics, n_points=2048, span_factor=12.0)
    plane_z = np.array([factor * f for factor in plane_z_factors])
    n_planes = plane_z.size
    plane_maps_fzp = np.empty((n_planes, 512, 512))
    plane_maps_ideal = np.empty((n_planes, 512, 512))

    peak_plane_fzp = []
    peak_plane_ideal = []
    for i, z in enumerate(plane_z):
        prof_fzp = intensity(defocus_radial_field(r, pupil_fzp, rho, z, optics))
        prof_ideal = intensity(defocus_radial_field(r, pupil_ideal, rho, z, optics))
        peak_fzp = prof_fzp.max()
        peak_ideal = prof_ideal.max()
        peak_plane_fzp.append(peak_fzp)
        peak_plane_ideal.append(peak_ideal)
        _, _, plane_maps_fzp[i] = psf_to_2d(
            rho, prof_fzp / peak_fzp, 512, r_max=display_radius
        )
        _, _, plane_maps_ideal[i] = psf_to_2d(
            rho, prof_ideal / peak_ideal, 512, r_max=display_radius
        )

    export_paths = export_axial_intensity(
        z_values,
        i_fzp,
        i_ideal,
        plane_z,
        plane_maps_fzp,
        plane_maps_ideal,
        display_radius,
        optics,
    )

    extent = (
        -display_radius * 1e6,
        display_radius * 1e6,
        -display_radius * 1e6,
        display_radius * 1e6,
    )

    fig_ax, axes = plt.subplots(2, 1, figsize=(9, 7), gridspec_kw={"height_ratios": [1, 1.2]})

    axes[0].semilogy(
        z_values * 1e3,
        np.maximum(i_fzp / norm_fzp, 1e-12),
        label="4-level FZP",
        lw=1.2,
    )
    axes[0].semilogy(
        z_values * 1e3,
        np.maximum(i_ideal / norm_ideal, 1e-12),
        label="Ideal FZP",
        lw=1.2,
        alpha=0.85,
    )
    axes[0].axvline(f * 1e3, color="k", ls="--", lw=0.8, alpha=0.5, label="design f")
    axes[0].set_xlim(z_min_m * 1e3, z_max_m * 1e3)
    axes[0].set_xlabel("z from FZP (mm)")
    axes[0].set_ylabel("I(0,0,z) / I_focus")
    axes[0].set_title("On-axis intensity, 0–1150 mm (log scale)")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3, which="both")

    zoom_win = (z_values >= 0.85 * f) & (z_values <= z_max_m)
    z_zoom = z_values[zoom_win]
    axes[1].plot(z_zoom * 1e3, i_fzp[zoom_win] / norm_fzp, label="4-level FZP", lw=1.5)
    axes[1].plot(z_zoom * 1e3, i_ideal[zoom_win] / norm_ideal, label="Ideal FZP", lw=1.5, alpha=0.85)
    axes[1].axvline(f * 1e3, color="k", ls="--", lw=0.8, alpha=0.5, label="design f")
    axes[1].axvline(
        z_peak_fzp * 1e3, color="C0", ls=":", lw=1.0, alpha=0.8, label=f"FZP peak ({z_peak_fzp*1e3:.1f} mm)"
    )
    axes[1].set_xlim(0.85 * f * 1e3, z_max_m * 1e3)
    axes[1].set_xlabel("z from FZP (mm)")
    axes[1].set_ylabel("I(0,0,z) / I_focus")
    axes[1].set_title("Focus region (linear scale)")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)
    fig_ax.tight_layout()
    axial_fig_path = "axial_intensity.png"
    fig_ax.savefig(axial_fig_path, dpi=180, bbox_inches="tight")
    plt.close(fig_ax)

    fig_planes, plane_axes = plt.subplots(2, n_planes, figsize=(2.6 * n_planes, 5.5))
    if n_planes == 1:
        plane_axes = np.array([[plane_axes[0]], [plane_axes[1]]])
    for j, z in enumerate(plane_z):
        im0 = plane_axes[0, j].imshow(plane_maps_fzp[j], extent=extent, cmap="inferno", origin="lower")
        plane_axes[0, j].set_title(f"FZP\nz = {z*1e3:.0f} mm", fontsize=9)
        plane_axes[0, j].set_xlabel("x (µm)")
        if j == 0:
            plane_axes[0, j].set_ylabel("y (µm)")
        plt.colorbar(im0, ax=plane_axes[0, j], fraction=0.046)

        im1 = plane_axes[1, j].imshow(plane_maps_ideal[j], extent=extent, cmap="inferno", origin="lower")
        plane_axes[1, j].set_title(f"Ideal\nz = {z*1e3:.0f} mm", fontsize=9)
        plane_axes[1, j].set_xlabel("x (µm)")
        if j == 0:
            plane_axes[1, j].set_ylabel("y (µm)")
        plt.colorbar(im1, ax=plane_axes[1, j], fraction=0.046)

    fig_planes.suptitle("I(x, y) at multiple z planes along optical axis", y=1.02)
    fig_planes.tight_layout()
    planes_fig_path = "axial_planes.png"
    fig_planes.savefig(planes_fig_path, dpi=180, bbox_inches="tight")
    plt.close(fig_planes)

    print()
    print("Axial intensity along optical axis:")
    print(f"  data:  {export_paths['npz']}")
    print(f"         keys: z_m, intensity_on_axis_fzp/ideal, z_planes_m, intensity_planes_*")
    print(f"  plot:  {axial_fig_path}  (on-axis I(z), {z_min_m*1e3:.0f}–{z_max_m*1e3:.0f} mm)")
    print(f"         {planes_fig_path}  (2D maps at {n_planes} z planes)")
    print(f"  FZP peak on-axis: z = {z_peak_fzp*1e3:.2f} mm (design f = {f*1e3:.0f} mm)")
    print(f"  Ideal peak on-axis: z = {z_peak_ideal*1e3:.2f} mm")

    return {
        "z_values": z_values,
        "intensity_on_axis_fzp": i_fzp,
        "intensity_on_axis_ideal": i_ideal,
        "z_peak_fzp": z_peak_fzp,
        "z_peak_ideal": z_peak_ideal,
        "z_planes": plane_z,
        "axial_figure": axial_fig_path,
        "planes_figure": planes_fig_path,
        "axial_data": export_paths["npz"],
    }


def run_simulation(optics: Optics, *, show: bool = True) -> dict:
    radius = optics.diameter / 2
    r = np.linspace(0, radius, optics.n_radial)
    rho = focal_radial_grid(optics)

    fzp_pupil = radial_pupil(r, optics, mode="fzp")
    ideal_pupil = radial_pupil(r, optics, mode="ideal")

    psf_fzp = intensity(hankel_psf_field(r, fzp_pupil, rho, optics))
    psf_ideal = intensity(hankel_psf_field(r, ideal_pupil, rho, optics))

    peak_fzp = psf_fzp.max()
    peak_ideal = psf_ideal.max()
    strehl = peak_fzp / peak_ideal

    prof_fzp = psf_fzp / peak_fzp
    prof_ideal = psf_ideal / peak_ideal
    prof_airy = analytical_airy_profile(rho, optics.wavelength, optics.diameter, optics.focal_length)

    fwhm_fzp = fwhm(rho, prof_fzp)
    fwhm_ideal = fwhm(rho, prof_ideal)
    fwhm_airy = fwhm(rho, prof_airy)
    r0 = airy_first_zero(optics.wavelength, optics.diameter, optics.focal_length)
    ee_fzp = encircled_energy(rho, prof_fzp, r0)
    ee_ideal = encircled_energy(rho, prof_ideal, r0)
    ee_airy = encircled_energy(rho, prof_airy, r0)

    n_zones = int(np.floor(radius**2 / (optics.wavelength * optics.focal_length)))
    zone_outer = zone_radii(optics.wavelength, optics.focal_length, min(n_zones, 8))

    wfe_rad = wavefront_error(r, optics)
    aperture_mask = r <= radius
    max_wfe = np.max(np.abs(wfe_rad[aperture_mask])) * optics.wavelength / (2 * np.pi)
    rms_wfe = (
        np.sqrt(
            trapezoid(2 * np.pi * r[aperture_mask] * wfe_rad[aperture_mask] ** 2, r[aperture_mask])
            / trapezoid(2 * np.pi * r[aperture_mask], r[aperture_mask])
        )
        * optics.wavelength
        / (2 * np.pi)
    )

    display_radius = 8 * r0
    plane_radius = rho[-1]

    # Full focal-plane intensity I(x, y) at z = f (1024 x 1024 grid, meters)
    x_plane, y_plane, img_fzp_full = psf_to_2d(
        rho, psf_fzp / peak_fzp, 1024, r_max=plane_radius
    )
    _, _, img_airy_full = psf_to_2d(rho, psf_ideal / peak_ideal, 1024, r_max=plane_radius)
    export_paths = export_focal_plane(
        x_plane, y_plane, img_fzp_full * peak_fzp, img_airy_full * peak_ideal, optics, out_dir="."
    )

    # Cropped views for the summary figure
    _, _, img_fzp = psf_to_2d(rho, prof_fzp, 512, r_max=display_radius)
    _, _, img_ideal = psf_to_2d(rho, prof_ideal, 512, r_max=display_radius)
    extent = (
        -display_radius * 1e6,
        display_radius * 1e6,
        -display_radius * 1e6,
        display_radius * 1e6,
    )
    extent_full = (
        -plane_radius * 1e6,
        plane_radius * 1e6,
        -plane_radius * 1e6,
        plane_radius * 1e6,
    )

    fig_plane, ax_plane = plt.subplots(1, 2, figsize=(12, 5.5))
    im_fzp = ax_plane[0].imshow(img_fzp_full, extent=extent_full, cmap="inferno", origin="lower")
    ax_plane[0].set_title(f"Focal plane I(x,y) — 4-level FZP\n±{plane_radius*1e6:.0f} µm, z = f")
    ax_plane[0].set_xlabel("x (µm)")
    ax_plane[0].set_ylabel("y (µm)")
    plt.colorbar(im_fzp, ax=ax_plane[0], fraction=0.046, label="I / I_max")

    im_airy = ax_plane[1].imshow(img_airy_full, extent=extent_full, cmap="inferno", origin="lower")
    ax_plane[1].set_title(f"Focal plane I(x,y) — Airy reference\n±{plane_radius*1e6:.0f} µm, z = f")
    ax_plane[1].set_xlabel("x (µm)")
    ax_plane[1].set_ylabel("y (µm)")
    plt.colorbar(im_airy, ax=ax_plane[1], fraction=0.046, label="I / I_max")
    fig_plane.suptitle("Intensity throughout the focal plane", y=1.02)
    fig_plane.tight_layout()
    plane_fig_path = "focal_plane_intensity.png"
    fig_plane.savefig(plane_fig_path, dpi=180, bbox_inches="tight")
    plt.close(fig_plane)

    fig, axes = plt.subplots(2, 2, figsize=(11, 10))

    im0 = axes[0, 0].imshow(img_fzp, extent=extent, cmap="inferno", origin="lower")
    axes[0, 0].set_title("4-level FZP PSF (normalized)")
    axes[0, 0].set_xlabel("x (µm)")
    axes[0, 0].set_ylabel("y (µm)")
    plt.colorbar(im0, ax=axes[0, 0], fraction=0.046, label="I / I_max")

    im1 = axes[0, 1].imshow(img_ideal, extent=extent, cmap="inferno", origin="lower")
    axes[0, 1].set_title("Diffraction-limited Airy PSF (normalized)")
    axes[0, 1].set_xlabel("x (µm)")
    axes[0, 1].set_ylabel("y (µm)")
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, label="I / I_max")

    rho_um = rho * 1e6
    axes[1, 0].plot(rho_um, prof_fzp, label="4-level FZP", lw=1.5)
    axes[1, 0].plot(rho_um, prof_ideal, label="Airy (Hankel)", lw=1.5, alpha=0.8)
    axes[1, 0].plot(rho_um, prof_airy, label="Airy (analytic)", lw=1.2, ls="--", alpha=0.9)
    axes[1, 0].axvline(r0 * 1e6, color="k", ls="--", lw=0.8, alpha=0.5, label="1st Airy zero")
    axes[1, 0].set_xlim(0, display_radius * 1e6)
    axes[1, 0].set_xlabel("radius (µm)")
    axes[1, 0].set_ylabel("I / I_max")
    axes[1, 0].set_title("Radial intensity profiles")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    phase = multilevel_fzp_phase(r, optics)
    wfe = wavefront_error(r, optics)
    axes[1, 1].plot(r * 1e3, phase, lw=0.8, label="quantized phase")
    ax2 = axes[1, 1].twinx()
    ax2.plot(r * 1e3, wfe, color="tab:red", lw=0.8, alpha=0.8, label="wavefront error")
    axes[1, 1].set_xlabel("radius (mm)")
    axes[1, 1].set_ylabel("phase (rad)")
    ax2.set_ylabel("WFE (rad)", color="tab:red")
    axes[1, 1].set_title("Pupil phase vs radius")
    axes[1, 1].grid(True, alpha=0.3)

    metrics_text = (
        f"λ = {optics.wavelength * 1e9:.0f} nm, D = {optics.diameter * 1e3:.2f} mm, "
        f"f = {optics.focal_length:.2f} m\n"
        f"Zones within aperture ≈ {n_zones}, phase levels = {optics.n_levels}\n"
        f"Peak WFE ≈ {max_wfe * 1e9:.1f} nm, RMS WFE ≈ {rms_wfe * 1e9:.1f} nm, Strehl = {strehl:.4f}\n"
        f"FWHM: FZP {fwhm_fzp * 1e6:.2f} µm, Airy {fwhm_airy * 1e6:.2f} µm\n"
        f"EE within 1st Airy zero ({r0 * 1e6:.2f} µm): "
        f"FZP {ee_fzp * 100:.1f}%, Airy {ee_airy * 100:.1f}%"
    )
    fig.suptitle("Fresnel zone plate focal-plane PSF (Hankel / Fourier model)", y=0.98)
    fig.text(0.5, 0.01, metrics_text, ha="center", fontsize=10, family="monospace")
    fig.tight_layout(rect=[0, 0.05, 1, 0.96])

    out_path = "fzp_psf_results.png"
    fig.savefig(out_path, dpi=180)
    if show:
        plt.show()
    else:
        plt.close(fig)

    print(metrics_text)
    print(f"First zone radii (mm): {zone_outer * 1e3}")
    print()
    print("Focal-plane intensity I(x, y) at z = f:")
    print(f"  data:  {export_paths['npz']}")
    print(f"         keys: x_m, y_m, intensity_fzp, intensity_airy (meters, W/m^2 rel.)")
    print(f"  plot:  {plane_fig_path}  (±{plane_radius*1e6:.0f} µm field)")

    axial = run_axial_propagation(optics, r)

    return {
        "strehl": strehl,
        "fwhm_fzp": fwhm_fzp,
        "fwhm_airy": fwhm_airy,
        "ee_fzp": ee_fzp,
        "ee_airy": ee_airy,
        "n_zones": n_zones,
        "first_airy_zero": r0,
        "max_wfe_nm": max_wfe * 1e9,
        "rms_wfe_nm": rms_wfe * 1e9,
        "figure_path": out_path,
        "focal_plane_figure": plane_fig_path,
        "focal_plane_data": export_paths["npz"],
        "x_m": x_plane,
        "y_m": y_plane,
        "intensity_fzp": psf_fzp,
        "intensity_airy": psf_ideal,
        **axial,
    }


def phase_level_index(r: np.ndarray, optics: Optics) -> np.ndarray:
    """Integer phase level 0 … n_levels-1 at each radius."""
    wrapped = continuous_fzp_phase(r, optics)
    level = np.floor(optics.n_levels * wrapped / (2 * np.pi)).astype(int)
    return np.clip(level, 0, optics.n_levels - 1)


def etch_depth_from_phase(phase_rad: np.ndarray, wavelength: float, n_material: float) -> np.ndarray:
    """Physical etch depth in phase-only material: h = phi * lambda / (2*pi*(n-1))."""
    return phase_rad * wavelength / (2 * np.pi * (n_material - 1))


def plot_fzp_structure(
    optics: Optics,
    *,
    n_material: float = 1.46,
    n_pixels: int = 1024,
    out_path: str = "fzp_structure.png",
) -> str:
    """
    Visualize the actual 4-level FZP surface: top view, cross-section, zone radii.
    """
    radius = optics.diameter / 2
    span = optics.diameter * 1.05
    coords = np.linspace(-span / 2, span / 2, n_pixels)
    x, y = np.meshgrid(coords, coords, indexing="xy")
    r = np.hypot(x, y)
    aperture = r <= radius

    levels = phase_level_index(r, optics)
    phase = multilevel_fzp_phase(r, optics)
    depth = etch_depth_from_phase(phase, optics.wavelength, n_material)

    levels_plot = np.where(aperture, levels, np.nan)
    depth_plot = np.where(aperture, depth * 1e6, np.nan)  # µm

    n_zones = int(np.floor(radius**2 / (optics.wavelength * optics.focal_length)))
    zone_bounds = zone_radii(optics.wavelength, optics.focal_length, n_zones)

    r_line = np.linspace(0, radius, 8192)
    phase_line = multilevel_fzp_phase(r_line, optics)
    depth_line = etch_depth_from_phase(phase_line, optics.wavelength, n_material)
    level_line = phase_level_index(r_line, optics)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))

    im0 = axes[0].imshow(
        levels_plot,
        extent=[coords[0] * 1e3, coords[-1] * 1e3, coords[0] * 1e3, coords[-1] * 1e3],
        cmap="viridis",
        origin="lower",
        vmin=0,
        vmax=optics.n_levels - 1,
        interpolation="nearest",
    )
    axes[0].set_title("Top view — 4 phase levels")
    axes[0].set_xlabel("x (mm)")
    axes[0].set_ylabel("y (mm)")
    axes[0].set_aspect("equal")
    c0 = plt.colorbar(im0, ax=axes[0], fraction=0.046)
    c0.set_label("level (0–3)")

    im1 = axes[1].imshow(
        depth_plot,
        extent=[coords[0] * 1e3, coords[-1] * 1e3, coords[0] * 1e3, coords[-1] * 1e3],
        cmap="terrain",
        origin="lower",
        interpolation="nearest",
    )
    axes[1].set_title(f"Etch depth in fused silica (n={n_material})")
    axes[1].set_xlabel("x (mm)")
    axes[1].set_ylabel("y (mm)")
    axes[1].set_aspect("equal")
    c1 = plt.colorbar(im1, ax=axes[1], fraction=0.046)
    c1.set_label("depth (µm)")

    axes[2].plot(r_line * 1e3, depth_line * 1e6, lw=0.6, color="C0")
    axes[2].set_xlabel("radius (mm)")
    axes[2].set_ylabel("etch depth (µm)")
    axes[2].set_title("Radial cross-section")
    axes[2].set_xlim(0, radius * 1e3)
    axes[2].grid(True, alpha=0.3)
    for zb in zone_bounds[:: max(1, len(zone_bounds) // 12)]:
        axes[2].axvline(zb * 1e3, color="k", lw=0.3, alpha=0.25)
    step_depth = etch_depth_from_phase(
        np.array([2 * np.pi / optics.n_levels]), optics.wavelength, n_material
    )[0]
    axes[2].axhline(step_depth * 1e6, color="C1", ls="--", lw=1, alpha=0.8,
                    label=f"level step ≈ {step_depth*1e6:.2f} µm")
    axes[2].legend(fontsize=8)

    fig.suptitle(
        f"FZP structure: D={optics.diameter*1e3:.1f} mm, f={optics.focal_length:.2f} m, "
        f"λ={optics.wavelength*1e9:.0f} nm, {n_zones} zones, {optics.n_levels} levels",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"Lens structure plot: {out_path}")
    print(f"  Phase levels: 0, π/2, π, 3π/2  →  4 discrete etch steps")
    print(f"  Step height (fused silica): ≈ {step_depth*1e9:.0f} nm")
    print(f"  First zone outer radii (mm): {zone_bounds[:5]*1e3}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate FZP focal-plane PSF via Hankel transform.")
    parser.add_argument("--radial", type=int, default=16384, help="Radial pupil samples.")
    parser.add_argument("--structure", action="store_true", help="Plot FZP lens structure only.")
    parser.add_argument("--no-show", action="store_true", help="Save figure only.")
    args = parser.parse_args()

    optics = Optics(n_radial=args.radial)
    if args.structure:
        plot_fzp_structure(optics)
        return
    run_simulation(optics, show=not args.no_show)


if __name__ == "__main__":
    main()
