from __future__ import annotations

import numpy as np


def centered_fft2(field: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(field)))


def centered_ifft2(field: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(field)))


def zero_pad(field: np.ndarray, pad_factor: int = 2) -> np.ndarray:
    if pad_factor < 1:
        raise ValueError("pad_factor must be at least 1.")
    if pad_factor == 1:
        return field
    ny, nx = field.shape
    target_shape = (ny * pad_factor, nx * pad_factor)
    padded = np.zeros(target_shape, dtype=field.dtype)
    start_y = (target_shape[0] - ny) // 2
    start_x = (target_shape[1] - nx) // 2
    padded[start_y : start_y + ny, start_x : start_x + nx] = field
    return padded


def crop_center(field: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    ny, nx = shape
    start_y = (field.shape[0] - ny) // 2
    start_x = (field.shape[1] - nx) // 2
    return field[start_y : start_y + ny, start_x : start_x + nx]


def spectral_guard(
    frequencies_x: np.ndarray,
    frequencies_y: np.ndarray,
    span_x: float,
    span_y: float,
    distance_m: float,
    wavelength_m: float,
) -> np.ndarray:
    """Rectangular on-axis spectral guard for the padded frequency grid."""
    distance = abs(distance_m)
    du = 1.0 / span_x
    dv = 1.0 / span_y

    u_limit = (distance**2 / (0.5 / du) ** 2 + 1.0) ** (-0.5) / wavelength_m
    v_limit = (distance**2 / (0.5 / dv) ** 2 + 1.0) ** (-0.5) / wavelength_m

    fx_max = u_limit
    fy_max = v_limit
    return (np.abs(frequencies_x) <= fx_max) & (np.abs(frequencies_y) <= fy_max)


def transfer_function(
    shape: tuple[int, int],
    wavelength_m: float,
    pixel_pitch_m: float,
    distance_m: float,
    direction: str,
    use_spectral_guard: bool = True,
) -> np.ndarray:
    if direction not in {"forward", "backward"}:
        raise ValueError("direction must be 'forward' or 'backward'.")
    ny, nx = shape
    k = 2.0 * np.pi / wavelength_m
    fx = np.fft.fftshift(np.fft.fftfreq(nx, d=pixel_pitch_m))
    fy = np.fft.fftshift(np.fft.fftfreq(ny, d=pixel_pitch_m))
    fxx, fyy = np.meshgrid(fx, fy)
    fsq = fxx**2 + fyy**2

    propagating = fsq <= (1.0 / wavelength_m**2)
    root = np.zeros_like(fsq, dtype=np.float64)
    root[propagating] = np.sqrt(1.0 - (wavelength_m**2) * fsq[propagating])

    sign = 1.0 if direction == "forward" else -1.0
    h = np.zeros(shape, dtype=np.complex128)
    h[propagating] = np.exp(1j * sign * k * distance_m * root[propagating])

    if np.any(~propagating):
        decay = np.sqrt((wavelength_m**2) * fsq[~propagating] - 1.0)
        h[~propagating] = np.exp(-k * abs(distance_m) * decay)

    if use_spectral_guard:
        mask = spectral_guard(
            frequencies_x=fxx,
            frequencies_y=fyy,
            span_x=nx * pixel_pitch_m,
            span_y=ny * pixel_pitch_m,
            distance_m=distance_m,
            wavelength_m=wavelength_m,
        )
        h = h * mask
    return h


def propagate_asm(
    field: np.ndarray,
    wavelength_m: float,
    pixel_pitch_m: float,
    distance_m: float,
    direction: str = "forward",
    use_spectral_guard: bool = True,
    pad_factor: int = 1,
    crop_output: bool = True,
) -> np.ndarray:
    """Propagate a field with ASM on the current grid or a padded observation window."""
    padded = zero_pad(field, pad_factor=pad_factor)
    h = transfer_function(
        shape=padded.shape,
        wavelength_m=wavelength_m,
        pixel_pitch_m=pixel_pitch_m,
        distance_m=distance_m,
        direction=direction,
        use_spectral_guard=use_spectral_guard,
    )
    propagated = centered_ifft2(centered_fft2(padded) * h)
    if crop_output:
        return crop_center(propagated, field.shape)
    return propagated


def field_to_intensity(field: np.ndarray) -> np.ndarray:
    return np.abs(field) ** 2


def field_to_phase(field: np.ndarray) -> np.ndarray:
    return np.angle(field)
