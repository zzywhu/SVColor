"""Gaussian RGB targets for one native SVRaster ray per pyramid observation."""
import cv2
import numpy as np


def scale_intrinsics(k, native_size, size):
    """Match the half-pixel convention of cv2.resize, including rounded sizes."""
    sx, sy = np.asarray(size, float) / np.asarray(native_size, float)
    return np.array([[sx, 0, .5 * (sx - 1)], [0, sy, .5 * (sy - 1)], [0, 0, 1]]) @ k


def native_centres(pixels, native_size, size):
    """Nearest native pixel for each pyramid pixel centre, for audit tile exclusion."""
    return np.floor((pixels + .5) * (np.asarray(native_size) / size)).astype(np.int64)


def blur_sigma(level, multiplier=1.):
    """Gaussian scale in original pixels for a 2**level footprint."""
    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("Blur multiplier must be positive and finite")
    return .5 * multiplier * np.sqrt(4.**level - 1.)


def blur_native(image, sigma):
    if not sigma:
        return image
    return cv2.GaussianBlur(image, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101)


def resize_target(image, size):
    sx, sy = .5 * np.sqrt((np.array(image.shape[:2][::-1]) / size)**2 - 1.)
    blur = cv2.GaussianBlur(image, (0, 0), sigmaX=sx, sigmaY=sy, borderType=cv2.BORDER_REFLECT_101)
    return cv2.resize(blur, size, interpolation=cv2.INTER_LINEAR)


def display_target(image, size, sigma_px=0.):
    """Unmasked BGR target for visualization at the current training scale."""
    if tuple(size) != image.shape[:2][::-1]:
        return resize_target(image.astype(np.float32), size)
    return blur_native(image.astype(np.float32), sigma_px) if sigma_px else image


def pyramid_level(meta, k, images, train, level, *, max_level=2, native_blur=False,
                  blur_multiplier=1.):
    if level == 0:
        return meta, k, images
    w, h = meta["image_size"]
    factor = 2 ** min(level, max_level)
    size = ((w + factor - 1) // factor, (h + factor - 1) // factor)
    if not native_blur and min(size) <= 4:
        raise ValueError("Pyramid image too small for two-pixel sampling margin")
    sigma = blur_sigma(min(level, max_level), blur_multiplier)

    def reduce(x):
        if native_blur:
            return blur_native(x, sigma)
        return resize_target(x, size)

    # Mask before filtering, so native audit RGB cannot leak into training.
    # The native 8x8 checkerboard repeats every eight frame indices.
    tiles = np.arange(w)[None, :]//8 + 3*(np.arange(h)[:, None]//8)
    masks = {}
    targets = []
    for index, image in zip(train, images):
        phase = int(index) % 8
        if phase not in masks:
            mask = ((tiles + phase) % 8 != 0).astype(np.float32)
            masks[phase] = mask[:, :, None], np.maximum(reduce(mask), 1.e-8)[:, :, None]
        mask, weight = masks[phase]
        targets.append(reduce(image * mask) / weight)
    if native_blur:
        return meta, k, targets
    intrinsics = scale_intrinsics(k, (w, h), size)
    return dict(meta, image_size=size, native_audit_size=(w, h),
                intrinsics=intrinsics.tolist()), intrinsics, targets
