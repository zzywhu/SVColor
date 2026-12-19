"""Native-pixel layouts for camera comparisons and detail crops."""
import cv2
import numpy as np


def panel(frame, images, names):
    if len(images) != len(names) or not images:
        raise ValueError("Expected one caption per panel image")
    cells = []
    for image, name in zip(images, names):
        if image is None or image.shape != images[0].shape:
            raise ValueError("Panel inputs must share native dimensions")
        cell = cv2.copyMakeBorder(image, 31, 4, 0, 4, cv2.BORDER_CONSTANT, value=(24, 24, 24))
        cv2.putText(cell, f'{frame:03d} | {name}', (8, 21), cv2.FONT_HERSHEY_SIMPLEX,
                    .53, (243, 243, 243), 1, cv2.LINE_AA)
        cells.append(cell)
    return np.hstack(cells)
