import cv2
import numpy as np
from typing import Tuple

# cv.Sobel(	src, ddepth, dx, dy[, dst[, ksize[, scale[, delta[, borderType]]]]]	) ->	dst
# cv.GaussianBlur(	src, ksize, sigmaX[, dst[, sigmaY[, borderType[, hint]]]]	) ->	dst

def compute_harris_response(I: np.array, k: float = 0.06) -> Tuple[np.array]:
    """Determines the Harris Response of an Image.

    Args:
        I: A Gray-level image in float32 format.
        k: A constant changing the trace to determinant ratio.

    Returns:
        A tuple with float images containing the Harris response (R) and other intermediary images. Specifically
        (R, A, B, C, Idx, Idy).
    """
    assert I.dtype == np.float32

    # Step 1: Compute Idx and Idy with cv2.Sobel
    Idx = cv2.Sobel(I, ddepth=-1, dx = 1, dy=0, ksize=3)
    Idy = cv2.Sobel(I, ddepth=-1, dx = 0, dy=1, ksize=3)

    # Step 2: Ixx Iyy Ixy from Idx and Idy
    Ixx = Idx**2
    Iyy = Idy**2
    Ixy = Idx*Idy

    # Step 3: compute A, B, C from Ixx, Iyy, Ixy with cv2.GaussianBlur
    # Use sdev = 1 and kernelSize = (3, 3) in cv2.GaussianBlur

    A = cv2.GaussianBlur(src=Ixx, ksize=(3,3), sigmaX=1, sigmaY=1)
    B = cv2.GaussianBlur(src=Iyy, ksize=(3,3), sigmaX=1, sigmaY=1)
    C = cv2.GaussianBlur(src=Ixy, ksize=(3,3), sigmaX=1, sigmaY=1)

    # Step 4: Compute the harris response with the determinant and the trace of T

    # Each pixel has its own 2x2 tensor; evaluate its determinant and trace elementwise.
    R = A * B - C**2 - k * (A + B)**2

    return (R, A, B, C, Idx, Idy)


def detect_corners(R: np.array, threshold: float = 0.1) -> Tuple[np.array, np.array]:
    """Computes key-points from a Harris response image.

    Key points are all points where the harris response is significant and greater than its neighbors.

    Args:
        R: A float image with the harris response
        threshold: A float determining which Harris response values are significant.

    Returns:
        A tuple of two 1D integer arrays containing the x and y coordinates of key-points in the image.
    """
    # Missing border neighbors cannot suppress a corner.
    padded = np.pad(R, 1, mode="constant", constant_values=-np.inf)
    h, w = R.shape
    neighbors = [padded[y:y + h, x:x + w] for y in range(3) for x in range(3) if (y, x) != (1, 1)]
    greatest_neighbor = np.maximum.reduce(neighbors)
    # Require a significant response and a strict maximum over the eight neighbors.
    y, x = np.nonzero((R > threshold) & (R > greatest_neighbor))
    return x, y


def detect_edges(R: np.array, edge_threshold: float = -0.01) -> np.array:
    """Computes a boolean image where edge pixels are set to True.

    Edges are significant pixels of the harris response that are a local minimum along the x or y axis.

    Args:
        R: a float image with the harris response.
        edge_threshold: A constant determining which response pixels are significant

    Returns:
        A boolean image with edge pixels set to True.
    """
    # Positive infinity leaves border pixels comparable to their existing neighbors.
    padded = np.pad(R, 1, mode="constant", constant_values=np.inf)
    x_min = np.minimum(padded[1:-1, :-2], padded[1:-1, 2:])
    y_min = np.minimum(padded[:-2, 1:-1], padded[2:, 1:-1])
    # Edges have a negative response and are local minima along at least one axis.
    return (R <= edge_threshold) & ((R < x_min) | (R < y_min))
