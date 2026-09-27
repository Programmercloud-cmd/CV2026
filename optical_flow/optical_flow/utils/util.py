import numpy as np

def computeBilinerWeights(q):

    # Fractional coordinates weight the four surrounding pixels in row order.
    a, b = np.asarray(q) - np.floor(q)
    return np.array([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b])

def computeGaussianWeights(winsize, sigma):

    width, height = winsize
    # Normalize offsets by window dimensions, as specified in the exercise.
    x = (np.arange(width) - (width - 1) / 2) / width
    y = (np.arange(height) - (height - 1) / 2) / height
    return np.exp(-(x[None, :]**2 + y[:, None]**2) / (2 * sigma**2))

def invertMatrix2x2(A):

    a, b, c, d = np.asarray(A, dtype=float).ravel()
    determinant = a * d - b * c
    if abs(determinant) <= np.finfo(float).eps:
        raise np.linalg.LinAlgError("Singular 2x2 matrix")
    # The adjugate divided by the determinant is the explicit 2x2 inverse.
    return np.array([[d, -b], [-c, a]]) / determinant
