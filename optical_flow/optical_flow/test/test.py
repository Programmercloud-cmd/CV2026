import sys
sys.path.append(".")
import pytest
import numpy as np

from utils.util import computeBilinerWeights, computeGaussianWeights, invertMatrix2x2

epsilon = 1e-6


def test_bilinear_weights():

    p = np.array([0.125, 0.82656])
    weights = np.array([0.15176, 0.02168, 0.72324, 0.10332])

    err = computeBilinerWeights(p) - weights
    e = np.linalg.norm(err)

    assert e < epsilon


def test_gaussian_weights():
    kernel = np.array(
        [[0.1690133273455962, 0.3291930023422986, 0.4111123050281957, 0.3291930023422986, 0.1690133273455962],
        [0.3291930023422986, 0.6411803997536073, 0.8007374099875735, 0.6411803997536073, 0.3291930023422986],
        [0.4111123050281957, 0.8007374099875735, 1, 0.8007374099875735, 0.4111123050281957],
        [0.3291930023422986, 0.6411803997536073, 0.8007374099875735, 0.6411803997536073, 0.3291930023422986],
        [0.1690133273455962, 0.3291930023422986, 0.4111123050281957, 0.3291930023422986, 0.1690133273455962]])

    res = computeGaussianWeights((5, 5), 0.3)
    err = res - kernel
    e = np.linalg.norm(err)
    assert e < epsilon


def test_matrix_inversion():
    A = np.array([[12, 4], [4, 8]])
    Ainv = np.array([[0.1, -0.05], [-0.05, 0.15]])
    err = invertMatrix2x2(A) - Ainv
    e = np.linalg.norm(err)
    assert e < 1e-10


def test_tracking_subpixel_translation():
    import cv2
    from utils.opticalFlowLK import OpticalFlowLK

    # A known fractional translation checks the full iterative solver and interpolation.
    rng = np.random.default_rng(42)
    previous = cv2.GaussianBlur(rng.integers(0, 256, (100, 120), dtype=np.uint8), (5, 5), 1)
    current = cv2.warpAffine(previous, np.float32([[1, 0, 1.25], [0, 1, -0.75]]), (120, 100))
    points = np.float32([[35.25, 35.25], [65.5, 55.5], [85, 75]])
    original = points.copy()
    tracked, status = OpticalFlowLK((15, 15), 0.001, 30).compute(previous, current, points)
    assert status.all()
    np.testing.assert_allclose(tracked - points, np.tile([1.25, -0.75], (3, 1)), atol=0.15)
    np.testing.assert_array_equal(points, original)


def test_untrackable_points():
    from utils.opticalFlowLK import OpticalFlowLK

    # A flat patch has a singular system, and a border patch lacks sampling neighbors.
    image = np.zeros((60, 60), dtype=np.uint8)
    points = np.float32([[30, 30], [0, 0]])
    tracked, status = OpticalFlowLK((15, 15), 0.03, 20).compute(image, image, points)
    assert not status.any()
    np.testing.assert_array_equal(tracked, points)
