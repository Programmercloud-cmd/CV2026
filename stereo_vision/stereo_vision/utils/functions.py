import cv2
import sys
import numpy as np
import scipy.ndimage
import scipy.signal
import scipy.spatial as spatial
from typing import Tuple, Dict, List

# These are type hints, they mostly make the code readable and testable
t_img = np.array
t_disparity = np.array
t_points = np.array
t_descriptors = np.array


def extract_features(img: t_img, num_features: int = 500) -> Tuple[t_points, t_descriptors]:
    """Extract keypoints and their descriptors.
    The OpenCV implementation of ORB is used as a backend.
    https://en.wikipedia.org/wiki/Oriented_FAST_and_rotated_BRIEF
    fast robust local feature detector, It is based on the FAST keypoint detector and a modified version of the visual descriptor BRIEF (Binary Robust Independent Elementary Features).
    Its aim is to provide a fast and efficient alternative to SIFT.

    Args:
        img: a numpy array of [H x Wx 3] size with byte values.
        num_features: an integer signifying how many points we desire.

    Returns:
        A tuple containing a numpy array of [N x 2] and numpy array of [N x 32]
    """
    
    # Reuse the ORB extraction from the panorama exercise.
    orb = cv2.ORB_create(num_features)
    keypoints, descriptors = orb.detectAndCompute(img, None)
    points = np.array([kp.pt for kp in keypoints], dtype=np.float32).reshape(-1, 2)
    if descriptors is None:
        descriptors = np.empty((0, 32), dtype=np.uint8)
    return points, descriptors


def filter_and_align_descriptors(f1: Tuple[t_points, t_descriptors], f2: Tuple[t_points, t_descriptors],
                                 similarity_threshold=.7, similarity_metric='hamming') -> Tuple[t_points, t_points]:
    """Aligns pairs of keypoints from two images.
    Aligns keypoints from two images based on descriptor similarity.
    If K points have been detected in image1 and J points have been detected in image2, the result will be to sets of N
    points representing points with similar descriptors; where N <= J and K <=points.

    Args:
        f1: A tuple of two numpy arrays with the first array having dimensions [N x 2] and the second one [N x M]. M
            representing the dimensionality of the point features. In the case of ORB features, M is 32.
        f2: A tuple of two numpy arrays with the first array having dimensions [J x 2] and the second one [J x M]. M
            representing the dimensionality of the point features. In the case of ORB features, M is 32.
        similarity_threshold: The ratio the distance of most similar descriptor in image2 to the distance of the second
            most similar ratio.
        similarity_metric: A string with the name of the metric by which distances are calculated. It must be compatible
            with the ones that are defined for scipy.spatial.distance.cdist.

    Returns:
        A tuple of numpy arrays both sized [ N x 2]representing the similar point locations.

    """
    if len(f1[0]) == 0 or len(f2[0]) < 2:
        return f1[0][:0], f2[0][:0]
    # Keep a match only when its nearest descriptor is clearly better than the second.
    distances = spatial.distance.cdist(f1[1], f2[1], metric=similarity_metric)
    nearest = np.argsort(distances, axis=1)[:, :2]
    rows = np.arange(len(f1[0]))
    keep = distances[rows, nearest[:, 0]] < similarity_threshold * distances[rows, nearest[:, 1]]
    return f1[0][keep], f2[0][nearest[keep, 0]]

def get_max_translation(src: t_img, dst: t_img, well_aligned_thr=.1) -> int:
    """finds the maximum translation/shift between two images

    Args:
        src: one image taken from a camera, numpy array of shape [H x W x 3]
        dst: another image with camera only translate, numpy array of shape [H x W x 3]
        well_aligned_thr: a float representing the maximum y wise distance between valid matching points.

    Returns:
        an integer value representing the maximum translation of the camera from src to dst image
    """

    p1, p2 = filter_and_align_descriptors(extract_features(src), extract_features(dst))
    # Rectified stereo correspondences should lie on the same image row.
    aligned = np.abs(p1[:, 1] - p2[:, 1]) < well_aligned_thr
    shifts = np.abs(p1[aligned, 0] - p2[aligned, 0])
    if len(shifts) == 0:
        raise ValueError("No horizontally aligned feature matches")
    return int(np.rint(shifts.max()))


def render_disparity_hypothesis(src: t_img, dst: t_img, offset: int, pad_size: int) -> t_disparity:
    """Calculates the agreement between the shifted src image and the dst image.

    Args:
        src: one image taken from a camera, numpy array of shape [H x W x 3]
        dst: another image with camera only translate, numpy array of shape [H x W x 3]
        offset: an integer value by which the image is shifted
        pad_size: an integer value to pad the images for computation

    Returns:
        a numpy array of shape [H x W] containing the euclidean distance between RGB values of the shifted src and dst
        images.
    """

    # Shift src left by offset; retain a right margin for all disparity hypotheses.
    src_pad = np.pad(src.astype(float), ((0, 0), (0, pad_size), (0, 0)))
    dst_pad = np.pad(dst.astype(float), ((0, 0), (0, pad_size), (0, 0)))
    shifted = np.zeros_like(src_pad)
    shifted[:, :src_pad.shape[1] - offset] = src_pad[:, offset:]
    # Convert to float before subtraction to avoid unsigned byte wraparound.
    return np.linalg.norm(shifted - dst_pad, axis=2)

def disparity_map(src: t_img, dst: t_img, offset: int, pad_size: int, sigma_x: int, sigma_z: int,
                  median_filter_size: int) -> t_disparity:
    """calculates the best/minimum disparity map for a given pair of images

    Args:
        src: one image taken from a camera, numpy array of shape [H x W x 3]
        dst: another image with camera only translate, numpy array of shape [H x W x 3]
        offset: an integer value by which the image is shifted
        pad_size: an integer value to pad the images for computation
        sigma_x: an integer value for standard deviation in x-direction for gaussian filter
        sigma_z: an integer value for standard deviation in z-direction for gaussian filter
        median_filter_size: an integer value representing the window size for applying median filter

    Returns:
        a numpy array of shape [H x W] containing the minimum/best disparity values for a pair of images
    """

    # The final axis enumerates candidate disparities, including zero and the upper bound.
    costs = np.stack([render_disparity_hypothesis(src, dst, d, pad_size)
                      for d in range(offset + 1)], axis=2)
    # Smooth along horizontal position and disparity, leaving image rows independent.
    costs = scipy.ndimage.gaussian_filter(costs, sigma=(0, sigma_x, sigma_z))
    disparities = np.argmin(costs, axis=2)
    return scipy.ndimage.median_filter(disparities, size=median_filter_size)


def bilinear_grid_sample(img: t_img, x_array: t_img, y_array: t_img) -> t_img:
    """Sample an image according to a sampling vector field.

    Args:
        img: one image, numpy array of shape [H x W x 3]
        x_array: a numpy array of [H' x W'] representing the x coordinates src x-direction
        y_array: a numpy array of [H' x W'] representing interpolation in y-direction

    Returns:
        An image of size [H' x W'] containing the sampled points in
    """

    # Clamp to the image border before computing the four interpolation weights.
    x = np.clip(x_array, 0, img.shape[1] - 1)
    y = np.clip(y_array, 0, img.shape[0] - 1)
    left, top = np.floor(x).astype(int), np.floor(y).astype(int)
    right, bottom = np.minimum(left + 1, img.shape[1] - 1), np.minimum(top + 1, img.shape[0] - 1)
    a, b = (x - left)[..., None], (y - top)[..., None]
    # Blend neighboring RGB pixels with weights summing to one.
    return ((1 - a) * (1 - b) * img[top, left] + a * (1 - b) * img[top, right]
            + (1 - a) * b * img[bottom, left] + a * b * img[bottom, right])

#
