# Structure from motion

Recover relative camera pose and a sparse 3D point cloud from two views with shared, known intrinsics, following [the exercise sheet](structure_from_motion/exercise-sheet/sheet.pdf). Source files are in the nested `structure_from_motion/` directory.

| Task | Implementation and library functions |
| --- | --- |
| Feature correspondences | Supplied code uses `cv2.ORB_create`, `detectAndCompute`, and `cv2.FlannBasedMatcher.knnMatch` with a nearest-neighbor ratio test. |
| Epipolar inliers | Convert points to homogeneous coordinates, compute lines with `F`, normalize with `np.linalg.norm`, and select point-to-line distances below the threshold using `np.flatnonzero`. |
| Fundamental matrix | Build the eight-point system and solve with `np.linalg.svd`. A second SVD sets the smallest singular value to zero to enforce rank two. The supplied RANSAC loop selects the best hypothesis. |
| Triangulation | Construct four projection equations, solve with `np.linalg.svd`, and divide by the homogeneous coordinate. |
| Essential matrix | Compute and normalize `E = K.T @ F @ K` using NumPy matrix multiplication. |
| Relative pose | Decompose `E` with SVD into two rotations and opposite unit translations. The supplied pose selector triangulates all four combinations and chooses the one with the most points in front of both cameras. |
| Visualization | Supplied helpers create Open3D point clouds and camera lines; `open3d.visualization.draw_geometries` displays them. |

```mermaid
flowchart TD
    A[Load two images and camera intrinsics] --> B[ORB features and FLANN matches]
    B --> C[RANSAC eight-point fundamental matrix]
    C --> D[Select epipolar inliers]
    D --> E[Compute essential matrix]
    E --> F[SVD gives four candidate camera poses]
    F --> G[Triangulate and count points in front of both cameras]
    G --> H[Select best pose]
    H --> I[Triangulate inliers and display 3D point cloud]
```

From this directory, first run `cd structure_from_motion`, then `python src/main.py` or `python -m pytest test/test.py -q`.
Dependencies: `numpy`, `opencv-python`, `tqdm`, `fargv`, `open3d`, `pillow`; tests require `pytest`.
The reconstruction has an arbitrary global scale, and RANSAC results can vary between runs.
