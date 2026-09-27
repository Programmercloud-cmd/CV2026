# Panorama stitching

Align overlapping images and project them into a common panorama, following [the exercise sheet](exercise-sheet/sheet.pdf).

| Task | Implementation and library functions |
| --- | --- |
| Extract features | `cv2.ORB_create` and `detectAndCompute` return keypoints and 32-byte descriptors. |
| Match features | `scipy.spatial.distance.cdist` computes descriptor distances; `np.argsort` finds the two nearest neighbors. A ratio test rejects ambiguous matches. |
| Estimate a homography | Build two linear equations per correspondence and solve the homogeneous system with `np.linalg.svd`; normalize the resulting 3x3 matrix. |
| RANSAC | Use `np.random.choice` to sample matches, estimate a homography, and count reprojection errors below the threshold with `np.linalg.norm`. Keep the best hypothesis. |
| Stitch | The supplied helpers compose neighboring homographies, find bounds with `cv2.perspectiveTransform`, and render with `cv2.warpPerspective`. `translate_homographies` left-multiplies each homography by a translation to fit the canvas. |

```mermaid
flowchart TD
    A[Load overlapping images] --> B[ORB keypoints and descriptors]
    B --> C[Nearest neighbors and ratio test]
    C --> D[Sample matches and solve homography with SVD]
    D --> E[Count reprojection inliers]
    E --> F{More RANSAC iterations?}
    F -->|Yes| D
    F -->|No| G[Keep best homography for each neighboring pair]
    G --> H[Compose transforms to reference image]
    H --> I[Compute bounds and translate transforms]
    I --> J[Warp images and save panorama]
```

From this directory, run `python src/main.py` or `python -m pytest test/test.py -q`.
Dependencies: `numpy`, `opencv-python`, `scipy`, `fargv`; tests require `pytest`.
RANSAC uses random sampling, so results can vary between runs.
