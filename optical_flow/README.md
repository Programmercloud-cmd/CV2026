# Optical flow

Implement sparse, iterative Lucas-Kanade tracking between consecutive video frames, following [the exercise sheet](optical_flow/exercise-sheet/sheet.pdf). Source files are in the nested `optical_flow/` directory.

| Task | Implementation and library functions |
| --- | --- |
| Bilinear weights | NumPy fractional coordinates give weights for the four surrounding pixels. |
| Gaussian weights | `np.arange` and `np.exp` evaluate a Gaussian using offsets normalized by the window dimensions. |
| Matrix inverse | Compute the explicit 2x2 adjugate divided by its determinant; reject singular patches. |
| Spatial derivatives | `cv2.Scharr` with `scale=1/32` and floating-point output computes normalized, signed gradients. |
| Lucas-Kanade solver | Bilinearly sample the previous patch and gradients, form `A.T @ W @ A`, then repeatedly sample the next patch and solve for the displacement update. Stop at the iteration limit or when `np.linalg.norm` of the update is at most epsilon. |
| Video display | The supplied application uses `cv2.VideoCapture`, `cv2.goodFeaturesToTrack`, `cv2.cornerSubPix`, `cv2.circle`, and `cv2.line` to detect points and display their motion. |

```mermaid
flowchart TD
    A[Read consecutive frames] --> B[Detect and refine keypoints]
    B --> C[Normalized Scharr gradients and Gaussian weights]
    C --> D[Sample previous patch and form weighted system]
    D --> E{Patch valid and invertible?}
    E -->|No| F[Mark point invalid]
    E -->|Yes| G[Sample next patch at current estimate]
    G --> H[Solve displacement update]
    H --> I{Converged or iteration limit?}
    I -->|No| G
    I -->|Yes| J[Return tracked point and status]
    J --> K[Draw motion and read next frame]
```

From this directory, first run `cd optical_flow`, then `python src/main.py` or `python -m pytest test/test.py -q`.
Dependencies: `numpy`, `opencv-python`; tests require `pytest`.
This is the single-scale solver requested by the exercise and assumes small motion between frames.
