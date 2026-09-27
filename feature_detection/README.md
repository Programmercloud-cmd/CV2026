# Feature detection

Implement the Harris corner and edge detector described in [the exercise sheet](exercise-sheet/sheet.pdf).

| Task | Implementation and library functions |
| --- | --- |
| Harris response | Compute image derivatives with `cv2.Sobel`, form their products with NumPy, and smooth with `cv2.GaussianBlur` (3x3, sigma 1). Evaluate `R = A*B - C*C - k*(A+B)**2` per pixel. |
| Corners | Use `np.pad`, `np.maximum.reduce`, and `np.nonzero` to select responses above 0.1 that exceed all eight neighbors. Return coordinates in `(x, y)` order. |
| Edges | Use `np.minimum` to select responses at or below -0.01 that are local minima along either image axis. |
| Display and save | The supplied helpers use `cv2.drawKeypoints`, `cv2.imshow`, and `cv2.imwrite`. |

```mermaid
flowchart TD
    A[Load image] --> B[Convert to float grayscale]
    B --> C[Sobel derivatives]
    C --> D[Derivative products and Gaussian smoothing]
    D --> E[Harris response]
    E --> F[Threshold and eight-neighbor maxima]
    E --> G[Negative threshold and axis minima]
    F --> H[Draw and save corners]
    G --> I[Draw and save edges]
```

From this directory, run `python src/main.py` or `python -m pytest test/test.py -q`.
Dependencies: `numpy`, `opencv-python`; tests also require `pytest` and `line_profiler`.
