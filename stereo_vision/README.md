# Stereo vision

Compute a disparity map for a rectified stereo pair and reconstruct the right view, following [the exercise sheet](stereo_vision/exercise-sheet/sheet.pdf). Source files are in the nested `stereo_vision/` directory.

| Task | Implementation and library functions |
| --- | --- |
| Maximum translation | Reuse ORB extraction (`cv2.ORB_create`, `detectAndCompute`) and descriptor matching (`scipy.spatial.distance.cdist`, `np.argsort`). Keep matches on the same row, then round the largest absolute horizontal shift with `np.rint`. |
| Disparity hypotheses | `np.pad` provides a right margin. Shift the left image for each candidate disparity and compute RGB matching costs with `np.linalg.norm`, using float subtraction. |
| Select disparity | `np.stack` builds a cost volume; `scipy.ndimage.gaussian_filter` smooths horizontal position and disparity. `np.argmin` selects the lowest-cost disparity and `scipy.ndimage.median_filter` promotes local agreement. |
| Reconstruct the right image | `np.floor` and `np.clip` identify neighboring pixels for bilinear sampling. Blend their RGB values at coordinates `(x + disparity, y)`. |
| Display | The supplied application loads RGB images with `PIL.Image.open` and shows results with `matplotlib.pyplot.imshow`. |

```mermaid
flowchart TD
    A[Load rectified left and right images] --> B[Match ORB features]
    B --> C[Estimate maximum horizontal disparity]
    C --> D[Build RGB cost volume for candidate disparities]
    D --> E[Gaussian smoothing along x and disparity]
    E --> F[Select minimum-cost disparity per pixel]
    F --> G[Median filter]
    G --> H[Display disparity map]
    G --> I[Bilinearly sample left image at x plus disparity]
    I --> J[Compare reconstructed and original right views]
```

From this directory, first run `cd stereo_vision`, then `python src/main.py` or `python -m pytest test/test.py -q`.
Dependencies: `numpy`, `opencv-python`, `scipy`, `pillow`, `matplotlib`, `fargv`; tests also require `pytest` and `scikit-image`.
The cost maps retain `pad_size` extra columns on the right; crop these before comparing with the original image. Candidate disparities run from zero through the maximum offset.

Validation: the cost fixtures use floating-point Euclidean distances instead of the original overflowing `uint8` arithmetic. The SSIM tests specify `data_range=1.0` as required for normalized float images ([scikit-image documentation](https://scikit-image.org/docs/stable/api/skimage.metrics.html#skimage.metrics.structural_similarity)). All reconstruction and synthetic geometry tests pass. One supplied segmentation-quality check (views 3 and 4) remains below its unchanged threshold: approximately 0.425 versus 0.48.
