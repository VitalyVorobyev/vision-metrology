# Run: python examples/python/filtering_and_morphology.py
"""Exact O(1)-per-radius median and van Herk black-hat uneven-illumination removal."""

import numpy as np
import vision_metrology as vm


def main() -> None:
    h, w = 160, 220
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Strong diagonal illumination ramp plus dark scratches & salt-and-pepper noise.
    bg = 110.0 + 0.35 * xx + 0.25 * yy
    bg[60:67, 30:185] = np.clip(bg[60:67, 30:185] - 85.0, 0, 255)  # horizontal dark scratch
    bg[30:130, 120:126] = np.clip(bg[30:130, 120:126] - 85.0, 0, 255)  # vertical dark scratch
    img = np.clip(bg, 0, 255).astype(np.uint8)

    rng = np.random.default_rng(7)
    salt_mask = rng.random((h, w)) < 0.015
    img[salt_mask] = 255

    flt = vm.FilterWorkspace()
    denoised = flt.median(img, radius=1)
    assert int(denoised[20, 20]) < 240, "3x3 median should remove isolated salt outliers"

    # Black-hat (close_gray(I, r) - I) flattens the smooth lighting ramp cleanly.
    enhanced = vm.black_hat(denoised, radius=8)
    thresh = vm.otsu_threshold(enhanced)
    binary = vm.threshold_binary(enhanced, thresh)

    labels, n_labels = vm.label_components(binary, connectivity=8)
    stats = vm.component_stats(labels, n_labels, min_area=150)
    print(f"Otsu threshold on black-hat: {thresh}, isolated defect regions: {len(stats)}")
    assert len(stats) == 1, f"expected 1 cross-shaped defect component, got {len(stats)}"
    print("All assertions passed.")


if __name__ == "__main__":
    main()
