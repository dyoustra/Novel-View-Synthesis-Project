import numpy as np
from nvs.metrics import psnr, ssim


def test_psnr_identical_is_infinite():
    img = np.random.rand(32, 32, 3).astype(np.float32)
    assert psnr(img, img) == float("inf")


def test_psnr_decreases_with_noise():
    img = np.full((32, 32, 3), 0.5, dtype=np.float32)
    noisy = np.clip(img + 0.1, 0, 1).astype(np.float32)
    assert 0 < psnr(img, noisy) < 100


def test_ssim_identical_is_one():
    img = np.random.rand(64, 64, 3).astype(np.float32)
    assert abs(ssim(img, img) - 1.0) < 1e-6


def test_psnr_masked_ignores_masked_out_errors():
    from nvs.metrics import psnr_masked
    gt = np.full((8, 8, 3), 0.5)
    pred = gt.copy()
    pred[:4] = 0.0  # big error in the top half...
    keep = np.ones((8, 8), bool)
    keep[:4] = False  # ...which is masked out
    pred[4:] += 0.01
    assert abs(psnr_masked(gt, pred, keep) - 40.0) < 1e-6


def test_ssim_masked_is_one_where_kept_pixels_match():
    from nvs.metrics import ssim_masked
    rng = np.random.default_rng(0)
    gt = rng.random((32, 32, 3))
    pred = gt.copy()
    pred[:, :8] = 0.0  # corrupt a left strip
    keep = np.zeros((32, 32), bool)
    keep[:, 20:] = True  # keep only pixels far from the strip (SSIM window is 7)
    assert ssim_masked(gt, pred, keep) > 0.999
