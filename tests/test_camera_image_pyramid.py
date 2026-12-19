import numpy as np
import pytest

from src.camera_image_pyramid import native_centres, pyramid_level, scale_intrinsics


def audit_pixels(pixels, ids):
    return (pixels[..., 0] // 8 + 3 * (pixels[..., 1] // 8) + ids[:, None]) % 8 == 0


@pytest.mark.parametrize("size", [(47, 47), (94, 94), (188, 188), (375, 375), (188, 121)])
def test_pixel_centres_give_same_ray_after_resize(size):
    k = np.array([[500., 0., 375.], [0., 501., 359.], [0., 0., 1.]])
    native = (750, 750 if size[0] == size[1] else 481)
    scaled = scale_intrinsics(k, native, size)
    xy = np.array([[[0, 0], [17, 31], [size[0] - 1, size[1] - 1]]])
    original = (xy + .5) * native / size - .5
    def unproject(points, intrinsics):
        return (points - intrinsics[:2, 2]) / np.diag(intrinsics)[:2]
    np.testing.assert_allclose(unproject(xy, scaled), unproject(original, k), atol=1e-12)
    np.testing.assert_array_equal(native_centres(xy, native, size), np.floor(original + .5))


@pytest.mark.parametrize("level,size,limit", [(1, (38, 35), 2), (2, (19, 18), 2),
                                             (3, (19, 18), 2), (3, (10, 9), 3), (4, (5, 5), 4)])
def test_pyramid_excludes_native_audit_rgb(level, size, limit):
    meta = dict(image_size=(75, 70))
    k = np.eye(3)
    ids = np.array([0, 5, 8])
    xy = np.indices((70, 75))[::-1].reshape(2, -1).T
    reserved = audit_pixels(xy[None], ids).reshape(len(ids), 70, 75)
    images = np.full((len(ids), 70, 75, 3), 95, dtype=np.uint8)
    info, _, reference = pyramid_level(meta, k, images, ids, level, max_level=limit)
    assert info["image_size"] == size and info["native_audit_size"] == meta["image_size"]
    images[reserved] = 255
    _, _, targets = pyramid_level(meta, k, images, ids, level, max_level=limit)
    np.testing.assert_array_equal(targets, reference)
    uv = np.indices(size[::-1])[::-1].reshape(2, -1).T
    fit = ~audit_pixels(native_centres(uv[None], meta["image_size"], size), ids)
    np.testing.assert_allclose(np.asarray(targets).reshape(len(ids), -1, 3)[fit], 95, atol=1e-4)
    original = pyramid_level(meta, k, images, ids, 0)
    assert original[0] is meta and original[1] is k and original[2] is images


def test_preview_preserves_current_level_rgb(tmp_path, monkeypatch):
    import cv2
    from src import corner_panels

    def render(field, pose, grid, shape, k, dc, detail, geo):
        assert len(grid) == np.prod(shape)
        return np.full((*shape, 3), 70, np.uint8), None, None

    monkeypatch.setattr(corner_panels, "render_view", render)
    for step, size in [(0, 47), (8, 47), (16, 94)]:
        targets = [np.full((size, size, 3), c, np.float32) for c in (17.7, 51., 198.1)]
        corner_panels.preview(tmp_path, step, [0, 2], np.arange(3), targets,
                              [None]*3, None, None, None, None)
        pair = cv2.imread(str(tmp_path / f"{step:03d}.png"))
        gt, pred = np.hsplit(pair, 2)
        assert pred.shape == gt.shape == (2*size, size, 3)
        assert np.all(gt[:size] == 18) and np.all(gt[size:] == 198)
        assert np.all(pred == 70)
    assert not (tmp_path / "appearance.png").exists()
    assert not list(tmp_path.glob("gt_*.png"))


@pytest.mark.parametrize("level", [1, 2, 3, 4])
def test_native_blur_keeps_intrinsics_and_excludes_audit(level, monkeypatch):
    import cv2
    from src.camera_image_pyramid import blur_native, blur_sigma
    monkeypatch.setattr(cv2, "resize", lambda *a, **kw: pytest.fail("Unexpected resize"))
    k = np.array([[500., 0., 375.], [0., 500., 375.], [0., 0., 1.]])
    meta = dict(image_size=(750, 750), intrinsics=k.tolist())
    rgb = np.full((750, 750, 3), 111, dtype=np.uint8)
    y, x = np.indices(rgb.shape[:2])
    audit = (x//8 + 3*(y//8)) % 8 == 0
    rgb[audit] = 200
    info, K, targets = pyramid_level(meta, k, [rgb], [0], level, max_level=4, native_blur=True)
    assert info is meta and K is k and targets[0].shape == rgb.shape
    np.testing.assert_allclose(targets[0][~audit], 111., atol=1e-4)
    impulse = np.zeros((101, 101), np.float32)
    impulse[50, 50] = 1.
    out = blur_native(impulse, blur_sigma(level))
    assert out.shape == impulse.shape and 0. < out[50, 50] < .3
    assert out.sum() == pytest.approx(1., abs=1e-5)
    assert np.sqrt(np.dot(out.sum(0), (np.arange(101)-50)**2)) == pytest.approx(blur_sigma(level), rel=.002)


@pytest.mark.parametrize("level", range(5))
def test_double_native_sigma(level):
    from src.camera_image_pyramid import blur_sigma, blur_native
    meta = dict(image_size=(201, 201))
    k = np.eye(3)
    rgb = np.zeros((201, 201, 3), dtype=np.float32)
    rgb[100, 100] = 255.
    info, K, targets = pyramid_level(meta, k, [rgb], [1], level, max_level=4,
                                      native_blur=True, blur_multiplier=2.)
    assert info is meta and K is k
    sigma = blur_sigma(level, 2.)
    assert sigma == 2*blur_sigma(level)
    if not level:
        assert targets[0] is rgb
        return
    y, x = np.indices(rgb.shape[:2])
    mask = ((x//8 + 3*(y//8) + 1) % 8 != 0).astype(np.float32)
    assert mask[100, 100]
    expected = blur_native(rgb, sigma) / np.maximum(blur_native(mask, sigma), 1.e-8)[:, :, None]
    np.testing.assert_allclose(targets[0], expected, atol=1.e-7)
