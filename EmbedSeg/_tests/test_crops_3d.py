import numpy as np
import pytest
import tifffile

from EmbedSeg.utils.centers import pad_centers_collate, read_centers
from EmbedSeg.utils.generate_crops import (
    generate_center_image_3d,
    process_3d,
    unknown_extent_ids,
)

torch = pytest.importorskip("torch")

from EmbedSeg.criterions.my_loss_3d import SpatialEmbLoss_3d  # noqa: E402
from EmbedSeg.datasets.ThreeDimensionalDataset import ThreeDimensionalDataset  # noqa: E402
from EmbedSeg.utils import transforms as my_transforms  # noqa: E402
from EmbedSeg.utils.create_dicts import create_dataset_dict  # noqa: E402

SHAPE, CROP = (24, 64, 64), (8, 24, 24)  # ZYX


def _volume():
    rng = np.random.default_rng(0)
    lbl = np.zeros(SHAPE, np.int32)
    for i in range(1, 61):
        size = rng.integers((2, 3, 3), (7, 12, 12))
        start = [rng.integers(0, s - n + 1) for s, n in zip(SHAPE, size)]
        lbl[tuple(slice(a, a + n) for a, n in zip(start, size))] = 3 * i  # id gaps
    lbl[:, 20:24, 20:40] = -1
    return lbl


def _crops(tmp_path, center="medoid", **kwargs):
    lbl = _volume()
    # the image holds the voxel index, which gives every crop's origin
    index = np.arange(lbl.size, dtype=np.int32).reshape(SHAPE)
    tifffile.imwrite(tmp_path / "a_img.tif", index)
    tifffile.imwrite(tmp_path / "a_lbl.tif", lbl)
    np.random.seed(0)
    process_3d(
        str(tmp_path / "a_img.tif"), str(tmp_path / "a_lbl.tif"), str(tmp_path), "train",
        CROP[2], CROP[1], CROP[0], center, norm="absolute", normalization_factor=1,
        anisotropy_factor=2.0, **kwargs,
    )
    train = tmp_path / "train"
    out = []
    for path in sorted((train / "masks").glob("*.tif")):
        first = int(tifffile.imread(train / "images" / path.name)[0, 0, 0])
        table = read_centers(train / ("centers-" + center) / (path.stem + ".csv"))
        out.append((np.array(np.unravel_index(first, SHAPE)), tifffile.imread(path), table))
    return lbl, out


def test_unknown_extent_ids():
    lbl = np.zeros((10, 20, 20), np.int32)
    lbl[0:3, 5:8, 5:8] = 1  # touches the z border
    lbl[4:6, 5:8, 17:20] = 2  # touches the x border
    lbl[4:6, 3:6, 3:6] = 3  # shares a face with -1
    lbl[4:6, 3:6, 6] = -1
    lbl[4:6, 12:15, 3:6] = 4  # only diagonal to -1
    lbl[6, 15, 6] = -1
    lbl[4:6, 9:12, 10:13] = 5  # free
    assert unknown_extent_ids(lbl) == [1, 2, 3]


@pytest.mark.parametrize("center", ["medoid", "approximate-medoid", "centroid"])
@pytest.mark.parametrize("speed_up", [1, 2])
def test_centers_are_those_of_the_whole_object(tmp_path, center, speed_up):
    lbl, crops = _crops(tmp_path, center, speed_up=speed_up)
    unknown = unknown_extent_ids(lbl)
    known = np.setdiff1d(np.unique(lbl[lbl > 0]), unknown)
    assert unknown and len(crops) == len(known)

    reference = {}
    for i in known:
        image = generate_center_image_3d(lbl, center, [i], False, 2.0, speed_up)
        reference[i] = np.argwhere(image)[0]

    outside = 0
    for origin, mask, table in crops:
        window = lbl[tuple(slice(o, o + n) for o, n in zip(origin, CROP))]
        np.testing.assert_array_equal(mask, np.where(np.isin(window, unknown), -1, window))
        assert sorted(table) == np.unique(mask[mask > 0]).tolist()
        for i, zyx in table.items():
            np.testing.assert_array_equal(np.add(zyx, origin), reference[i])
            outside += any(not 0 <= c < n for c, n in zip(zyx, CROP))
    assert outside > 0  # cut-off objects do point outside of their crop
    assert not (tmp_path / "train" / ("center-" + center)).exists()


def test_min_visible_fraction(tmp_path):
    lbl, crops = _crops(tmp_path, min_visible_fraction=0.5)
    unknown = unknown_extent_ids(lbl)
    ignored = 0
    for origin, mask, table in crops:
        window = lbl[tuple(slice(o, o + n) for o, n in zip(origin, CROP))]
        for i in np.setdiff1d(np.unique(window[window > 0]), unknown):
            keep = (window == i).sum() / (lbl == i).sum() >= 0.5
            assert (i in table) == keep
            assert (mask[window == i] == (i if keep else -1)).all()
            ignored += not keep
    assert ignored > 0
    with pytest.raises(ValueError):
        _crops(tmp_path, min_visible_fraction=1.5)


@pytest.mark.parametrize("shape", [(6, 8, 8), (4, 6, 10)])
def test_centers_follow_rotations_and_flips(shape):
    """Also for centers outside of the crop: they are inside of the padded crop,
    and symmetric padding commutes with rotations and flips."""
    pad = 5
    big = tuple(s + 2 * pad for s in shape)
    rng = np.random.default_rng(1)
    flat = rng.choice(np.prod(big), 40, replace=False)
    points = np.stack(np.unravel_index(flat, big), 1)  # in the padded array
    marks = np.zeros(big, np.int16)
    marks[tuple(points.T)] = np.arange(1, 41)
    inner = (slice(None),) + tuple(slice(pad, pad + s) for s in shape)
    transform = my_transforms.RandomRotationsAndFlips_3d(
        keys=("image", "instance", "center_image"), degrees=90
    )
    seen = set()
    for seed in range(300):
        np.random.seed(seed)
        full = transform(
            {k: marks[None] for k in ("image", "instance", "center_image")}
        )
        np.random.seed(seed)
        out = transform(
            {
                "image": marks[None][inner],
                "instance": marks[None][inner],
                "centers": (points - pad).astype(np.float32),
            }
        )
        new = out["centers"].astype(int) + pad
        np.testing.assert_array_equal(full["image"][0][tuple(new.T)], np.arange(1, 41))
        seen.add((full["image"].shape, full["image"].tobytes()))
    assert len(seen) > 8


def test_dataset_batches_and_loss(tmp_path):
    """crops -> dataset (relabels ids, augments) -> padded batch -> loss"""
    _crops(tmp_path)
    opts = create_dataset_dict(
        data_dir=str(tmp_path.parent), project_name=tmp_path.name, center="medoid",
        size=None, batch_size=4, name="3d", type="train", workers=0,
    )["kwargs"]
    loader = torch.utils.data.DataLoader(
        ThreeDimensionalDataset(**opts),
        batch_size=4, shuffle=True, collate_fn=pad_centers_collate,
    )
    np.random.seed(2)
    inside = 0
    for batch in loader:
        assert "center_image" not in batch
        for instance, centers in zip(batch["instance"][:, 0], batch["centers"]):
            for row in range(int(instance.max().clamp(min=0))):
                assert torch.isfinite(centers[row]).all()
                zyx = centers[row].long().tolist()
                if all(0 <= c < n for c, n in zip(zyx, instance.shape)):
                    # a medoid is a voxel of its own object
                    assert instance[tuple(zyx)].item() == row + 1
                    inside += 1
    assert inside > 20

    z, y, x = CROP
    loss_fn = SpatialEmbLoss_3d(grid_z=z, grid_y=y, grid_x=x)
    prediction = torch.randn(len(batch["image"]), 7, z, y, x, requires_grad=True)
    loss = loss_fn(
        prediction, batch["instance"][:, 0], batch["label"][:, 0], None,
        centers=batch["centers"],
    )
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(prediction.grad).all()


def test_dataset_rejects_inconsistent_centers(tmp_path):
    _crops(tmp_path)
    kwargs = dict(data_dir=str(tmp_path), center="center-medoid")
    table = sorted((tmp_path / "train" / "centers-medoid").glob("*.csv"))[0]
    table.write_text("id,z,y,x\n")  # no entries
    with pytest.raises(ValueError, match="ids do not match"):
        ThreeDimensionalDataset(**kwargs)[0]
    table.unlink()
    with pytest.raises(ValueError, match="do not match"):
        ThreeDimensionalDataset(**kwargs)
    old = tmp_path / "train" / "center-medoid"
    old.mkdir()
    tifffile.imwrite(old / "stale.tif", np.zeros(CROP, np.uint8))
    with pytest.raises(ValueError, match="both"):
        ThreeDimensionalDataset(**kwargs)


@pytest.mark.parametrize("memory_efficient", [False, True])
def test_loss_with_center_coordinates(memory_efficient):
    z, y, x = 8, 16, 16
    instance = torch.zeros(1, z, y, x, dtype=torch.long)
    instance[0, 2:5, 3:8, 3:8] = 1
    instance[0, 2:5, 9:14, 12:16] = 2
    label = (instance > 0).long()
    center_image = torch.zeros(1, z, y, x, dtype=torch.bool)
    center_image[0, 3, 5, 5] = center_image[0, 3, 11, 14] = True
    centers = torch.tensor([[[3.0, 5, 5], [3, 11, 14]]])
    loss_fn = SpatialEmbLoss_3d(
        grid_z=z, grid_y=y, grid_x=x, pixel_z=0.9, memory_efficient=memory_efficient
    )
    torch.manual_seed(0)
    prediction = torch.randn(1, 7, z, y, x)

    def run(*args, **kwargs):
        p = prediction.clone().requires_grad_()
        loss = loss_fn(p, instance, label, *args, **kwargs)
        loss.backward()
        return loss.detach(), p.grad

    # centers inside the crop: same as with the center image
    for a, b in zip(run(center_image), run(None, centers=centers)):
        torch.testing.assert_close(a, b)

    # outside: the embedding of that voxel position, not a fallback to the mean
    outside = centers.clone()
    outside[0, 1] = torch.tensor([3.0, 11, 19])
    got = loss_fn._instance_center(loss_fn.xyzm, instance.eq(2), 2, None, outside[0])
    expected = torch.tensor([19 / 15, 11 / 15, 3 * 0.9 / 7]).view(3, 1, 1, 1)
    torch.testing.assert_close(got, expected)
    assert not torch.isclose(
        run(None, centers=outside)[0], run(None, centers=centers)[0]
    )

    for bad in (centers[:, :1], torch.full_like(centers, float("nan"))):
        with pytest.raises(ValueError, match="no center"):
            run(None, centers=bad)


def test_generate_center_image_3d_skips_absent_ids():
    mask = np.zeros((5, 9, 9), np.int32)
    mask[1:4, 2:5, 4:7] = 7
    mask[0, 0, :] = -1
    out = generate_center_image_3d(mask, "medoid", [2, 7, 100], False, 1.0, 1)
    assert np.argwhere(out).tolist() == [[2, 3, 5]]
