"""Object centers of 3D crops, stored as coordinates instead of a center image.

The center of an object is a property of the *whole* object, also if the crop
cuts it off: it may then lie outside the crop, which a center image cannot
express. `process_3d` therefore writes one table per crop,
``centers-<center>/<crop name>.csv``, with the columns ``id,z,y,x``: the mask id
and the center in voxel coordinates of the crop (possibly negative or beyond the
crop size). It has exactly one row per object in the crop's mask.
"""

import numpy as np
from torch.utils.data.dataloader import default_collate

HEADER = "id,z,y,x"


def write_centers(path, table):
    """Write ``{id: (z, y, x)}`` (integer voxel coordinates)"""
    with open(path, "w") as f:
        f.write(HEADER + "\n")
        for id, zyx in sorted(table.items()):
            f.write(",".join(str(int(v)) for v in (id, *zyx)) + "\n")


def read_centers(path):
    """Read a table written by `write_centers` as ``{id: (z, y, x)}``"""
    with open(path) as f:
        header, *rows = f.read().split()
    if header != HEADER:
        raise ValueError("{}: expected header {!r}, got {!r}".format(path, HEADER, header))
    table = {}
    for row in rows:
        id, z, y, x = (int(v) for v in row.split(","))
        table[id] = (z, y, x)
    return table


def center_image_from_table(table, shape):
    """Boolean image of the centers lying inside a crop (for visualization only)"""
    image = np.zeros(shape, dtype=bool)
    for zyx in table.values():
        if all(0 <= c < s for c, s in zip(zyx, shape)):
            image[zyx] = True
    return image


def pad_centers_collate(samples):
    """`default_collate`, which also batches the per-sample ``centers`` arrays

    ``sample["centers"]`` is (N, 3) with a different N for every sample; the
    arrays are padded with NaN to (B, max N, 3).
    """
    if "centers" not in samples[0]:
        return default_collate(samples)
    centers = [np.asarray(s["centers"], dtype=np.float32) for s in samples]
    padded = np.full((len(centers), max(len(c) for c in centers), 3), np.nan, np.float32)
    for row, c in zip(padded, centers):
        row[: len(c)] = c
    batch = default_collate(
        [{k: v for k, v in s.items() if k != "centers"} for s in samples]
    )
    batch["centers"] = default_collate(list(padded))
    return batch
