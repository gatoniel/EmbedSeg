import os

import numpy as np
import pandas as pd
import pycocotools.mask as rletools
import tifffile
from numba import jit
from scipy.ndimage import binary_dilation, zoom
from scipy.ndimage.measurements import find_objects
from scipy.ndimage.morphology import binary_fill_holes
from tqdm import tqdm

from EmbedSeg.utils.centers import write_centers


def _fill_label_holes(lbl_img, **kwargs):
    """
    Function taken from Stardist repository: https://github.com/stardist/stardist
    """
    lbl_img_filled = np.zeros_like(lbl_img)
    for lbl in set(np.unique(lbl_img)) - set([0]):
        mask = lbl_img == lbl
        mask_filled = binary_fill_holes(mask, **kwargs)
        lbl_img_filled[mask_filled] = lbl
    return lbl_img_filled


def fill_label_holes(lbl_img, **kwargs):
    """
    Fill small holes in label image.
    Function taken from Stardist repository: https://github.com/stardist/stardist
    """

    def grow(sl, interior):
        return tuple(
            slice(s.start - int(w[0]), s.stop + int(w[1])) for s, w in zip(sl, interior)
        )

    def shrink(interior):
        return tuple(slice(int(w[0]), (-1 if w[1] else None)) for w in interior)

    # pixels labelled -1 are ignored (unknown); keep them and fill holes of the objects only
    ignore = lbl_img < 0
    lbl_img = np.where(ignore, 0, lbl_img)

    objects = find_objects(lbl_img)
    lbl_img_filled = np.zeros_like(lbl_img)
    for i, sl in enumerate(objects, 1):
        if sl is None:
            continue
        interior = [(s.start > 0, s.stop < sz) for s, sz in zip(sl, lbl_img.shape)]
        shrink_slice = shrink(interior)
        grown_mask = lbl_img[grow(sl, interior)] == i
        mask_filled = binary_fill_holes(grown_mask, **kwargs)[shrink_slice]
        lbl_img_filled[sl][mask_filled] = i
    lbl_img_filled[ignore & (lbl_img_filled == 0)] = -1
    return lbl_img_filled


def normalize_min_max_percentile(
    x, pmin=3, pmax=99.8, axis=None, clip=False, eps=1e-20, dtype=float
):
    """
    Percentile-based image normalization.
    Function taken from StarDist repository  https://github.com/stardist/stardist
    """
    mi = np.percentile(x, pmin, axis=axis, keepdims=True)
    ma = np.percentile(x, pmax, axis=axis, keepdims=True)
    return normalize_mi_ma(x, mi, ma, clip=clip, eps=eps, dtype=dtype)


def normalize_mi_ma(x, mi, ma, clip=False, eps=1e-20, dtype=float):
    """
    Percentile-based image normalization.
    Function taken from StarDist repository  https://github.com/stardist/stardist
    """
    if dtype is not None:
        x = x.astype(dtype, copy=False)
        mi = dtype(mi) if np.isscalar(mi) else mi.astype(dtype, copy=False)
        ma = dtype(ma) if np.isscalar(ma) else ma.astype(dtype, copy=False)
        eps = dtype(eps)

    try:
        import numexpr

        x = numexpr.evaluate("(x - mi) / ( ma - mi + eps )")
    except ImportError:
        x = (x - mi) / (ma - mi + eps)

    if clip:
        x = np.clip(x, 0, 1)

    return x


def normalize_mean_std(x, axis=None):
    """Normalize image based on mean and standard deviation of intensity

    Parameters
    ----------
    x : numpy array
        Input Image
    axis: int
        Set equal to 0, 1, 2 ... in case you normalize based on dimension
        Can be useful if the image contains multiple channels and each channel
        should be independently normalized
    Returns
    -------
    numpy array: float
        Normalized image with mean equal to 0 and standard deviation equal to 1
    """
    x = x.astype(float)
    if axis is None:
        mean = np.mean(x)
        std = np.std(x)
    else:
        mean = np.mean(x, axis=axis)  # (C,)
        std = np.std(x, axis=axis)  # (C,)
        mean = np.expand_dims(mean, axis=axis)  # (C, H, W)
        std = np.expand_dims(std, axis=axis)  # (C, H, W)
    return (x - mean) / std


@jit(nopython=True)
def pairwise_python(X):
    """Helper function to compute pairwise Euclidean distance for a matrix
    of size M x N containing M,  N-dimensional row entries

    Parameters
    ----------
    x : numpy array
        Input Image
    Returns
    -------
    D : numpy array, M x M
        D[i, j] corresponds to the Euclidean Distance between
        the i th and j th rows of X
    """
    M = X.shape[0]
    N = X.shape[1]
    D = np.empty((M, M), dtype=float)
    for i in range(M):
        for j in range(M):
            d = 0.0
            for k in range(N):
                tmp = X[i, k] - X[j, k]
                d += tmp * tmp
            D[i, j] = np.sqrt(d)
    return D


def generate_center_image(instance, center, ids, one_hot):
    """
    Generates a `center_image` which is one (True) for all center locations
    and zero (False) otherwise.

    Parameters
    ----------
    instance: numpy array
        `instance` image containing unique `ids` for each object (YX)
         or present in a one-hot encoded style where each object is one
         in its own slice and zero elsewhere.
    center: string
        One of 'centroid', 'approximate-medoid' or 'medoid'.
    ids: list
        Unique ids corresponding to the objects present in the instance image.
    one_hot: boolean
        True (in this case, `instance` has shape DYX) or False
        (in this case, `instance` has shape YX).

    Returns
    -------
    numpy array: bool
    Center image with center locations set to True
    """

    if not one_hot:
        center_image = np.zeros(instance.shape, dtype=bool)
    else:
        center_image = np.zeros((instance.shape[-2], instance.shape[-1]), dtype=bool)
    for j, id in enumerate(ids):
        if not one_hot:
            y, x = np.where(instance == id)
        else:
            y, x = np.where(instance[id] == 1)
        if len(y) != 0 and len(x) != 0:
            if center == "centroid":
                ym, xm = np.mean(y), np.mean(x)
            elif center == "approximate-medoid":
                ym_temp, xm_temp = np.median(y), np.median(x)
                imin = np.argmin((x - xm_temp) ** 2 + (y - ym_temp) ** 2)
                ym, xm = y[imin], x[imin]
            elif center == "medoid":
                dist_matrix = pairwise_python(np.vstack((x, y)).transpose())
                imin = np.argmin(np.sum(dist_matrix, axis=0))
                ym, xm = y[imin], x[imin]
            center_image[int(np.round(ym)), int(np.round(xm))] = True
    return center_image


def _object_coords(instance, bbox, id):
    """`np.where(instance == id)`, searching only inside the object's bounding box

    `bbox` is the object's entry of `scipy.ndimage.find_objects(instance)`. The
    coordinates are those of `instance` and come in the same order as from
    `np.where` on the whole array.
    """
    return tuple(c + s.start for c, s in zip(np.where(instance[bbox] == id), bbox))


def _center_3d(z, y, x, center, anisotropy_factor, speed_up):
    """Center (zm, ym, xm) of one object, given the coordinates of its voxels"""
    if center == "centroid":
        zm, ym, xm = np.mean(z), np.mean(y), np.mean(x)
    elif center == "approximate-medoid":
        zm_temp, ym_temp, xm_temp = np.median(z), np.median(y), np.median(x)
        imin = np.argmin(
            (x - xm_temp) ** 2
            + (y - ym_temp) ** 2
            + (anisotropy_factor * (z - zm_temp)) ** 2
        )
        zm, ym, xm = z[imin], y[imin], x[imin]
    elif center == "medoid":
        dist_matrix = pairwise_python(
            np.vstack((speed_up * x, speed_up * y, anisotropy_factor * z)).transpose()
        )
        imin = np.argmin(np.sum(dist_matrix, axis=0))
        zm, ym, xm = z[imin], y[imin], x[imin]
    return zm, ym, xm


def unknown_extent_ids(instance):
    """Ids of the objects whose full extent, and hence center, is unknown

    These are the objects touching the border of the image and those touching
    (sharing a face with) an unannotated pixel, labelled -1.

    Parameters
    ----------
    instance: numpy array
        label mask of a whole image; 0 is background, -1 unannotated

    Returns
    -------
    list of int
    """
    ignore = instance < 0
    has_ignore = ignore.any()
    unknown = []
    for id, bbox in enumerate(find_objects(instance), 1):
        if bbox is None:
            continue
        if any(s.start == 0 or s.stop == n for s, n in zip(bbox, instance.shape)):
            unknown.append(id)
        elif has_ignore:
            grown = tuple(slice(s.start - 1, s.stop + 1) for s in bbox)
            if (binary_dilation(instance[grown] == id) & ignore[grown]).any():
                unknown.append(id)
    return unknown


def object_centers_3d(instance, center, anisotropy_factor, speed_up):
    """{id: (z, y, x)}, the center voxel of every object of a whole image

    Same definition as in `generate_center_image_3d`. An object which vanishes
    when down-sampling by `speed_up` is computed at full resolution.
    """
    step = int(speed_up)
    downsampled = instance[:, ::step, ::step]
    bboxes = find_objects(instance)
    bboxes_ds = find_objects(downsampled)
    centers = {}
    for id, bbox in enumerate(bboxes, 1):
        if bbox is None:
            continue
        if id <= len(bboxes_ds) and bboxes_ds[id - 1] is not None:
            mask, box, factor = downsampled, bboxes_ds[id - 1], speed_up
        else:
            mask, box, factor = instance, bbox, 1
        z, y, x = _object_coords(mask, box, id)
        zm, ym, xm = _center_3d(z, y, x, center, anisotropy_factor, factor)
        centers[id] = (
            int(np.round(zm)),
            int(np.round(factor * ym)),
            int(np.round(factor * xm)),
        )
    return centers


def generate_center_image_3d(
    instance, center, ids, one_hot, anisotropy_factor, speed_up
):
    """
    Generates a `center_image` for 3D image crops which is one (True)
    for all center locations and zero (False) otherwise.

    Parameters
    ----------
    instance: numpy array
        `instance` image containing unique `ids` for each object (ZYX)
    center: string
        One of 'centroid', 'approximate-medoid' or 'medoid'.
    ids: list
        Unique ids corresponding to the objects present in the instance image.
    one_hot: boolean
        This parameter is not used in the 3D setting and will be deprecated.
    speed_up: int
        This computes the centers of crops faster by down-sampling crops
        along x and y dimensions.

    Returns
    -------
    numpy array: bool
    Center image with center locations set to True
    """

    center_image = np.zeros(instance.shape, dtype=bool)
    instance_downsampled = instance[
        :, :: int(speed_up), :: int(speed_up)
    ]  # down sample in x and y
    # one pass over the crop; ids which are not in it cost (almost) nothing
    bboxes = find_objects(instance_downsampled)
    for id in ids:
        if not 0 < id <= len(bboxes) or bboxes[id - 1] is None:
            continue
        z, y, x = _object_coords(instance_downsampled, bboxes[id - 1], id)
        zm, ym, xm = _center_3d(z, y, x, center, anisotropy_factor, speed_up)
        center_image[
            int(np.round(zm)),
            int(np.round(speed_up * ym)),
            int(np.round(speed_up * xm)),
        ] = True
    return center_image


def sparsify(instance):
    """
    Ensures that no slice in the `instance` image crop is empty (completely zero)

    Parameters
    ----------
    instance: numpy array,
        `instance` image present in a one-hot encoded style where each object
        is one in it own slice and zero elsewhere.

    Returns
    ----------
    numpy array
    Numpy array with number of slices which are fewer or equal to
    the number of slices in `instance`
    """
    instance_sparse = []
    for z in range(instance.shape[0]):
        if np.sum(instance[z, ...]) > 0:
            instance_sparse.append(instance[z, ...])
    return np.array(instance_sparse)


def encode(filename, img, one_hot=False):
    """Convert label mask (img) in a run-length encoded fashion and save to a csv file

    Parameters
    ----------
    filename : str
        Name of csv file
    img: numpy array
        Label mask image containing instance segmentations
    one_hot: boolean, optional
        If the Label mask is present in a one-hot encoded fashion,
        set this equal to True
    Returns
    -------
    """
    data = []

    if one_hot:
        ids = np.arange(img.shape[0])
        for id in ids:
            d = rletools.encode(np.asfortranarray(img[id]) == 1)
            data.append([id, d["counts"], d["size"]])
    else:
        ids = np.unique(img)
        ids = ids[ids != 0]
        for id in ids:
            d = rletools.encode(np.asfortranarray(img) == id)
            data.append([id, d["counts"], d["size"]])
    df = pd.DataFrame(data)
    df.to_csv(filename, index=False, header=None)


def process(
    im,
    inst,
    crops_dir,
    data_subset,
    crop_size,
    center,
    norm="min-max-percentile",
    one_hot=False,
    data_type="8-bit",
    normalization_factor=None,
    rle_encode=False,
    fraction_max_ids=1.0,
    background_id=0,
):
    """Entry function which generates 2D crops from 2D images (one_hot is False)

    Parameters
    ----------
    im: numpy array
        raw image
    inst: numpy array
        label mask
    crops_dir: str
        Path to where the crops are saved
    data_subset: str
        Set equal to one of `train` or `val`
    crop_size: int
        Height and Width of crop
    center: str
        Set equal to one of `centroid`, `medoid` or `approximate-medoid`
    norm: str
        Set equal to one of `min-max-percentile` or `absolute` or `mean-std`
    one_hot: bool
        If label masks are available in one-hot
        encoded fashion, set `one_hot` equal to True
    data_type: str
        Set equal to `8-bit` or `16-bit`
    normalization_factor: int
        In case, norm is set equal to `absolute`, then the image intensities
        are divided by the `normalization_factor`
    rle_encode: bool
        If set equal to True, the label masks are saved as csv files
    fraction_max_ids: float, between 0 and 1.0
        If set equal to a value less than 1.0, then only that fraction of ids
        are processed are used to make crops
    background_id: int, optional
        Id of the background in the label mask

    Returns
    -------
    """

    image_path = os.path.join(crops_dir, data_subset, "images/")
    instance_path = os.path.join(crops_dir, data_subset, "masks/")
    center_image_path = os.path.join(crops_dir, data_subset, "center-" + center + "/")

    if not os.path.exists(image_path):
        os.makedirs(os.path.dirname(image_path))
        print("Created new directory : {}".format(image_path))
    if not os.path.exists(instance_path):
        os.makedirs(os.path.dirname(instance_path))
        print("Created new directory : {}".format(instance_path))
    if not os.path.exists(center_image_path):
        os.makedirs(os.path.dirname(center_image_path))
        print("Created new directory : {}".format(center_image_path))

    instance = tifffile.imread(inst).astype(np.int32)
    image = tifffile.imread(im).astype(float)

    if norm == "min-max-percentile":
        if image.ndim == 2:  # gray-scale
            image = normalize_min_max_percentile(image, 1, 99.8, axis=(0, 1))
        elif image.ndim == 3:  # multi-channel image (C, H, W)
            image = normalize_min_max_percentile(image, 1, 99.8, axis=(1, 2))
    elif norm == "mean-std":
        if image.ndim == 2:
            image = normalize_mean_std(image)  # axis == None
        elif image.ndim == 3:
            image = normalize_mean_std(image, axis=(1, 2))
    elif norm == "absolute":
        if data_type == "8-bit":
            if normalization_factor is None:
                image /= 255
            else:
                image /= normalization_factor
        elif data_type == "16-bit":
            if normalization_factor is None:
                image /= 65535
            else:
                image /= normalization_factor

    instance = fill_label_holes(instance)

    if image.ndim == 2:
        h, w = image.shape
    elif image.ndim == 3:
        c, h, w = image.shape
    instance_np = np.array(instance, copy=False)

    object_mask = instance_np > background_id
    # ensure that background is mapped to 0
    instance_np[instance_np == background_id] = 0
    ids = np.unique(instance_np[object_mask])
    ids = ids[ids != 0]
    ids_subset = np.random.choice(ids, int(fraction_max_ids * len(ids)), replace=False)

    # loop over instances
    for j, id in enumerate(ids_subset):
        y, x = np.where(instance_np == id)
        ym, xm = np.mean(y), np.mean(x)

        jj = int(np.clip(ym - crop_size / 2, 0, h - crop_size))
        ii = int(np.clip(xm - crop_size / 2, 0, w - crop_size))
        if image.ndim == 2:
            if image[jj : jj + crop_size, ii : ii + crop_size].shape == (
                crop_size,
                crop_size,
            ):
                im_crop = image[jj : jj + crop_size, ii : ii + crop_size]
                instance_crop = instance_np[jj : jj + crop_size, ii : ii + crop_size]
                center_image_crop = generate_center_image(
                    instance_crop, center, ids, one_hot
                )
                tifffile.imwrite(
                    image_path + os.path.basename(im)[:-4] + "_{:03d}.tif".format(j),
                    im_crop,
                )
                if rle_encode:
                    encode(
                        instance_path
                        + os.path.basename(im)[:-4]
                        + "_{:03d}.csv".format(j),
                        instance_crop,
                    )
                    encode(
                        center_image_path
                        + os.path.basename(im)[:-4]
                        + "_{:03d}.csv".format(j),
                        center_image_crop,
                    )
                else:
                    tifffile.imwrite(
                        instance_path
                        + os.path.basename(im)[:-4]
                        + "_{:03d}.tif".format(j),
                        instance_crop,
                    )
                    tifffile.imwrite(
                        center_image_path
                        + os.path.basename(im)[:-4]
                        + "_{:03d}.tif".format(j),
                        center_image_crop,
                    )
        elif image.ndim == 3:
            if image[:, jj : jj + crop_size, ii : ii + crop_size].shape == (
                c,
                crop_size,
                crop_size,
            ):
                im_crop = image[:, jj : jj + crop_size, ii : ii + crop_size]
                instance_crop = instance[jj : jj + crop_size, ii : ii + crop_size]
                center_image_crop = generate_center_image(
                    instance_crop, center, ids, one_hot
                )
                tifffile.imwrite(
                    image_path + os.path.basename(im)[:-4] + "_{:03d}.tif".format(j),
                    im_crop,
                )
                if rle_encode:
                    encode(
                        instance_path
                        + os.path.basename(im)[:-4]
                        + "_{:03d}.csv".format(j),
                        instance_crop,
                    )
                    encode(
                        center_image_path
                        + os.path.basename(im)[:-4]
                        + "_{:03d}.csv".format(j),
                        center_image_crop,
                    )
                else:
                    tifffile.imwrite(
                        instance_path
                        + os.path.basename(im)[:-4]
                        + "_{:03d}.tif".format(j),
                        instance_crop,
                    )
                    tifffile.imwrite(
                        center_image_path
                        + os.path.basename(im)[:-4]
                        + "_{:03d}.tif".format(j),
                        center_image_crop,
                    )


def process_3d(
    im,
    inst,
    crops_dir,
    data_subset,
    crop_size_x,
    crop_size_y,
    crop_size_z,
    center,
    norm="min-max-percentile",
    one_hot=False,
    anisotropy_factor=1.0,
    speed_up=1.0,
    data_type="8-bit",
    normalization_factor=None,
    rle_encode=False,
    fraction_max_ids=1.0,
    background_id=0,
    uniform_ds_factor=1,
    min_visible_fraction=0.0,
):
    """Entry function which generates 3D crops from 3D images

    Writes `images`, `masks` and `centers-<center>` (see `EmbedSeg.utils.centers`),
    one crop per object. Every object's center is that of the whole object, so for
    an object cut off by the crop border it may lie outside the crop.

    Objects whose full extent is unknown (touching the image border or an
    unannotated -1 pixel) are set to -1, i.e. ignored in the training loss.
    Pixels labelled -1 in `inst` stay -1.

    Parameters
    ----------
    im: numpy array
        raw image
    inst: numpy array
        label mask
    crops_dir: str
        Path to where the crops are saved
    data_subset: str
        Set equal to one of `train` or `val`
    crop_size_x: int
        Width of crop
    crop_size_y: int
        Height of crop
    crop_size_z: int
        Depth of crop
    center: str
        Set equal to one of `centroid`, `medoid` or `approximate-medoid`
    norm: str
        Set equal to one of `min-max-percentile` or `absolute` or `mean-std`
    one_hot: bool
        If label masks are available in one-hot encoded fashion,
        set `one_hot` equal to True
        This parameter should be always set equal to False for 3D processing
        and will be deprecated in a later release
    anisotropy_factor: float
        This parameter should be set equal to the ratio of the z pixel size
        to the x or y pixel size
        Here, we assume that the x or y pixel size is the same
        (If the imaging is down-sampled in the z dimension,
         `anisotropy_factor` is greater than 1.0)
    data_type: str
        Set equal to `8-bit` or `16-bit`
    normalization_factor: int
        In case, norm is set equal to `absolute`,
        then the image intensities are divided by the `normalization_factor`
    rle_encode: bool
        If set equal to True, the label masks are saved as csv files
    fraction_max_ids: float, between 0 and 1.0
        If set equal to a value less than 1.0, then only that fraction of ids
        are processed are used to make crops
    background_id: int, optional
        Id of the background in the label
    uniform_ds_factor: int, optional
        In case, the image and corresponding GT instance should be down-sampled
        This serves the purpose of increasing the receptive field
        without increasing the GPU memory requirement
    min_visible_fraction: float, between 0 and 1.0, optional
        An object of which a smaller fraction of voxels lies inside a crop is
        set to -1 in that crop. The default 0 keeps all of them.

    Returns
    -------
    """

    if not 0 <= min_visible_fraction <= 1:
        raise ValueError(
            "min_visible_fraction must be in [0, 1], got {}".format(min_visible_fraction)
        )
    image_path = os.path.join(crops_dir, data_subset, "images/")
    instance_path = os.path.join(crops_dir, data_subset, "masks/")
    centers_path = os.path.join(crops_dir, data_subset, "centers-" + center + "/")

    if not os.path.exists(image_path):
        os.makedirs(os.path.dirname(image_path))
        print("Created new directory : {}".format(image_path))
    if not os.path.exists(instance_path):
        os.makedirs(os.path.dirname(instance_path))
        print("Created new directory : {}".format(instance_path))
    if not os.path.exists(centers_path):
        os.makedirs(os.path.dirname(centers_path))
        print("Created new directory : {}".format(centers_path))

    instance = tifffile.imread(inst).astype(np.int32)
    image = tifffile.imread(im).astype(float)

    if norm == "min-max-percentile":
        image = normalize_min_max_percentile(image, 1, 99.8, axis=(0, 1, 2))
    elif norm == "mean-std":
        image = normalize_mean_std(image)
    elif norm == "absolute":
        if data_type == "8-bit":
            if normalization_factor is None:
                image /= 255
            else:
                image /= normalization_factor
        elif data_type == "16-bit":
            if normalization_factor is None:
                image /= 65535
            else:
                image /= normalization_factor
    instance = fill_label_holes(instance)
    # ensure that background is mapped to 0
    instance[instance == background_id] = 0
    # decided on the full-resolution image, before any down-sampling and padding
    unknown = unknown_extent_ids(instance)
    n_objects = len(np.unique(instance[instance > 0]))
    instance[np.isin(instance, unknown)] = -1
    print(
        "{}: {} of {} objects ignored (touching the image border or an "
        "unannotated region)".format(os.path.basename(im), len(unknown), n_objects)
    )

    # sometimes it helps to downsample the image and instance,
    # in order to increase the receptive field
    instance_ds = instance[
        ::uniform_ds_factor, ::uniform_ds_factor, ::uniform_ds_factor
    ]
    image_ds = image[::uniform_ds_factor, ::uniform_ds_factor, ::uniform_ds_factor]

    # but we would still like the downsampled image to be of the same
    # size as the original image, which we ensure through padding
    dz = image.shape[0] - image_ds.shape[0]
    dy = image.shape[1] - image_ds.shape[1]
    dx = image.shape[2] - image_ds.shape[2]
    pad_width = (
        (dz // 2, dz - dz // 2),
        (dy // 2, dy - dy // 2),
        (dx // 2, dx - dx // 2),
    )

    image = np.pad(image_ds, pad_width)
    instance = np.pad(instance_ds, pad_width, "constant", constant_values=0)

    d, h, w = image.shape
    instance_np = np.array(instance, copy=False)
    ids = np.unique(instance_np[instance_np > 0])
    ids_subset = np.random.choice(ids, int(fraction_max_ids * len(ids)), replace=False)
    # bounding box, size and center of every object, once for the whole image
    bboxes = find_objects(instance_np)
    sizes = np.bincount(instance_np[instance_np > 0])
    centers = object_centers_3d(instance_np, center, anisotropy_factor, speed_up)
    # loop over instances
    for j, id in enumerate(ids_subset):
        z, y, x = _object_coords(instance_np, bboxes[id - 1], id)
        zm, ym, xm = np.mean(z), np.mean(y), np.mean(x)
        kk = int(np.clip(zm - crop_size_z / 2, 0, d - crop_size_z))
        jj = int(np.clip(ym - crop_size_y / 2, 0, h - crop_size_y))
        ii = int(np.clip(xm - crop_size_x / 2, 0, w - crop_size_x))

        if image[
            kk : kk + crop_size_z, jj : jj + crop_size_y, ii : ii + crop_size_x
        ].shape == (crop_size_z, crop_size_y, crop_size_x):
            im_crop = image[
                kk : kk + crop_size_z, jj : jj + crop_size_y, ii : ii + crop_size_x
            ]
            instance_crop = instance_np[
                kk : kk + crop_size_z, jj : jj + crop_size_y, ii : ii + crop_size_x
            ]
            visible = np.bincount(instance_crop[instance_crop > 0])
            present = np.flatnonzero(visible)
            too_small = present[visible[present] < min_visible_fraction * sizes[present]]
            if len(too_small):
                instance_crop = instance_crop.copy()
                instance_crop[np.isin(instance_crop, too_small)] = -1
                present = np.setdiff1d(present, too_small)
            centers_crop = {
                i: np.subtract(centers[i], (kk, jj, ii)) for i in present.tolist()
            }
            name = os.path.basename(im)[:-4] + "_{:03d}".format(j)
            tifffile.imwrite(image_path + name + ".tif", im_crop)
            if rle_encode:
                encode(instance_path + name + ".csv", instance_crop.astype(np.int32))
            else:
                tifffile.imwrite(
                    instance_path + name + ".tif", instance_crop.astype(np.int32)
                )
            write_centers(centers_path + name + ".csv", centers_crop)


def process_one_hot(
    im,
    inst,
    crops_dir,
    data_subset,
    crop_size,
    center,
    one_hot=True,
    norm="min-max-percentile",
    data_type="8-bit",
    normalization_factor=None,
    fraction_max_ids=1.0,
    rle_encode=False,
):
    """Entry function which generates 2D crops from 2D images (one_hot is True)

    Parameters
    ----------
    im: numpy array
        raw image
    inst: numpy array
        label mask
    crops_dir: str
        Path to where the crops are saved
    data_subset: str
        Set equal to one of `train` or `val`
    crop_size: int
        Height and Width of crop
    center: str
        Set equal to one of `centroid`, `medoid` or `approximate-medoid`
    one_hot: bool
        If label masks are available in one-hot encoded fashion,
        set `one_hot` equal to True
    norm: str
        Set equal to one of `min-max-percentile` or `absolute` or `mean-std`
    data_type: str
        Set equal to `8-bit` or `16-bit`
    normalization_factor: int
        In case, norm is set equal to `absolute`,
        then the image intensities are divided by the `normalization_factor`
    fraction_max_ids: float, between 0 and 1.0
        If set equal to a value less than 1.0,
        then only that fraction of ids are processed are used to make crops
    rle_encode: bool
        If set equal to True, the label masks are saved as csv files
    Returns
    -------
    """

    image_path = os.path.join(crops_dir, data_subset, "images/")
    instance_path = os.path.join(crops_dir, data_subset, "masks/")
    center_image_path = os.path.join(crops_dir, data_subset, "center-" + center + "/")

    try:
        os.makedirs(os.path.dirname(image_path))
        os.makedirs(os.path.dirname(instance_path))
        os.makedirs(os.path.dirname(center_image_path))
    except FileExistsError:
        pass

    instance = tifffile.imread(inst).astype(np.int32)
    image = tifffile.imread(im).astype(float)

    if norm == "min-max-percentile":
        image = normalize_min_max_percentile(image, 1, 99.8, axis=(0, 1))
    elif norm == "mean-std":
        image = normalize_mean_std(image)
    elif norm == "absolute":
        if data_type == "8-bit":
            if normalization_factor is None:
                image /= 255
            else:
                image /= normalization_factor
        elif data_type == "16-bit":
            if normalization_factor is None:
                image /= 65535
            else:
                image /= normalization_factor
    instance = fill_label_holes(instance)

    h, w = image.shape
    instance_np = np.array(instance, copy=False)

    ids = np.arange(instance.shape[0])

    # loop over instances
    ids_subset = np.random.choice(ids, int(fraction_max_ids * len(ids)), replace=False)
    for j, id in enumerate(ids_subset):
        y, x = np.where(instance_np[id] == 1)
        ym, xm = np.mean(y), np.mean(x)

        jj = int(np.clip(ym - crop_size / 2, 0, h - crop_size))
        ii = int(np.clip(xm - crop_size / 2, 0, w - crop_size))

        if (
            image[jj : jj + crop_size, ii : ii + crop_size].shape
            == (crop_size, crop_size)
            and np.sum(instance_np[id, jj : jj + crop_size, ii : ii + crop_size]) > 0
        ):
            im_crop = image[jj : jj + crop_size, ii : ii + crop_size]
            instance_crop = instance_np[:, jj : jj + crop_size, ii : ii + crop_size]
            center_image_crop = generate_center_image(
                instance_crop, center, ids, one_hot
            )
            instance_crop_sparse = sparsify(instance_crop)
            tifffile.imwrite(
                image_path + os.path.basename(im)[:-4] + "_{:03d}.tif".format(j),
                im_crop,
            )
            if rle_encode:
                encode(
                    instance_path + os.path.basename(im)[:-4] + "_{:03d}.csv".format(j),
                    instance_crop_sparse,
                    one_hot=True,
                )
                encode(
                    center_image_path
                    + os.path.basename(im)[:-4]
                    + "_{:03d}.csv".format(j),
                    center_image_crop,
                    one_hot=False,
                )
            else:
                tifffile.imwrite(
                    instance_path + os.path.basename(im)[:-4] + "_{:03d}.tif".format(j),
                    instance_crop_sparse,
                )
                tifffile.imwrite(
                    center_image_path
                    + os.path.basename(im)[:-4]
                    + "_{:03d}.tif".format(j),
                    center_image_crop,
                )


def process_3d_sliced(
    im,
    inst,
    crops_dir,
    data_subset,
    crop_size_x,
    crop_size_y,
    crop_size_z,
    center,
    one_hot=False,
    anisotropy_factor=1.0,
    norm="min-max-percentile",
    data_type="8-bit",
    normalization_factor=None,
    fraction_max_ids=0.01,
    rle_encode=False,
    background_id=0,
):
    """
    Processes the actual images and corresponding GT label masks
    to generate crops of size `crop-size`.
    Here each volumetric (3D) image is processed sliced-wise
    to generate 2D crops in XY, YZ and ZX dimensions.

    Parameters
    ----------
    im: numpy array
        Raw image which must be processed (segmented)
    inst: numpy array
        Corresponding instance mask which contains objects
        present in a one-hot encoded style (DYX)
    crops_dir: string
        Indicates the path where the crops should be saved
    crop_size_x: int
        Length of the crop along the x dimension
    crop_size_y: int
        Length of the crop along the y dimension
    crop_size_z: int
        Length of the crop along the z dimension
    center: string,
        One of `centroid`, `approximate-medoid` or `medoid`
    one_hot: boolean
        If True,  each object is encoded as one in it own individual slice
        in the `inst` image and zero elsewhere.
        False, by default
    anisotropy_factor: float
            This parameter should be set equal to the ratio
            of the z pixel size to the x or y pixel size
            Here, we assume that the x or y pixel size is the same
            (If the imaging is downsampled in the z dimension,
            `anisotropy_factor` is greater than 1.0)
    norm: str
        This should be set equal to one of 'min-max-percentile',
        'mean-std' or 'absolute'
    data_type: str
        This should be set equal to one of '8-bit' or '16-bit'
        This only comes into play if norm is set equal to 'absolute'
    normalization_factor: int, None by default
        This can be set equal to any arbitrary value
        If not set, then for '8-bit' images, it is taken as 255
        and for '16-bit' images, it is taken as 65535
        This only comes into play if norm is set equal to 'absolute'
    fraction_max_ids: float, between 0 and 1.0
        This can be set to a small value in case one doesn't wish
        to produce 2D object centred crops from all objects
        but only a fraction of objects
    rle_encode: bool
        If true, then label masks for crops are not saved as tiffs
        but as csv files (in a run-length encoded fashion)
    background_id: int
        The label id which corresponds to the background
        This is sset equal to 0 by default
    Returns
        -------
    """

    image_path = os.path.join(crops_dir, data_subset, "images/")
    instance_path = os.path.join(crops_dir, data_subset, "masks/")
    center_image_path = os.path.join(crops_dir, data_subset, "center-" + center + "/")

    if not os.path.exists(image_path):
        os.makedirs(os.path.dirname(image_path))
        print("Created new directory : {}".format(image_path))
    if not os.path.exists(instance_path):
        os.makedirs(os.path.dirname(instance_path))
        print("Created new directory : {}".format(instance_path))
    if not os.path.exists(center_image_path):
        os.makedirs(os.path.dirname(center_image_path))
        print("Created new directory : {}".format(center_image_path))

    instance = tifffile.imread(inst).astype(np.int32)
    image = tifffile.imread(im).astype(float)
    if norm == "min-max-percentile":
        image = normalize_min_max_percentile(image, 1, 99.8, axis=(0, 1, 2))
    elif norm == "mean-std":
        image = normalize_mean_std(image)
    elif norm == "absolute":
        if data_type == "8-bit":
            if normalization_factor is None:
                image /= 255
            else:
                image /= normalization_factor
        elif data_type == "16-bit":
            if normalization_factor is None:
                image /= 65535
            else:
                image /= normalization_factor
    instance = fill_label_holes(instance)

    # upsample
    image = zoom(image, (anisotropy_factor, 1, 1), order=0)
    instance = zoom(instance, (anisotropy_factor, 1, 1), order=0)

    d, h, w = image.shape
    instance_np = np.array(instance, copy=False)

    object_mask = instance_np > background_id
    # ensure that background is mapped to 0
    instance_np[instance_np == background_id] = 0
    ids = np.unique(instance_np[object_mask])
    ids = ids[ids != 0]

    # loop over instances
    ids_subset = np.random.choice(
        ids, int(np.ceil(fraction_max_ids * len(ids))), replace=False
    )
    for id in ids_subset:
        z, y, x = np.where(instance_np == id)
        zm, ym, xm = np.mean(z), np.mean(y), np.mean(x)
        kk = int(np.clip(zm - crop_size_z / 2, 0, d - crop_size_z))
        jj = int(np.clip(ym - crop_size_y / 2, 0, h - crop_size_y))
        ii = int(np.clip(xm - crop_size_x / 2, 0, w - crop_size_x))

        # ZY
        for x in range(ii, ii + crop_size_x, int(np.ceil(anisotropy_factor))):
            if image[kk : kk + crop_size_z, jj : jj + crop_size_y, x].shape == (
                crop_size_z,
                crop_size_y,
            ):
                im_crop = image[kk : kk + crop_size_z, jj : jj + crop_size_y, x]
                instance_crop = instance_np[
                    kk : kk + crop_size_z, jj : jj + crop_size_y, x
                ]
                if np.any(instance_crop > 0):  # shouldn't be only background
                    center_image_crop = generate_center_image(
                        instance_crop, center, ids, one_hot=one_hot
                    )
                    tifffile.imwrite(
                        image_path
                        + os.path.basename(im)[:-4]
                        + "_{:03d}".format(id)
                        + "_{:03d}".format(x)
                        + "_ZY.tif",
                        im_crop,
                    )
                    if rle_encode:
                        encode(
                            instance_path
                            + os.path.basename(im)[:-4]
                            + "_{:03d}".format(id)
                            + "_{:03d}".format(x)
                            + "_ZY.csv",
                            instance_crop.astype(np.int32),
                        )
                        encode(
                            center_image_path
                            + os.path.basename(im)[:-4]
                            + "_{:03d}".format(id)
                            + "_{:03d}".format(x)
                            + "_ZY.csv",
                            center_image_crop,
                        )
                    else:
                        tifffile.imwrite(
                            instance_path
                            + os.path.basename(im)[:-4]
                            + "_{:03d}".format(id)
                            + "_{:03d}".format(x)
                            + "_ZY.tif",
                            instance_crop.astype(np.int32),
                        )
                        tifffile.imwrite(
                            center_image_path
                            + os.path.basename(im)[:-4]
                            + "_{:03d}".format(id)
                            + "_{:03d}".format(x)
                            + "_ZY.tif",
                            center_image_crop,
                        )

        # YX
        for z in range(kk, kk + crop_size_z, int(np.ceil(anisotropy_factor))):
            if image[z, jj : jj + crop_size_y, ii : ii + crop_size_x].shape == (
                crop_size_y,
                crop_size_x,
            ):
                im_crop = image[z, jj : jj + crop_size_y, ii : ii + crop_size_x]
                instance_crop = instance_np[
                    z, jj : jj + crop_size_y, ii : ii + crop_size_x
                ]
                if np.any(instance_crop > 0):
                    center_image_crop = generate_center_image(
                        instance_crop, center, ids, one_hot=one_hot
                    )
                    tifffile.imwrite(
                        image_path
                        + os.path.basename(im)[:-4]
                        + "_{:03d}".format(id)
                        + "_{:03d}".format(z)
                        + "_YX.tif",
                        im_crop,
                    )
                    if rle_encode:
                        encode(
                            instance_path
                            + os.path.basename(im)[:-4]
                            + "_{:03d}".format(id)
                            + "_{:03d}".format(z)
                            + "_YX.csv",
                            instance_crop.astype(np.int32),
                        )
                        encode(
                            center_image_path
                            + os.path.basename(im)[:-4]
                            + "_{:03d}".format(id)
                            + "_{:03d}".format(z)
                            + "_YX.csv",
                            center_image_crop,
                        )
                    else:
                        tifffile.imwrite(
                            instance_path
                            + os.path.basename(im)[:-4]
                            + "_{:03d}".format(id)
                            + "_{:03d}".format(z)
                            + "_YX.tif",
                            instance_crop.astype(np.int32),
                        )
                        tifffile.imwrite(
                            center_image_path
                            + os.path.basename(im)[:-4]
                            + "_{:03d}".format(id)
                            + "_{:03d}".format(z)
                            + "_YX.tif",
                            center_image_crop,
                        )

        # XZ
        for y in range(jj, jj + crop_size_y, int(np.ceil(anisotropy_factor))):
            if image[kk : kk + crop_size_z, y, ii : ii + crop_size_x].shape == (
                crop_size_z,
                crop_size_x,
            ):
                im_crop = np.transpose(
                    image[kk : kk + crop_size_z, y, ii : ii + crop_size_x]
                )
                instance_crop = np.transpose(
                    instance_np[kk : kk + crop_size_z, y, ii : ii + crop_size_x]
                )
                if np.any(instance_crop > 0):
                    center_image_crop = generate_center_image(
                        instance_crop, center, ids, one_hot=one_hot
                    )
                    tifffile.imwrite(
                        image_path
                        + os.path.basename(im)[:-4]
                        + "_{:03d}".format(id)
                        + "_{:03d}".format(y)
                        + "_XZ.tif",
                        im_crop,
                    )
                    if rle_encode:
                        encode(
                            instance_path
                            + os.path.basename(im)[:-4]
                            + "_{:03d}".format(id)
                            + "_{:03d}".format(y)
                            + "_XZ.csv",
                            instance_crop.astype(np.int32),
                        )
                        encode(
                            center_image_path
                            + os.path.basename(im)[:-4]
                            + "_{:03d}".format(id)
                            + "_{:03d}".format(y)
                            + "_XZ.csv",
                            center_image_crop,
                        )
                    else:
                        tifffile.imwrite(
                            instance_path
                            + os.path.basename(im)[:-4]
                            + "_{:03d}".format(id)
                            + "_{:03d}".format(y)
                            + "_XZ.tif",
                            instance_crop.astype(np.int32),
                        )
                        tifffile.imwrite(
                            center_image_path
                            + os.path.basename(im)[:-4]
                            + "_{:03d}".format(id)
                            + "_{:03d}".format(y)
                            + "_XZ.tif",
                            center_image_crop,
                        )


def process_3d_ilp(
    im,
    inst,
    crops_dir,
    data_subset,
    crop_size_x,
    crop_size_y,
    center,
    one_hot=False,
    norm="min-max-percentile",
    data_type="8-bit",
    normalization_factor=None,
    fraction_max_ids=0.10,
    rle_encode=False,
    background_id=0,
):
    """
    Processes the actual images and corresponding GT label masks
    to generate crops of size `crop-size`.
    Here each volumetric (3D) image is processed sliced-wise
    to generate 2D crops in XY dimensions.

    Parameters
    ----------
    im: numpy array
        Raw image which must be processed (segmented)
    inst: numpy array
        Corresponding instance mask which contains objects present
        in a one-hot encoded style (DYX)
    crops_dir: string
        Indicates the path where the crops should be saved
    crop_size_y: int
        Height of the crop in the y dimension
    crop_size_x: int
        Width of the crop in the x dimension
    center: string,
        One of `centroid`, `approximate-medoid` or `medoid`
    norm: boolean
        Setting this to True would perfom min-max normalization
        on the raw image prior to cropping them
        False by default
    one_hot: boolean
        If True,  each object is encoded as one in it own individual slice
        in the `inst` image and zero elsewhere.
        False, by default
    data_type: str
        This should be set equal to one of '8-bit' or '16-bit'
        This only comes into play if norm is set equal to 'absolute'
    normalization_factor: int, None by default
        This can be set equal to any arbitrary value
        If not set, then for '8-bit' images, it is taken as 255
        and for '16-bit' images, it is taken as 65535
        This only comes into play if norm is set equal to 'absolute'
    fraction_max_ids: float, between 0 and 1.0
        This can be set to a small value in case one doesn't wish to produce
        2D object centred crops from all objects
        but only a fraction of objects
    rle_encode: bool
        If true, then label masks for crops are not saved as tiffs
        but as csv files (in a run-length encoded fashion)
    background_id: int
        The label id which corresponds to the background
        This is sset equal to 0 by default
    Returns
        -------
    """

    image_path = os.path.join(crops_dir, data_subset, "images/")
    instance_path = os.path.join(crops_dir, data_subset, "masks/")
    center_image_path = os.path.join(crops_dir, data_subset, "center-" + center + "/")

    if not os.path.exists(image_path):
        os.makedirs(os.path.dirname(image_path))
        print("Created new directory : {}".format(image_path))
    if not os.path.exists(instance_path):
        os.makedirs(os.path.dirname(instance_path))
        print("Created new directory : {}".format(instance_path))
    if not os.path.exists(center_image_path):
        os.makedirs(os.path.dirname(center_image_path))
        print("Created new directory : {}".format(center_image_path))

    instance = tifffile.imread(inst).astype(np.int32)
    image = tifffile.imread(im).astype(float)
    if norm == "min-max-percentile":
        image = normalize_min_max_percentile(image, 1, 99.8, axis=(0, 1, 2))
    elif norm == "mean-std":
        image = normalize_mean_std(image)
    elif norm == "absolute":
        if data_type == "8-bit":
            if normalization_factor is None:
                image /= 255
            else:
                image /= normalization_factor
        elif data_type == "16-bit":
            if normalization_factor is None:
                image /= 65535
            else:
                image /= normalization_factor
    instance = fill_label_holes(instance)

    d, h, w = image.shape
    instance_np = np.array(instance, copy=False)

    for z in tqdm(range(image.shape[0]), position=0, leave=True):
        object_mask = instance_np[z] > background_id
        # ensure that background is mapped to 0
        instance_np[z][instance_np[z] == background_id] = 0
        ids = np.unique(instance_np[z][object_mask])
        ids = ids[ids != 0]
        ids_subset = np.random.choice(
            ids, int(fraction_max_ids * len(ids)), replace=False
        )
        for id in ids_subset:
            y, x = np.where(instance_np[z] == id)
            ym, xm = np.mean(y), np.mean(x)
            jj = int(np.clip(ym - crop_size_y / 2, 0, h - crop_size_y))
            ii = int(np.clip(xm - crop_size_x / 2, 0, w - crop_size_x))
            if image[z, jj : jj + crop_size_y, ii : ii + crop_size_x].shape == (
                crop_size_y,
                crop_size_x,
            ):
                im_crop = image[z, jj : jj + crop_size_y, ii : ii + crop_size_x]
                instance_crop = instance_np[
                    z, jj : jj + crop_size_y, ii : ii + crop_size_x
                ]
                if np.any(instance_crop > 0):
                    center_image_crop = generate_center_image(
                        instance_crop, center, ids, one_hot=one_hot
                    )
                    tifffile.imwrite(
                        image_path
                        + os.path.basename(im)[:-4]
                        + "_{:03d}".format(id)
                        + "_{:03d}".format(z)
                        + "_YX.tif",
                        im_crop,
                    )
                    if rle_encode:
                        encode(
                            instance_path
                            + os.path.basename(im)[:-4]
                            + "_{:03d}".format(id)
                            + "_{:03d}".format(z)
                            + "_YX.csv",
                            instance_crop.astype(np.int32),
                        )
                        encode(
                            center_image_path
                            + os.path.basename(im)[:-4]
                            + "_{:03d}".format(id)
                            + "_{:03d}".format(z)
                            + "_YX.csv",
                            center_image_crop,
                        )
                    else:
                        tifffile.imwrite(
                            instance_path
                            + os.path.basename(im)[:-4]
                            + "_{:03d}".format(id)
                            + "_{:03d}".format(z)
                            + "_YX.tif",
                            instance_crop.astype(np.int32),
                        )
                        tifffile.imwrite(
                            center_image_path
                            + os.path.basename(im)[:-4]
                            + "_{:03d}".format(id)
                            + "_{:03d}".format(z)
                            + "_YX.tif",
                            center_image_crop,
                        )


def read_lineage(track_file):
    """Reads a Cell Tracking Challenge track file (``man_track.txt`` /
    ``res_track.txt``, lines ``id first_frame last_frame parent``).

    Returns
    -------
    dict: {track id: parent track id} for all tracks that have a parent
    """
    lineage = {}
    with open(track_file) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 4 and int(parts[3]) > 0:
                lineage[int(parts[0])] = int(parts[3])
    return lineage


def process_tracking(
    ims,
    insts,
    crops_dir,
    data_subset,
    crop_size_x,
    crop_size_y,
    center,
    crop_size_z=None,
    lineage=None,
    n_frames=2,
    norm="min-max-percentile",
    data_type="8-bit",
    normalization_factor=None,
    anisotropy_factor=1.0,
    speed_up=1.0,
    fraction_max_ids=1.0,
    background_id=0,
    name=None,
):
    """Generates crops for tracking from one time-lapse sequence (2D+t, or 3D+t if
    `crop_size_z` is given). One sample is written per object of every reference
    frame t >= n_frames-1: a window around the object's centroid, cut at the
    *same position* from the `n_frames` frames t-n_frames+1 ... t.

    Parameters
    ----------
    ims, insts: lists of paths (ordered in time) to the raw images and label masks.
        Label masks must carry track-consistent ids (the same object keeps its id);
        pixels labelled -1 are ignored. Daughter cells carry new ids, their parents
        are given by `lineage`.
    lineage: dict {daughter id: parent id}, or path to a Cell Tracking Challenge
        track file (see `read_lineage`). Objects whose id also exists in the previous
        frame continue that track and need no entry.
    n_frames: int
        Number of frames per sample (>= 2).
    name: str
        Prefix of the written files, default: base name of the first image.

    Other parameters are as in `process` / `process_3d`. Written layout (see
    `EmbedSeg.utils.tracking`): `images/` K x [Z]YX, `masks/` (K+1) x [Z]YX (ids of the K
    frames and a `parent` channel), `center-<center>/` K x [Z]YX.

    Returns
    -------
    list of str: the written file names
    """
    from EmbedSeg.utils.tracking import build_parent_map

    assert len(ims) == len(insts) and len(ims) >= n_frames >= 2
    if isinstance(lineage, str):
        lineage = read_lineage(lineage)
    ndim = 2 if crop_size_z is None else 3
    sizes = (crop_size_y, crop_size_x) if ndim == 2 else (crop_size_z, crop_size_y, crop_size_x)
    name = name or os.path.splitext(os.path.basename(ims[0]))[0]
    image_path = os.path.join(crops_dir, data_subset, "images")
    instance_path = os.path.join(crops_dir, data_subset, "masks")
    center_path = os.path.join(crops_dir, data_subset, "center-" + center)
    for p in (image_path, instance_path, center_path):
        os.makedirs(p, exist_ok=True)

    frames, instances = [], []
    for im, inst in zip(ims, insts):
        image = tifffile.imread(im).astype(float)
        instance = fill_label_holes(tifffile.imread(inst).astype(np.int32))
        assert image.ndim == ndim and instance.shape == image.shape
        if norm == "min-max-percentile":
            image = normalize_min_max_percentile(image, 1, 99.8, axis=tuple(range(ndim)))
        elif norm == "mean-std":
            image = normalize_mean_std(image)
        elif norm == "absolute":
            image /= normalization_factor or (255 if data_type == "8-bit" else 65535)
        # background -> 0, ignore label (-1) is kept
        instance = np.where(instance < 0, -1, np.where(instance > background_id, instance, 0))
        frames.append(image.astype(np.float32))
        instances.append(instance.astype(np.int32))
    if max(int(i.max()) for i in instances) > np.iinfo(np.int16).max:
        raise ValueError("ids above 32767 are not supported, relabel the sequence first")

    written = []
    for t in range(n_frames - 1, len(frames)):
        window = range(t - n_frames + 1, t + 1)
        inst_t = instances[t]
        ids = np.unique(inst_t[inst_t > 0])
        subset = np.random.choice(ids, int(fraction_max_ids * len(ids)), replace=False)
        for j, id in enumerate(subset):
            coords = np.where(inst_t == id)
            starts = tuple(
                int(np.clip(np.mean(c) - s / 2, 0, dim - s))
                for c, s, dim in zip(coords, sizes, inst_t.shape)
            )
            sl = tuple(slice(a, a + s) for a, s in zip(starts, sizes))
            if inst_t[sl].shape != sizes:
                continue  # image smaller than the crop
            inst_crops = np.stack([instances[k][sl] for k in window])
            centers = []
            for ic in inst_crops:
                cids = np.unique(ic[ic > 0])
                if ndim == 2:
                    centers.append(generate_center_image(ic, center, cids, False))
                else:
                    centers.append(
                        generate_center_image_3d(ic, center, cids, False, anisotropy_factor, speed_up)
                    )
            parent = build_parent_map(inst_crops[-1], inst_crops[-2], lineage)
            masks = np.concatenate([inst_crops, parent[None].astype(np.int32)], 0)
            fname = "{}_t{:04d}_{:03d}.tif".format(name, t, j)
            tifffile.imwrite(os.path.join(image_path, fname), np.stack([frames[k][sl] for k in window]))
            tifffile.imwrite(os.path.join(instance_path, fname), masks.astype(np.int32))
            tifffile.imwrite(os.path.join(center_path, fname), np.stack(centers).astype(np.uint8))
            written.append(fname)
    return written
