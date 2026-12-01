import collections

import numpy as np
import torch
from torchvision.transforms import transforms as T


class RandomRotationsAndFlips(T.RandomRotation):
    """
    A class used to represent Random Rotations and Flips for Augmenting
    2D Image Data

    ...

    Attributes
    ----------
    keys : dictionary
        keys include `instance`, `label`, `center-image`
        See `TwoDimensionalDataset.py`
    one_hot : bool
        Should be set to True, if the GT label masks are present
        in a one-hot encoded fashion

    Methods
    -------
    __call__: Returns rotated or flipped image, instance label mask and
    center image

    """

    def __init__(self, keys=[], one_hot=False, *args, **kwargs):
        """
        Parameters
        ----------
        keys : dictionary
            keys include `instance`, `label`, `center-image`
            See `TwoDimensionalDataset.py`
        one_hot : bool
            Should be set to True, if the GT label masks are present in a
            one-hot encoded fashion

        """

        super().__init__(*args, **kwargs)
        self.keys = keys
        self.one_hot = one_hot

    def __call__(self, sample):
        """
        Parameters
        ----------
        sample

        Returns
        ----------
        sample

        """

        self.get_params(self.degrees)
        times = np.random.choice(4)
        flip = np.random.choice(2)

        for idx, k in enumerate(self.keys):
            assert k in sample
            if self.one_hot and k == "instance":
                temp = np.ascontiguousarray(np.rot90(sample[k], times, (2, 3)))
            else:
                temp = np.ascontiguousarray(np.rot90(sample[k], times, (1, 2)))
            if flip == 0:
                sample[k] = temp
            else:
                if self.one_hot and k == "instance":
                    sample[k] = np.ascontiguousarray(
                        np.flip(temp, axis=2)
                    )  # flip about D - axis
                else:
                    sample[k] = np.ascontiguousarray(
                        np.flip(temp, axis=1)
                    )  # flip about Y - axis
        return sample


def transform_points(points, shape, axes, k, flip_axis=None):
    """Apply `np.rot90(array, k, axes)`, then `np.flip(array, flip_axis)`, to
    voxel coordinates `points` (N, ndim) of an array of size `shape`.

    Points may lie outside of the array.
    """
    points = np.array(points, copy=True)
    shape = list(shape)
    a, b = axes
    for _ in range(k % 4):
        old_a = points[:, a].copy()
        points[:, a] = shape[b] - 1 - points[:, b]
        points[:, b] = old_a
        shape[a], shape[b] = shape[b], shape[a]
    if flip_axis is not None:
        points[:, flip_axis] = shape[flip_axis] - 1 - points[:, flip_axis]
    return points


class RandomRotationsAndFlips_3d(T.RandomRotation):
    """
    A class used to represent Random Rotations and Flips for Augmenting
    3D Image Data

    ...

    Attributes
    ----------
    keys : dictionary
        keys include `instance`, `label`, `center-image`
        See `ThreeDimensionalDataset.py`
    one_hot : bool
        Should be set to True, if the GT label masks are present in a one-hot
        encoded fashion
        Not applicable to 3D. This parameter will be deprecated in a future release

    Methods
    -------
    __call__: Returns rotated or flipped image, instance label mask and
    center image

    """

    def __init__(self, keys=[], one_hot=False, *args, **kwargs):
        """
        Parameters
        ----------
        keys : dictionary
            keys include `instance`, `label`, `center-image`
            See `ThreeDimensionalDataset.py`
        one_hot : bool
            Should be set to True, if the GT label masks are present
            in a one-hot encoded fashion
            Not applicable to 3D. This parameter will be deprecated
            in a future release

        """

        super().__init__(*args, **kwargs)
        self.keys = keys
        self.one_hot = one_hot

    def __call__(self, sample):
        """
        Parameters
        ----------
        sample

        Returns
        ----------
        sample

        """
        self.get_params(self.degrees)
        times = np.random.choice(4)
        flip = np.random.choice(2)
        dir_rot = np.random.choice(3)
        dir_flip = np.random.choice(3)

        # center coordinates replace the center image (see EmbedSeg.utils.centers)
        keys = [k for k in self.keys if not (k == "center_image" and "centers" in sample)]
        if "centers" in sample:
            shape = sample[keys[0]].shape[1:]  # ZYX, before transforming
            # the same operations as on the images below, as spatial axes
            rotations, axes = ((2 * times, (0, 1)), (times, (1, 2)), (2 * times, (2, 0)))[
                dir_rot
            ]
            sample["centers"] = transform_points(
                sample["centers"], shape, axes, rotations, dir_flip if flip else None
            )

        for idx, k in enumerate(keys):
            assert k in sample
            if dir_rot == 0:  # rotate about ZY
                temp = np.ascontiguousarray(np.rot90(sample[k], 2 * times, (1, 2)))
            elif dir_rot == 1:  # rotate about YX
                temp = np.ascontiguousarray(np.rot90(sample[k], times, (2, 3)))
            elif dir_rot == 2:  # rotate about ZX
                temp = np.ascontiguousarray(np.rot90(sample[k], 2 * times, (3, 1)))

            if flip == 0:
                sample[k] = temp
            else:
                if dir_flip == 0:
                    sample[k] = np.ascontiguousarray(np.flip(temp, axis=1))  # Z
                elif dir_flip == 1:
                    sample[k] = np.ascontiguousarray(np.flip(temp, axis=2))  # Y
                elif dir_flip == 2:
                    sample[k] = np.ascontiguousarray(np.flip(temp, axis=3))  # X

        return sample


class ToTensorFromNumpy(object):
    """
    A class used to convert numpy arrays to PyTorch tensors

    ...

    Attributes
    ----------
    keys : dictionary
        keys include `instance`, `label`, `center-image`, `image`
    type : str

    normalization_factor: float

    Methods
    -------
    __call__: Returns Pytorch Tensors

    """

    def __init__(self, keys=[], type="float", normalization_factor=1.0):
        if isinstance(type, collections.abc.Iterable):
            assert len(keys) == len(type)

        self.keys = keys
        self.type = type
        self.normalization_factor = normalization_factor

    def __call__(self, sample):
        for idx, k in enumerate(self.keys):
            # assert (k in sample)

            t = self.type
            if isinstance(t, collections.abc.Iterable):
                t = t[idx]
            if k in sample:
                if k == "image":  # image
                    sample[k] = (
                        torch.from_numpy(sample[k].astype("float32"))
                        .float()
                        .div(self.normalization_factor)
                    )
                elif k == "instance" or k == "label":
                    sample[k] = torch.from_numpy(
                        sample[k]
                    )  # np.int16 to torch.int16 or short
                elif k in (
                    "center-image",
                    "center_image",
                    "center_image_prev",
                    "instance_prev",
                    "parent",
                    "division",
                ):
                    # np.bool to torch.Bool, np.int16 to torch.int16 etc.
                    sample[k] = torch.from_numpy(sample[k])
        return sample


def get_transform(transforms):
    transform_list = []

    for tr in transforms:
        name = tr["name"]
        opts = tr["opts"]

        transform_list.append(globals()[name](**opts))

    return T.Compose(transform_list)
