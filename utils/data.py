import os

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torch.utils.data.sampler import Sampler
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2


class ResizeToFit(A.DualTransform):
    """
    Resize image (and mask) to fit within (max_width, max_height) 
    while keeping aspect ratio. No upscaling.
    """
    def __init__(self, max_width, max_height, p=1.0):
        super().__init__(p=p)
        self.max_width = max_width
        self.max_height = max_height

    def apply(self, img, **params):
        h, w = img.shape[:2]
        scale = min(self.max_width / w, self.max_height / h)
        new_w, new_h = int(w * scale), int(h * scale)
        return cv2.resize(
            img,
            (new_w, new_h),
            interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        )

    def apply_to_mask(self, mask, **params):
        h, w = mask.shape[:2]
        scale = min(self.max_width / w, self.max_height / h)
        new_w, new_h = int(w * scale), int(h * scale)
        return cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)


class CropWeedSyntheticDataset(Dataset):
    def __init__(
            self,
            data_dirs,
            rgb_mapping,
            is_train=True,
            max_sizes=None,
            eval_img_size=(512, 512),
            train_img_size=(512, 512)):
        """
        Args:
            data_dirs (list of str): List of paths to directories each containing 'images/' and 'masks/'
            rgb_mapping (dict): Dictionary mapping RGB tuples to class indices
            is_train (bool): Whether in training mode (triggers data augmentation)
            max_sizes (int, list of int): Maximum size of smallest side of the image after resizing.
                                          When using a list, max size will be randomly selected from
                                          the values in the list.
            eval_img_size (tuple): Size to resize images/masks during evaluation
            train_img_size (tuple): Size to crop images/masks during training
        """
        self.image_paths = []
        self.mask_paths = []

        if isinstance(data_dirs, str):
            data_dirs = [data_dirs]

        for data_dir in data_dirs:
            img_dir = os.path.join(data_dir, "images")
            msk_dir = os.path.join(data_dir, "masks")

            image_filenames = sorted(os.listdir(img_dir))
            mask_filenames = sorted(os.listdir(msk_dir))

            for img_file, msk_file in zip(image_filenames, mask_filenames):
                self.image_paths.append(os.path.join(img_dir, img_file))
                self.mask_paths.append(os.path.join(msk_dir, msk_file))

        self.rgb_mapping = {
            tuple(map(int, k.split(','))): v for k, v in rgb_mapping.items()
        }
        self.is_train = is_train
        self.eval_img_size = eval_img_size
        self.max_sizes = max_sizes
        if is_train and (train_img_size is None):
            raise ValueError("train_img_size must be provided")
        self.train_img_size = train_img_size
        self.transform = self.get_transforms(is_train)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = np.array(Image.open(self.image_paths[idx]).convert("RGB"))
        mask = np.array(Image.open(self.mask_paths[idx]).convert("RGB"))
        mask = self.convert_mask(mask)

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        return image, mask.long()

    def convert_mask(self, mask_rgb):
        mask = np.zeros((mask_rgb.shape[0], mask_rgb.shape[1]), dtype=np.uint8)
        for rgb, class_idx in self.rgb_mapping.items():
            matches = np.all(mask_rgb == rgb, axis=-1)
            mask[matches] = class_idx
        return mask

    def get_transforms(self, is_train):
        if is_train:
            return A.Compose([
                A.SmallestMaxSize(max_size=self.max_sizes, p=1.0),
                A.RandomCrop(height=self.train_img_size[0], width=self.train_img_size[1], p=1.0),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.2),
                A.ShiftScaleRotate(
                    shift_limit=0.0625,
                    scale_limit=0.1,
                    rotate_limit=15,
                    p=0.3),
                A.ColorJitter(
                    brightness=0.2,
                    contrast=0.2,
                    saturation=0.2,
                    hue=0.05,
                    p=0.3),
                A.RandomBrightnessContrast(
                    brightness_limit=0.2,
                    contrast_limit=0.2,
                    p=0.3),
                A.GaussianBlur(p=0.1),
                A.GaussNoise(p=0.1),
                A.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225)),
                ToTensorV2()
            ])
        else:
            transforms = []
            if self.eval_img_size:
                transforms.extend([
                    ResizeToFit(
                        max_height=self.eval_img_size[0],
                        max_width=self.eval_img_size[1],
                        p=1.0),
                    A.PadIfNeeded(
                        min_height=self.eval_img_size[0],
                        min_width=self.eval_img_size[1],
                        p=1.0)
                ])
            transforms.extend([
                A.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225), p=1.0),
                ToTensorV2()
            ])
            return A.Compose(transforms)


class InfiniteRandomSampler(Sampler):
    """ Return random indices from [0-n) infinitely.

    Arguments:
        dset_size (int): Size of the dataset to sample.
    """
    def __init__(self, dset_size):
        self.dset_size = dset_size

    def __iter__(self):
        # Create a random number generator (optional, makes the sampling independent of the base RNG)
        rng = torch.Generator()
        seed = torch.empty((), dtype=torch.int64).random_().item()
        rng.manual_seed(seed)

        return _infinite_generator(self.dset_size, rng)

    def __len__(self):
        return float('inf')


def _infinite_generator(n, rng):
    """ Inifinitely returns a number in [0, n)."""
    while True:
        yield from torch.randperm(n, generator=rng).tolist()
