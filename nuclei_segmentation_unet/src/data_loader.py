import os
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class NucleiDataset(Dataset):
    """
    Custom Dataset for nuclei segmentation.
    Loads images and masks from folder structure created by Data Science Bowl 2018.
    """
    def __init__(self, base_dir, ids, image_size=128):
        self.base_dir = base_dir
        self.ids = ids
        self.image_size = image_size

        self.img_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])
        self.mask_transform = transforms.Compose([
            transforms.Resize((image_size, image_size), interpolation=Image.NEAREST),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        image_id = self.ids[idx]
        image_dir = os.path.join(self.base_dir, image_id, "images")
        mask_dir = os.path.join(self.base_dir, image_id, "masks")

        # Load image
        image_path = os.path.join(image_dir, os.listdir(image_dir)[0])
        image = np.array(Image.open(image_path).convert("RGB"))

        # Combine all masks
        mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)
        for m in os.listdir(mask_dir):
            mask_path = os.path.join(mask_dir, m)
            m_img = np.array(Image.open(mask_path))
            mask = np.maximum(mask, m_img)

        image = self.img_transform(Image.fromarray(image))
        mask = self.mask_transform(Image.fromarray(mask))
        return image, mask
