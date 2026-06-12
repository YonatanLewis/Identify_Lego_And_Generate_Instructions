import random
from typing import Dict, Tuple

from torch.utils.data import Dataset, DataLoader
from PIL import Image
import pandas as pd
import torchvision.transforms as T
from sklearn.model_selection import train_test_split

from .config import IMAGE_SIZE, BATCH_SIZE, VAL_SPLIT, SEED

random.seed(SEED)


def _train_transform():
    # Moderate augmentation. Source images are small and upscaled,
    # so aggressive augmentation destroys the signal.
    return T.Compose([
        T.RandomResizedCrop(size=IMAGE_SIZE, scale=(0.6, 1.0), ratio=(0.75, 1.33)),
        T.RandomPerspective(distortion_scale=0.25, p=0.25),
        T.RandomHorizontalFlip(),
        T.RandomRotation(20),
        T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.05),
        T.RandomGrayscale(p=0.1),
        T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
        T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def _val_transform():
    return T.Compose([
        T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

#NOT RELLEVANT
class LegoDataset(Dataset):
    def __init__(self, df: pd.DataFrame, part2idx: Dict[str, int], color2idx: Dict[int, int], train: bool):
        self.df = df.reset_index(drop=True)
        self.part2idx = part2idx
        self.color2idx = color2idx
        self.t = _train_transform() if train else _val_transform()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int): 
        row = self.df.iloc[idx]
        img = Image.open(row.image_path).convert("RGB")
        x = self.t(img)
        part_idx = self.part2idx[str(row.part_num)]
        color_idx = self.color2idx[int(row.color_id)]
        return x, part_idx, color_idx


class LegoPartOnlyDataset(Dataset):
    def __init__(self, df: pd.DataFrame, part2idx: Dict[str, int], train: bool):
        self.df = df.reset_index(drop=True)
        self.part2idx = part2idx
        self.t = _train_transform() if train else _val_transform()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int): #getitem is used to get the item at the given index
        row = self.df.iloc[idx]
        img = Image.open(row.image_path).convert("RGB")
        x = self.t(img)
        part_idx = self.part2idx[str(row.part_num)]
        return x, part_idx


def split_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Stratified split. Drops parts with fewer than 5 images.
    counts = df["part_num"].value_counts() 
    kept = counts[counts >= 5].index
    dropped = sorted(set(df["part_num"]) - set(kept))
    if dropped:
        print(f"Dropping {len(dropped)} parts with <5 images: {dropped}")
    df = df[df["part_num"].isin(kept)]
    train_df, val_df = train_test_split(
        df, test_size=VAL_SPLIT, random_state=SEED, stratify=df["part_num"] #stratify is used to ensure that the train and val sets have the same distribution of parts
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)

#IRRELEVANT
def make_loaders(df: pd.DataFrame, part2idx, color2idx):
    train_df, val_df = split_dataframe(df)
    train_ds = LegoDataset(train_df, part2idx, color2idx, train=True)
    val_ds = LegoDataset(val_df, part2idx, color2idx, train=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False)
    return train_loader, val_loader, train_df, val_df


def make_part_only_loaders(df: pd.DataFrame, part2idx):
    train_df, val_df = split_dataframe(df)
    train_ds = LegoPartOnlyDataset(train_df, part2idx, train=True)
    val_ds = LegoPartOnlyDataset(val_df, part2idx, train=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False)
    return train_loader, val_loader, train_df, val_df
