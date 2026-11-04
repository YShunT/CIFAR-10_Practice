import pickle
import tarfile

import numpy as np
import torchvision.transforms as T
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from config import DATA_PATH, SEED, TRAIN_PARAMS, VALID_SIZE

# [0, 1] に変換してから、チュートリアルと同じく [-1, 1] に正規化する
EVAL_TRANSFORM = T.Compose([
    T.ToTensor(),
    T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

# 学習データだけ、ランダムクロップ（上下左右に最大4画素ずらす）と左右反転でデータ拡張する
# 余白が黒（0）になるよう、正規化の前にかける
TRAIN_TRANSFORM = T.Compose([
    T.ToTensor(),
    T.RandomCrop(32, padding=4),
    T.RandomHorizontalFlip(),
    T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

class CIFAR10Dataset(Dataset):
    def __init__(self, images, labels, transform):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.transform(self.images[index]), int(self.labels[index])


def load_archive():
    with tarfile.open(DATA_PATH, "r:gz") as tar:
        def load_batch(name):
            batch = pickle.load(tar.extractfile(f"cifar-10-batches-py/{name}"), encoding="bytes")
            images = batch[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
            return images, np.array(batch[b"labels"])

        train_batches = [load_batch(f"data_batch_{i}") for i in range(1, 6)]
        X_test, y_test = load_batch("test_batch")

    X_train = np.concatenate([X for X, _ in train_batches])
    y_train = np.concatenate([y for _, y in train_batches])
    return X_train, X_test, y_train, y_test


def load_data():
    X_train, X_test, y_train, y_test = load_archive()

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train,
        y_train,
        test_size=VALID_SIZE,
        random_state=SEED,
        stratify=y_train,
    )

    loader_kwargs = dict(
        batch_size=TRAIN_PARAMS["batch_size"],
        num_workers=TRAIN_PARAMS["num_workers"],
        persistent_workers=TRAIN_PARAMS["num_workers"] > 0, 
    )
    train_loader = DataLoader(CIFAR10Dataset(X_tr, y_tr, TRAIN_TRANSFORM), shuffle=True, **loader_kwargs)
    valid_loader = DataLoader(CIFAR10Dataset(X_val, y_val, EVAL_TRANSFORM), shuffle=False, **loader_kwargs)
    test_loader = DataLoader(CIFAR10Dataset(X_test, y_test, EVAL_TRANSFORM), shuffle=False, **loader_kwargs)
    return train_loader, valid_loader, test_loader
