import os
import sys
import pickle
import numpy as np
from PIL import Image
from torchvision.datasets.vision import VisionDataset
from utils.tools import print_debug

class Imagenet32(VisionDataset):
    """
    Imagenet32 dataset loader with optional subsampling.
    """
    def __init__(self, root, train=True, transform=None, target_transform=None, cuda=False, sz=32, n_arrays=10, fraction=1.0):
        super(Imagenet32, self).__init__(root, transform=transform,
                                         target_transform=target_transform)
        self.base_folder = ''
        self.train = train  # training set or test set
        self.cuda = cuda

        self.data = []
        self.targets = []

        if not self.train:
            n_arrays = 1

        # Load the picked numpy arrays
        for i in range(1, 1 + n_arrays):
            if self.train:
                file_name = 'train_data_batch_' + str(i)
            else:
                file_name = 'val_data'
            file_path = os.path.join(self.root, self.base_folder, file_name)
            with open(file_path, 'rb') as f:
                if sys.version_info[0] == 2:
                    entry = pickle.load(f)
                else:
                    entry = pickle.load(f, encoding='latin1')
                self.data.append(entry['data'])
                if 'labels' in entry:
                    self.targets.extend(entry['labels'])
                else:
                    self.targets.extend(entry['fine_labels'])
        self.targets = [t - 1 for t in self.targets]
        self.data = np.vstack(self.data).reshape((-1, 3, sz, sz))

        # --- Subsample data if fraction < 1.0 ---
        if fraction < 1.0:
            n_total = self.data.shape[0]
            n_sample = int(n_total * fraction)
            indices = np.random.choice(n_total, n_sample, replace=False)
            self.data = self.data[indices]
            self.targets = [self.targets[i] for i in indices]

        if self.cuda:
            import torch
            self.data = torch.FloatTensor(self.data).cuda()
        else:
            self.data = self.data.transpose((0, 2, 3, 1))

    def __getitem__(self, index):
        img, target = self.data[index], self.targets[index]
        if self.cuda:
            img = self.transform(img)
            return img, target
        img = Image.fromarray(img)
        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return img, target

    def __len__(self):
        return len(self.data)
