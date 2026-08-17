import os
import pandas as pd
from torchvision.io import decode_image
import numpy as np

class AudioDataset(Dataset):
    def __init__(self, cqt_path, midi_matrix_path):
        self.cqt_matrix = np.load(cqt_path)
        self.midi_matrix = np.load(midi_matrix_path)

    def __len__(self):
        return len(self.img_labels)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.img_labels.iloc[idx, 0])
        image = decode_image(img_path)
        label = self.img_labels.iloc[idx, 1]
        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            label = self.target_transform(label)
        return image, label