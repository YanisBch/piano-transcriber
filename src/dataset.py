from torchvision.io import decode_image
import numpy as np
from torch import Tensor
from torch.utils.data import Dataset


class AudioDataset(Dataset):
    def __init__(self, cqt_path: str, midi_matrix_path: str, sampling_rate: int = 16000, hop_length: int=512, time_segment: int=10):
        
        self.cqt_matrix = np.load(cqt_path)
        self.midi_matrix = np.load(midi_matrix_path)
        self.sampling_rate = sampling_rate
        self.hop_length = hop_length
        self.time_segment = time_segment

        min_columns = min(self.cqt_matrix.shape[1], self.midi_matrix.shape[1])
        
        self.cqt_matrix = self.cqt_matrix[:, :min_columns]
        self.midi_matrix = self.midi_matrix[:, :min_columns]

    def __len__(self):
        return int(self.cqt_matrix.shape[1]/((self.sampling_rate/self.hop_length)*self.time_segment))

    def __getitem__(self, idx):
        start_col = idx * int((self.sampling_rate/self.hop_length)*self.time_segment)
        end_col = start_col + int((self.sampling_rate/self.hop_length)*self.time_segment)
            
        segment_cqt = Tensor(self.cqt_matrix[:,start_col:end_col])
        segment_midi = Tensor(self.midi_matrix[:,start_col:end_col])
        
        return segment_cqt, segment_midi
            
test = AudioDataset("data/processed/audio_cqt/track01_cqt.npy", "data/processed/midi_matrix/matrix.npy")

print(test.__getitem__(0))
            