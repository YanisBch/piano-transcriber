from torchvision.io import decode_image
import numpy as np
from torch import Tensor
from torch.utils.data import Dataset
from pathlib import Path


class AudioDataset(Dataset):
    """
    Personalised Pytorch Dataset cutting and load CQT and MIDI in fixed temporal segment 
    """
    def __init__(self, cqt_path: Path, midi_matrix_path: Path, sampling_rate: int = 16000, hop_length: int=512, time_segment: int=10):
        
        # Obtain all files from a directory
        self.cqt_files = [np.load(f) for f in sorted(cqt_path.glob("*.npy"))]
        self.midi_files = [np.load(f) for f in sorted(midi_matrix_path.glob("*.npy"))]
        self.sampling_rate = sampling_rate
        self.hop_length = hop_length
        self.time_segment = time_segment
        # Calculate number of frames for a duration (10s = 313 frames)
        self.frames_per_segment = int(np.ceil((sampling_rate/hop_length)*time_segment))
        self.index_map = []
        
        
        i = 0
        # Indexing index map to obtain cutting by segment and files
        for cqt_file, midi_file in zip(self.cqt_files, self.midi_files):
            nb_columns_min = min(cqt_file.shape[1], midi_file.shape[1])
            
            num_segments = nb_columns_min // self.frames_per_segment
            for j in range(num_segments):
                start_frame = j * self.frames_per_segment
                end_frame = start_frame + self.frames_per_segment
                self.index_map.append((i, start_frame, end_frame))
            
            i += 1

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        
        file_idx, start_frame, end_frame = self.index_map[idx]
                
        segment_cqt = Tensor(self.cqt_files[file_idx][:,start_frame:end_frame]).unsqueeze(0)
        segment_midi = Tensor(self.midi_files[file_idx][20:108,start_frame:end_frame])
        
        # Binary of matrices
        segment_midi = ((segment_midi > 0).float().squeeze())
        
        return segment_cqt, segment_midi
            
test = AudioDataset(Path("data/processed/audio_cqt"), Path("data/processed/midi_matrix"))