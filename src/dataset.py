from torchvision.io import decode_image
import numpy as np
from torch import Tensor
from torch.utils.data import Dataset
from pathlib import Path


class AudioDataset(Dataset):
    def __init__(self, cqt_path: Path, midi_matrix_path: Path, sampling_rate: int = 16000, hop_length: int=512, time_segment: int=10):
        
        self.cqt_files = sorted(cqt_path.glob("*.npy"))
        self.midi_files = sorted(midi_matrix_path.glob("*.npy"))
        self.sampling_rate = sampling_rate
        self.hop_length = hop_length
        self.time_segment = time_segment
        self.frames_per_segment = int(np.ceil((sampling_rate/hop_length)*time_segment))
        self.index_map = []
        
        i = 0
        segment_index_start = 0
        segment_index_end = 0
        for cqt_file, midi_file in zip(self.cqt_files, self.midi_files):
            load_cqt = np.load(cqt_file, mmap_mode='r')
            load_midi = np.load(midi_file, mmap_mode='r')
            nb_columns_min = min(load_cqt.shape[1], load_midi.shape[1])
            
            segment_index_end += int(nb_columns_min/self.frames_per_segment)
            self.index_map.append((i, segment_index_start, segment_index_end-1))
            
            segment_index_start = segment_index_end
            i += 1

        
        # On stocke l'index de fin des segments et de debut pour que le get item puisse retrouver a quel morceaux
        # Appartient l'index donné et il faut trouver le min entre midi et cqt pour qu'il n'y est 
        # pas de problème de  redimenssionnemennt
        #min_columns = min(self.cqt_matrix.shape[1], self.midi_matrix.shape[1])
        
        #self.cqt_matrix = self.cqt_matrix[:, :min_columns]
        #self.midi_matrix = self.midi_matrix[:, :min_columns]

    def __len__(self):
        return self.index_map[-1][2] + 1

    def __getitem__(self, idx):
        
        for e in self.index_map:
            if e[1] <= idx <= e[2]:
                file_cqt = self.cqt_files[e[0]]
                file_midi = self.midi_files[e[0]]
                
                load_cqt = np.load(file_cqt, mmap_mode='r')
                load_midi = np.load(file_midi, mmap_mode='r')
                
                nb_columns_min = min(load_cqt.shape[1], load_midi.shape[1])
                
                idx_redi = idx - e[1]
                start_frame = idx_redi * self.frames_per_segment
                if start_frame + self.frames_per_segment > nb_columns_min:
                    end_frame = nb_columns_min
                else:
                    end_frame = start_frame + self.frames_per_segment
                    
                break
                
        segment_cqt = Tensor(load_cqt[:,start_frame:end_frame]).unsqueeze(0)
        segment_midi = Tensor(load_midi[20:108,start_frame:end_frame])
        
        return segment_cqt, segment_midi
            