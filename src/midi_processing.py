import numpy as np
import pretty_midi as pm
from pathlib import Path


def midi_processing(input_path: Path, output_path: Path):
    midi_data = pm.PrettyMIDI(input_path)

    # Frames per second
    fs = 16000/512

    piano_roll = midi_data.get_piano_roll(fs=fs, times=None, pedal_threshold=64)
    piano_roll_88 = piano_roll[21:109, :]

    np.save(output_path / input_path.stem, piano_roll, allow_pickle=False)
    
   