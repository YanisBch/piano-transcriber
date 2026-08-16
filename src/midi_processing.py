import numpy as np
import pretty_midi as pm

midi_data = pm.PrettyMIDI('data/raw/track01.midi')

fs = 16000/512

piano_roll = midi_data.get_piano_roll(fs=fs, times=None, pedal_threshold=64)
piano_roll_88 = piano_roll[21:109, :]

np.save("data/processed/midi_matrix/matrix.npy", piano_roll, allow_pickle=False)
