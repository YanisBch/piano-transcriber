import numpy as np
import pretty_midi as pm

midi_data = pm.PrettyMIDI('data/raw/track01.midi')

fs = 16000/512

matrix = midi_data.get_piano_roll(fs=fs, times=None, pedal_threshold=64)

np.save("data/processed/midi_matrix/matrix.npy", matrix, allow_pickle=False)
