# Beat tracking example
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

filename = 'data/raw/track01.mp3'

y, sr = librosa.load(filename , sr=16000)

transform = librosa.cqt(
    y, 
    sr=16000, 
    hop_length=512, 
    fmin=librosa.note_to_hz('A0'), 
    n_bins=88, 
    bins_per_octave=12
)

db = librosa.amplitude_to_db(np.abs(transform))

# Normalized the matrix
cqt_normalized = (db - db.min()) / (db.max() - db.min() + 1e-6)
print(cqt_normalized.shape)

np.save("data/processed/audio_cqt/track01_cqt.npy", cqt_normalized.astype(np.float32))