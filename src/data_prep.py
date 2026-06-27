# Beat tracking example
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

# 1. Get the file path to an included audio example
filename = 'data/raw/test.wav'

# 2. Load the audio as a waveform `y`
#    Store the sampling rate as `sr`
y, sr = librosa.load(filename , sr=None)

transform = librosa.stft(y)

db = librosa.amplitude_to_db(np.abs(transform))

spectrogramme = librosa.display.specshow(data=db, x_axis='time', y_axis='hz')

plt.savefig('notebooks/spectrogramme.png')