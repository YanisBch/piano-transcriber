# Beat tracking example
import librosa
import numpy as np
import os
from pathlib import Path


def audio_to_cqt(filename: Path, directory_output: Path, sampling_rate: int = 16000, hop_length: int=512, n_bins: int=88, 
                 bins_per_octave: int=12):
    """Create CQT matrix from an audio file and saved it as a .npy file.
    
    Args:
        filename: Path to the input audio file.
        directory_ouput: Path for the output of the CQT matrix.
        sampling_rate: How many times per second the audio is measured.
        hop_length: Determine how much adjacent frame overlap.
        n_bins: Number of frequency bins (88 for piano keys).
        bins_per_octave: Number of bin per octave (12 for a piano).
        
    Returns:
        Path to the CQT matrix .npy file.
    """
    
    y, sr = librosa.load(filename , sr=sampling_rate)

    transform = librosa.cqt(
        y, 
        sr=sampling_rate, 
        hop_length=hop_length, 
        fmin=librosa.note_to_hz('A0'), 
        n_bins=n_bins, 
        bins_per_octave=bins_per_octave
    )
    


    db = librosa.amplitude_to_db(np.abs(transform))
    print(filename)
    # Normalized the matrix
    cqt_normalized = (db - db.min()) / (db.max() - db.min() + 1e-6)
    
    output_path = directory_output / filename.stem
    np.save(output_path, cqt_normalized.astype(np.float32))
    
    return output_path

