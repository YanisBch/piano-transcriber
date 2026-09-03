from audio_to_cqt import audio_to_cqt
from os import walk
from pathlib import Path
from midi_processing import midi_processing


def preprocess(directory_input_audio: Path, directory_input_midi: Path, directory_output_cqt: Path, directory_output_midi: Path):
    filenames_audio = next(walk(directory_input_audio), (None, None, []))[2]
    for e in filenames_audio:
        audio_to_cqt(directory_input_audio / e, directory_output_cqt)
    filenames_midi = next(walk(directory_input_midi), (None, None, []))[2]
    for e in filenames_midi:
        midi_processing(directory_input_midi / e, directory_output_midi)
        
    print("All CQT and midi generated !")
    
    
preprocess(Path("data/raw/audio"), Path("data/raw/midi"), Path("data/processed/audio_cqt"), Path("data/processed/midi_matrix"))