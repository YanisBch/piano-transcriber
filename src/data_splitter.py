import librosa
import soundfile as sf


audio_file = "data/raw/MIDI-Unprocessed_SMF_02_R1_2004_01-05_ORIG_MID--AUDIO_02_R1_2004_05_Track05_wav.mp3"
y, sr = librosa.load(audio_file, sr=None) 

# chunk duration 10 seconds
chunk_duration = 10  


chunk_samples = int(chunk_duration * sr)


chunks = [y[i:i + chunk_samples] for i in range(0, len(y), chunk_samples)]

for i, chunk in enumerate(chunks):
    output_file = f"data/raw/chunk/chunk_{i}.wav"
    sf.write(output_file, chunk, sr)
