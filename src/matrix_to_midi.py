import pretty_midi as pm
import IPython
import numpy as np
from pathlib import Path

def matrix_to_midi(midi: np.ndarray, file_output: Path):
    """
    Transform a midi Matrix to a midi file
    
    Args:
        midi_path: Path to the midi file
        
    Returns:
        Path to the CQT matrix .npy file.
    """

    prettymidi = pm.PrettyMIDI()

    inst = pm.Instrument(program=0)
    prettymidi.instruments.append(inst)
    

    pitch, start, end = [], [], []
    fps = 31.25
    
    for i, line in enumerate(midi):
        is_active = False
        j = 0
        for j, number in enumerate(line):
            # Start of the note (0 to 1)
            print(number)
            if number > 0 and is_active == False:
                is_active = True
                start_temp = j/fps
            elif number == 0 and is_active == True:
                # End of the note (1 to 0)
                end_temp = j/fps
                pitch.append(i+21)
                start.append(start_temp)
                end.append(end_temp)
                is_active = False
        
        # If note always active at the end
        if is_active == True:
            end_temp = j/fps
            pitch.append(i+21)
            start.append(start_temp)
            end.append(end_temp)


    # Add notes to the instrument
    velocity = 100
    for pitch, start, end in zip(pitch, start, end):
        inst.notes.append(pm.Note(velocity, pitch, start, end))
    print(inst.notes)

    fs = 16000
    IPython.display.Audio(prettymidi.synthesize(fs=16000), rate=16000)

    # Save file on the disk
    prettymidi.write(file_output.stem + ".mid")