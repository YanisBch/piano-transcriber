import pretty_midi as pm
import IPython
import numpy as np

# AI generation of fur elise matrix to evaluate the quality of the algorithm
def generate_fur_elise_30s_matrix(fps: float = 31.25) -> np.ndarray:

    duration = 30.0
    total_frames = int(duration * fps)
    matrix = np.zeros((88, total_frames), dtype=np.float32)

    def p2r(midi_pitch: int) -> int:
        return midi_pitch - 21

    events = [

        (76, 0.20, 0.42), (75, 0.45, 0.67), (76, 0.70, 0.92), (75, 0.95, 1.17),
        (76, 1.20, 1.42), (71, 1.45, 1.67), (74, 1.70, 1.92), (72, 1.95, 2.17),
        (69, 2.20, 3.60),

        (45, 2.20, 3.60), (52, 2.45, 3.60), (57, 2.70, 3.60),
        (60, 2.95, 3.25), (64, 3.30, 3.60), (69, 3.65, 4.30),
        (71, 4.35, 5.80),
        
        (40, 4.35, 5.80), (52, 4.60, 5.80), (56, 4.85, 5.80),

    
        (64, 5.10, 5.35), (76, 5.40, 5.65), (75, 5.70, 5.95), (76, 6.00, 6.25),
        (71, 6.30, 6.55), (74, 6.60, 6.85), (72, 6.90, 7.15),
        (69, 7.20, 8.60),

        (45, 7.20, 8.60), (52, 7.45, 8.60), (57, 7.70, 8.60),
    
        (60, 7.95, 8.25), (64, 8.30, 8.60), (69, 8.65, 9.30),
        (71, 9.35, 10.80),
    
        (40, 9.35, 10.80), (52, 9.60, 10.80), (56, 9.85, 10.80),

    
        (76, 11.00, 11.22), (75, 11.25, 11.47), (76, 11.50, 11.72), (75, 11.75, 11.97),
        (76, 12.00, 12.22), (71, 12.25, 12.47), (74, 12.50, 12.72), (72, 12.75, 12.97),
        (69, 13.00, 14.40),

        (45, 13.00, 14.40), (52, 13.25, 14.40), (57, 13.50, 14.40),
        (60, 13.75, 14.05), (64, 14.10, 14.40), (69, 14.45, 15.10),
        (71, 15.15, 16.60),
    
        (40, 15.15, 16.60), (52, 15.40, 16.60), (56, 15.65, 16.60),

    
        (64, 16.80, 17.05), (69, 17.10, 17.35), (71, 17.40, 17.65), (72, 17.70, 18.20),
    
        (48, 17.70, 19.00), (55, 17.95, 19.00), (60, 18.20, 19.00),
        (74, 18.30, 18.55), (72, 18.60, 18.85), (71, 18.90, 19.40),
    
        (43, 18.90, 20.20), (50, 19.15, 20.20), (55, 19.40, 20.20),
        (72, 19.50, 19.75), (71, 19.80, 20.05), (69, 20.10, 20.60),
        (45, 20.10, 21.40), (52, 20.35, 21.40), (57, 20.60, 21.40),
        (71, 20.70, 20.95), (69, 21.00, 21.25), (68, 21.30, 22.80),
    
        (40, 21.30, 22.80), (52, 21.55, 22.80), (56, 21.80, 22.80),

    
        (64, 23.00, 23.25), (76, 23.30, 23.52), (75, 23.55, 23.77), (76, 23.80, 24.02),
        (75, 24.05, 24.27), (76, 24.30, 24.52), (71, 24.55, 24.77), (74, 24.80, 25.02),
        (72, 25.05, 25.27), (69, 25.30, 26.70),
     
        (45, 25.30, 26.70), (52, 25.55, 26.70), (57, 25.80, 26.70),
        (60, 26.05, 26.35), (64, 26.40, 26.70), (69, 26.75, 27.40),
        (71, 27.45, 28.90),
    
        (40, 27.45, 28.90), (52, 27.70, 28.90), (56, 27.95, 28.90),
        (64, 28.20, 28.45), (68, 28.50, 28.75), (71, 28.80, 29.05),
        (72, 29.10, 30.00), (69, 29.10, 30.00),
    
        (45, 29.10, 30.00), (57, 29.10, 30.00)
    ]

    for pitch, s_time, e_time in events:
        row = p2r(pitch)
        start_frame = int(s_time * fps)
        end_frame = min(int(e_time * fps), total_frames)
        matrix[row, start_frame:end_frame] = 1.0

    return matrix

fur_elise = generate_fur_elise_30s_matrix(fps=31.25)

prettymidi = pm.PrettyMIDI()

inst = pm.Instrument(program=0)
prettymidi.instruments.append(inst)

pitch, start, end = [], [], []
fps = 31.25

for i, line in enumerate(fur_elise):
    is_active = False
    j = 0
    for j, number in enumerate(line):
         # Start of the note (0 to 1)
        if number == 1 and is_active == False:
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
prettymidi.write("mon_test.mid")