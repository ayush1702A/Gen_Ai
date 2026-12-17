# Experiment No. 8: Generating Art or Music using Pre-trained Generative Models

from midiutil import MIDIFile
import numpy as np

# 1. Define C-Major Pentatonic Scale MIDI pitches (C4, D4, E4, G4, A4, C5)
scale_notes = [60, 62, 64, 67, 69, 72]

# Transition probability matrix (Markov-based generative sequence)
np.random.seed(10)
midi = MIDIFile(1)
track, channel, time, tempo = 0, 0, 0, 120
midi.addTempo(track, time, tempo)

current_idx = 0
generated_notes = []

for step in range(16):
    pitch = scale_notes[current_idx]
    duration = np.random.choice([0.5, 1.0], p=[0.6, 0.4])
    volume = np.random.randint(85, 115)
    midi.addNote(track, channel, pitch, time, duration, volume)
    generated_notes.append((pitch, duration))
    time += duration
    # Step smoothly to neighboring notes
    step_move = np.random.choice([-1, 0, 1], p=[0.35, 0.25, 0.40])
    current_idx = int(np.clip(current_idx + step_move, 0, len(scale_notes) - 1))

with open("ai_generated_melody.mid", "wb") as f:
    midi.writeFile(f)

print("Generated 16-note MIDI sequence:", [n[0] for n in generated_notes])
print("Saved output file: ai_generated_melody.mid")
