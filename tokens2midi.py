import miditoolkit

def tokens_to_midi(tokens, output_path):
    midi = miditoolkit.midi.parser.MidiFile()
    track = miditoolkit.midi.containers.Instrument(program=0, is_drum=False, name='LLM Piano')
    current_time = 0
    for t in tokens:
        if t[0] == "WAIT": current_time += t[1]
        elif t[0] == "NOTE":
            track.notes.append(miditoolkit.midi.containers.Note(velocity=90, pitch=t[1], start=current_time, end=current_time+480))
    midi.instruments.append(track)
    midi.dump(output_path)