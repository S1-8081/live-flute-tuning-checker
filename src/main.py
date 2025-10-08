import sounddevice as sd
import numpy as np
from .audio_processing.signal_processing import get_pitch
from .ml.model import load_model, predict_tuning

DURATION = 8  # seconds
FS = 44100    # sample rate

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

def freq_to_note(freq):
    if freq <= 0:
        return "Unknown"
    # 440 Hz is A4
    n = round(12 * np.log2(freq / 440.0))
    note_index = (n + 9) % 12  # +9 to shift A to C
    octave = 4 + ((n + 9) // 12)
    note_name = NOTE_NAMES[note_index]
    return f"{note_name}{octave}"

def record_audio(duration=DURATION, fs=FS):
    print("Recording... Play your flute!")
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='float32')
    sd.wait()
    print("Recording complete.")
    return audio.flatten()

def main():
    model = load_model()
    audio = record_audio()
    pitch = get_pitch(audio, FS)
    note = freq_to_note(pitch)
    print(f"Detected Pitch: {pitch:.2f} Hz")
    print(f"Detected Note: {note}")
    tuning = predict_tuning(model, pitch)
    print(f"Tuning Status: {tuning}")

if __name__ == "__main__":
    main()