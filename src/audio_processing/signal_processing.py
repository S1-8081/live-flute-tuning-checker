import numpy as np
import librosa

def get_pitch(audio, sr):
    pitches, magnitudes = librosa.piptrack(y=audio, sr=sr)
    index = magnitudes.argmax()
    pitch = pitches.flatten()[index]
    if pitch == 0:
        pitch = np.mean(pitches[pitches > 0])
    return pitch