import sys
import warnings
import numpy as np
from scipy.io import wavfile
from scipy.fftpack import fft

warnings.filterwarnings("ignore")

def prepare_signal(signal):
    signal = np.array(signal, dtype=float)
    if signal.ndim > 1:
        signal = np.mean(signal, axis=1)
    if signal.size == 0:
        return signal
    signal = signal - np.mean(signal)
    return signal

def window_rms(signal, windowsize=500):
    if signal.size == 0:
        return signal
    size = min(windowsize, signal.size)
    a2 = np.power(signal, 2)
    window = np.ones(size) /float(size)
    return np.sqrt(np.convolve(a2, window, 'valid')) 

def estimate_frame_f0(frame, sr, harmonics=4, fmin=75, fmax=280):
    windowed = frame * np.hanning(frame.size)
    nfft = 16384
    while nfft < frame.size:
        nfft *= 2
    fspectrum = np.abs(fft(windowed, n=nfft)).tolist()
    spectrum = []
    for i in range(nfft // 2):
        spectrum.append(fspectrum[i])

    maxval = max(spectrum)
    if maxval == 0:
        return 0
    for i in range(len(spectrum)):
        spectrum[i] = spectrum[i] / maxval

    hps = spectrum.copy()
    for h in range(2, harmonics + 1):
        decimated = []
        for i in range(0, len(spectrum), h):
            decimated.append(spectrum[i])

        nhps = []
        for i in range(len(decimated)):
            nhps.append(hps[i] * decimated[i])
        hps = nhps

    minidx = int(np.ceil(fmin * nfft / sr))
    maxidx = min(int(np.floor(fmax * nfft / sr)), len(hps) - 1)

    peakidx = minidx
    best_val = hps[minidx]
    for i in range(minidx + 1, maxidx +1):
        if hps[i] > best_val:
            best_val = hps[i]
            peakidx = i

    if best_val == 0:
        return 0

    return peakidx * (sr / float(nfft))
    

def measure_f0(signal,sr):
    framems = 40
    hopms = 20
    envwindow = 500
    energyratio = 0.3

    if signal.size == 0 or sr <= 0:
        return 0

    framelen = int(sr * framems / 1000)
    hoplen = int(sr * hopms / 1000)
    if signal.size <= framelen:
        return estimate_frame_f0(signal, sr)

    envelope = window_rms(signal, envwindow)
    maxenv = np.max(envelope)
    if maxenv == 0:
        return 0

    threshold = maxenv * energyratio
    actualwindow = min(envwindow, signal.size)
    f0values = []

    for start in range(0, signal.size - framelen + 1, hoplen):
        envidx = start + (framelen-actualwindow) // 2
        envidx = max(0, min(envidx, envelope.size - 1))
        if envelope[envidx] < threshold:
            continue
        frame = []
        for i in range(start, start + framelen):
            frame.append(signal[i])
        frame = np.array(frame)
        f0 = estimate_frame_f0(frame, sr)
        if f0 > 0:
            f0values.append(f0)

    if not f0values:
        return estimate_frame_f0(signal, sr)

    return np.median(f0values)



def pick_gender(file_path: str, border_hz: float = 165.0):
    sr, signal = wavfile.read(file_path)
    prepared_signal = prepare_signal(signal)
    f0 = measure_f0(prepared_signal, sr)
    gender = "K" if f0 >= border_hz else "M"
    return gender, f0


def main():
    if len(sys.argv) < 2:
        return

    file_path = sys.argv[1]
    try:
        gender, _ = pick_gender(file_path)
        print(gender)
    except Exception:
        print("M")


if __name__ == "__main__":
    main()