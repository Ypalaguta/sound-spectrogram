import sys
import numpy as np
import sounddevice as sd
import time

from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QTimer

import pyqtgraph as pg


# =========================================================
# CONFIG
# =========================================================

#    0 Microsoft Sound Mapper - Input, MME (2 in, 0 out)
# >  1 Microphone (3- HyperX SoloCast), MME (2 in, 0 out)
#    2 Microsoft Sound Mapper - Output, MME (0 in, 2 out)
# <  3 rzer headphones (Realtek(R) Aud, MME (0 in, 8 out)
#    4 Speakers (USB  AUDIO  ), MME (0 in, 2 out)
#    5 Primary Sound Capture Driver, Windows DirectSound (2 in, 0 out)
#    6 Microphone (3- HyperX SoloCast), Windows DirectSound (2 in, 0 out)
#    7 Primary Sound Driver, Windows DirectSound (0 in, 2 out)
#    8 rzer headphones (Realtek(R) Audio), Windows DirectSound (0 in, 8 out)
#    9 Speakers (USB  AUDIO  ), Windows DirectSound (0 in, 2 out)
#   10 Speakers (USB  AUDIO  ), Windows WASAPI (0 in, 2 out)
#   11 rzer headphones (Realtek(R) Audio), Windows WASAPI (0 in, 2 out)
#   12 Microphone (3- HyperX SoloCast), Windows WASAPI (2 in, 0 out)
#   13 Speakers (USB  AUDIO), Windows WDM-KS (0 in, 2 out)
#   14 Line In (Realtek HD Audio Line input), Windows WDM-KS (2 in, 0 out)
#   15 Speakers (Realtek HD Audio output), Windows WDM-KS (0 in, 8 out)
#   16 Headphones (Realtek HD Audio 2nd output), Windows WDM-KS (0 in, 2 out)
#   17 Stereo Mix (Realtek HD Audio Stereo input), Windows WDM-KS (2 in, 0 out)
#   --18 Microphone (Realtek HD Audio Mic input), Windows WDM-KS (2 in, 0 out)
#   19 Output (AMD HD Audio DP out #1), Windows WDM-KS (0 in, 2 out)
#   20 Microphone (HyperX SoloCast), Windows WDM-KS (2 in, 0 out)
DEVICE_ID = 17

SAMPLE_RATE = 44100
BLOCK_SIZE = 4096
CHANNELS = 2

SPECTROGRAM_HISTORY = 400

MIN_FREQ = 20
MAX_FREQ = 20000

UPDATE_INTERVAL_MS = 50

TARGET_FREQ_MIN = 2600
TARGET_FREQ_MAX = 3200

NOISE_FREQ_MIN = 1800
NOISE_FREQ_MAX = 4500

TRIGGER_THRESHOLD = 12


print(sd.query_devices())
# =========================================================
# AUDIO STATE
# =========================================================

latest_audio = np.zeros(BLOCK_SIZE, dtype=np.float32)


# =========================================================
# AUDIO CALLBACK
# =========================================================


def audio_callback(indata, frames, time, status):
    global latest_audio

    if status:
        print(status)

    mono = np.mean(indata, axis=1)

    latest_audio = mono.copy()


# =========================================================
# APP
# =========================================================


class AudioVisualizer:
    def __init__(self):
        self.app = QApplication(sys.argv)

        pg.setConfigOptions(antialias=True)

        self.window = pg.GraphicsLayoutWidget(
            title="Realtime Audio Spectrogram"
        )

        self.window.resize(1400, 900)
        self.window.show()

        # =====================================================
        # SPECTRUM PLOT
        # =====================================================

        self.spectrum_plot = self.window.addPlot(
            row=0,
            col=0,
            title="Frequency Spectrum"
        )

        self.spectrum_plot.setLabel('left', 'Amplitude (dB)')
        self.spectrum_plot.setLabel('bottom', 'Frequency (Hz)')

        self.spectrum_plot.setLogMode(x=True, y=False)

        self.spectrum_curve = self.spectrum_plot.plot(pen='c')

        # =====================================================
        # SPECTROGRAM
        # =====================================================

        self.window.nextRow()

        self.spectrogram_plot = self.window.addPlot(
            row=1,
            col=0,
            title="Spectrogram"
        )

        self.spectrogram_plot.setLabel('left', 'Frequency Bin')
        self.spectrogram_plot.setLabel('bottom', 'Time')

        self.img = pg.ImageItem()
        self.spectrogram_plot.addItem(self.img)

        self.colormap = pg.colormap.get('inferno')
        self.img.setLookupTable(self.colormap.getLookupTable())

        # =====================================================
        # FFT SETUP
        # =====================================================

        self.window_function = np.hanning(BLOCK_SIZE)

        self.freqs = np.fft.rfftfreq(BLOCK_SIZE, 1 / SAMPLE_RATE)

        self.valid_freq_mask = (
            (self.freqs >= MIN_FREQ)
            &
            (self.freqs <= MAX_FREQ)
        )

        self.filtered_freqs = self.freqs[self.valid_freq_mask]

        fft_size = np.sum(self.valid_freq_mask)

        self.spectrogram = np.zeros(
            (fft_size, SPECTROGRAM_HISTORY),
            dtype=np.float32
        )

        # =====================================================
        # TIMER
        # =====================================================

        self.timer = QTimer()
        self.timer.timeout.connect(self.update)
        self.timer.start(UPDATE_INTERVAL_MS)

    # =========================================================
    # FFT
    # =========================================================

    def compute_fft(self, audio):
        windowed = audio * self.window_function

        fft_result = np.fft.rfft(windowed)

        magnitude = np.abs(fft_result)

        magnitude = magnitude[self.valid_freq_mask]

        db = 20 * np.log10(magnitude + 1e-6)

        return db

    # =========================================================
    # UPDATE
    # =========================================================

    def update(self):
        global latest_audio

        spectrum_db = self.compute_fft(latest_audio)

        # =====================================================
        # SPECTRUM GRAPH
        # =====================================================

        self.spectrum_curve.setData(
            self.filtered_freqs,
            spectrum_db
        )

        # =====================================================
        # SPECTROGRAM UPDATE
        # =====================================================

        self.spectrogram[:, :-1] = self.spectrogram[:, 1:]

        self.spectrogram[:, -1] = spectrum_db

        self.img.setImage(
            self.spectrogram,
            autoLevels=False,
            levels=(-100, 20)
        )

    # =========================================================
    # RUN
    # =========================================================

    def run(self):
        sys.exit(self.app.exec())


def detect_target_sound(self, spectrum_db):

    target = spectrum_db[self.target_mask]
    noise = spectrum_db[self.noise_mask]

    target_power = np.mean(target)

    noise_power = np.mean(noise)

    score = target_power - noise_power

    print(score)

    if score > 12:
        self.on_target_detected(score)

# =========================================================
# MAIN
# =========================================================


def main():
    stream = sd.InputStream(
        device=DEVICE_ID,
        channels=CHANNELS,
        samplerate=SAMPLE_RATE,
        blocksize=BLOCK_SIZE,
        callback=audio_callback
    )

    with stream:
        visualizer = AudioVisualizer()
        visualizer.run()


if __name__ == '__main__':
    main()