
import numpy as np
import sounddevice as sd
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets
from collections import deque
from scipy.signal import butter, sosfilt
# ==========================================
# CONFIGURATION
# ==========================================

FS = 48000
FREQS = np.array([2700.0, 4100.0])
BLOCK = 960
VOLUME = 0.05
HISTORY = 500
C = 343.0
IQ_FS = FS / BLOCK
IQ_CUTOFF = 2.0

sos = butter(
    4,
    IQ_CUTOFF,
    fs=IQ_FS,
    output="sos"
)

iq_state = np.zeros(
    (len(sos), 2, 4),
    dtype=np.complex128
)
# Approximate transducer coordinates, metres.
# X = right
# Y = toward rear of laptop
# Z = upward
# Replace these with actual measurements.

SPEAKERS = np.array([
    [-0.10000, 0, 0],
    [ 0.10000, 0, 0]
])

MICROPHONES = np.array([
    [-0.01905, 0.19500, 0.21000],
    [ 0.01905, 0.19500, 0.21000]
])

# ==========================================
# DEVICE SELECTION
# ==========================================

def find_devices():
    devices = sd.query_devices()
    apis = sd.query_hostapis()

    inputs = []
    outputs = []

    for i, d in enumerate(devices):
        api = apis[d["hostapi"]]["name"]
        name = d["name"].lower()

        if "WASAPI" not in api:
            continue

        if (
            d["max_input_channels"] >= 2
            and "microphone array" in name
        ):
            inputs.append(i)

        if (
            d["max_output_channels"] >= 2
            and "speaker" in name
            and not any(s in name for s in [
                "dell", "hdmi", "display",
                "usb", "headset", "bluetooth"
            ])
        ):
            outputs.append(i)

    if not inputs or not outputs:
        print(sd.query_devices())
        raise RuntimeError(
            "Internal audio devices not found. "
            "Select device IDs manually."
        )

    return inputs[0], outputs[0]


INPUT, OUTPUT = find_devices()

print("INPUT:", sd.query_devices(INPUT)["name"])
print("OUTPUT:", sd.query_devices(OUTPUT)["name"])

sd.default.device = (INPUT, OUTPUT)

# ==========================================
# GEOMETRY
# ==========================================

# Path ordering:
# L -> MIC 1
# L -> MIC 2
# R -> MIC 1
# R -> MIC 2

paths = np.array([
    mic - speaker
    for speaker in SPEAKERS
    for mic in MICROPHONES
])

path_freqs = np.repeat(FREQS, 2)

K = (
    2 * np.pi * path_freqs[:, None]
    * paths / C**2
)

# Recover two observable velocity components:
# lateral and along the common inclined axis.

axis = np.mean(paths, axis=0)
axis[0] = 0
axis /= np.linalg.norm(axis)

basis = np.column_stack([
    np.array([1., 0., 0.]),
    axis
])

K2 = K @ basis
Kinv = np.linalg.pinv(K2)

print("Geometry rank:", np.linalg.matrix_rank(K))

# ==========================================
# AUDIO ENGINE
# ==========================================

sample_index = 0
latest = None


def callback(indata, outdata, frames, time, status):
    global sample_index, latest, iq_state

    # Continuous oscillator phase
    n = sample_index + np.arange(frames)

    theta = (
        2 * np.pi
        * n[:, None]
        * FREQS[None, :]
        / FS
    )

    # Generate and transmit both carriers
    tx = VOLUME * np.cos(theta)
    outdata[:] = tx

    # Acquire both microphone channels
    rx = indata.copy()

    # Complex reference oscillators
    reference = np.exp(-1j * theta)

    # Raw quadrature demodulation
    H_raw = reference.T @ rx / frames

    # Continuous fourth-order Butterworth
    # low-pass filtering of complex baseband
    filtered, iq_state = sosfilt(
        sos,
        H_raw.reshape(1, 4),
        axis=0,
        zi=iq_state
    )

    H = filtered.reshape(2, 2)

    # Publish results to GUI
    latest = (
        sample_index,
        tx.copy(),
        rx,
        H.copy(),
        str(status)
    )

    sample_index += frames


# ==========================================
# GUI
# ==========================================

app = QtWidgets.QApplication([])

window = QtWidgets.QWidget()
window.setWindowTitle("PHONOS - Acoustic MIMO Laboratory")
window.resize(1200, 900)

layout = QtWidgets.QVBoxLayout(window)
controls = QtWidgets.QHBoxLayout()
layout.addLayout(controls)

cal_button = QtWidgets.QPushButton("Calibrate zero")
controls.addWidget(cal_button)

controls.addWidget(QtWidgets.QLabel("TX volume"))

volume_slider = QtWidgets.QSlider(
    QtCore.Qt.Orientation.Horizontal
)
volume_slider.setRange(0, 20)
volume_slider.setValue(5)
controls.addWidget(volume_slider)

status_label = QtWidgets.QLabel("Waiting for audio...")
layout.addWidget(status_label)

graphics = pg.GraphicsLayoutWidget()
layout.addWidget(graphics)

colors = ["c", "y", "g", "m"]

names = [
    "L -> MIC 1",
    "L -> MIC 2",
    "R -> MIC 1",
    "R -> MIC 2"
]

# Transmitted waveform

tx_plot = graphics.addPlot(
    row=0, col=0,
    title="Transmitted signals"
)
tx_plot.setLabel("bottom", "Time", units="ms")
tx_curves = [
    tx_plot.plot(pen=colors[i])
    for i in range(2)
]

# Microphone waveform

rx_plot = graphics.addPlot(
    row=0, col=1,
    title="Microphone signals"
)
rx_plot.setLabel("bottom", "Time", units="ms")
rx_curves = [
    rx_plot.plot(pen=colors[i])
    for i in range(2)
]

# Phase history

phase_plot = graphics.addPlot(
    row=1, col=0, colspan=2,
    title="Relative acoustic phase"
)
phase_plot.addLegend()
phase_plot.setLabel("left", "Phase", units="deg")
phase_plot.setLabel("bottom", "Time", units="s")
phase_plot.showGrid(x=True, y=True)

phase_curves = [
    phase_plot.plot(
        pen=colors[i],
        name=names[i]
    )
    for i in range(4)
]

# IQ constellation

iq_plot = graphics.addPlot(
    row=2, col=0,
    title="Four acoustic I/Q channels"
)
iq_plot.setAspectLocked(True)
iq_plot.showGrid(x=True, y=True)
iq_plot.setLabel("bottom", "I")
iq_plot.setLabel("left", "Q")

iq_vectors = [
    iq_plot.plot(
        pen=pg.mkPen(colors[i], width=3),
        symbol="o",
        symbolSize=6
    )
    for i in range(4)
]

# Directional airflow display

wind_plot = graphics.addPlot(
    row=2, col=1,
    title="Experimental airflow estimate"
)
wind_plot.setAspectLocked(True)
wind_plot.showGrid(x=True, y=True)
wind_plot.setXRange(-5, 5)
wind_plot.setYRange(-5, 5)
wind_plot.setLabel("bottom", "Lateral", units="m/s")
wind_plot.setLabel("left", "Inclined axis", units="m/s")

wind_plot.addItem(pg.InfiniteLine(angle=0))
wind_plot.addItem(pg.InfiniteLine(angle=90))

wind_vector = wind_plot.plot(
    pen=pg.mkPen("g", width=4),
    symbol="o",
    symbolSize=8
)

# ==========================================
# STATE AND CALIBRATION
# ==========================================

baseline = None
previous_phase = None
unwrapped_phase = np.zeros(4)
filtered_wind = np.zeros(2)

history = deque(maxlen=HISTORY)
timestamps = deque(maxlen=HISTORY)

last_index = -1
recent_H = deque(maxlen=30)


def calibrate():
    global baseline, previous_phase
    global unwrapped_phase, filtered_wind

    if not recent_H:
        return

    baseline = np.mean(
        np.array(recent_H), axis=0
    )

    previous_phase = None
    unwrapped_phase[:] = 0
    filtered_wind[:] = 0

    history.clear()
    timestamps.clear()

    print("Baseline calibrated")


def set_volume(value):
    global VOLUME
    VOLUME = value / 100.0


cal_button.clicked.connect(calibrate)
volume_slider.valueChanged.connect(set_volume)

# ==========================================
# DISPLAY AND ESTIMATION
# ==========================================

def update():
    global last_index, previous_phase
    global unwrapped_phase, filtered_wind

    data = latest

    if data is None:
        return

    index, tx, rx, H, audio_status = data

    if index == last_index:
        return

    last_index = index

    h = H.flatten()
    recent_H.append(h.copy())

    n = min(len(rx), 144)
    t = np.arange(n) / FS * 1000

    for i in range(2):
        tx_curves[i].setData(t, tx[:n, i])
        rx_curves[i].setData(t, rx[:n, i])

    for i in range(4):
        iq_vectors[i].setData(
            [0, h[i].real],
            [0, h[i].imag]
        )

    amplitudes = 2 * np.abs(h)

    status_label.setText(
        "RX amplitudes: "
        + " | ".join(
            f"{name}: {a:.5f}"
            for name, a in zip(names, amplitudes)
        )
        + (f" | {audio_status}" if audio_status else "")
    )

    if baseline is None:
        return

    if np.any(np.abs(baseline) < 1e-6):
        wind_plot.setTitle("Baseline signal too weak")
        return

    relative = h * np.conj(baseline)
    phase = np.angle(relative)

    unwrapped_phase = phase.copy()

    history.append(
        np.degrees(unwrapped_phase.copy())
    )
    timestamps.append(index / FS)

    values = np.array(history)
    times = np.array(timestamps)
    times -= times[-1]

    for i in range(4):
        phase_curves[i].setData(
            times, values[:, i]
        )

    # Experimental velocity reconstruction

    wind = Kinv @ unwrapped_phase

    filtered_wind = (
        0.85 * filtered_wind + 0.15 * wind
    )

    vx, va = filtered_wind

    speed = np.linalg.norm(filtered_wind)

    direction = np.degrees(
        np.arctan2(vx, va)
    ) % 360

    residual = np.linalg.norm(
        unwrapped_phase - K2 @ wind
    )

    wind_vector.setData(
        [0, vx],
        [0, va]
    )

    wind_plot.setTitle(
        f"Apparent airflow: {speed:.2f} m/s | "
        f"{direction:.1f} deg | "
        f"Residual: {np.degrees(residual):.2f} deg"
    )


timer = QtCore.QTimer()
timer.timeout.connect(update)
timer.start(20)

window.show()

with sd.Stream(
    device=(INPUT, OUTPUT),
    samplerate=FS,
    blocksize=BLOCK,
    channels=(2, 2),
    dtype="float32",
    callback=callback
):
    app.exec()
