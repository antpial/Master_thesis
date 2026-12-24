# Air-writing recognition on a microcontroller

Master's thesis project: **Efficiency Analysis of Quantized Neural Networks for IMU-Based Air-Writing Recognition on a Microcontroller**.

A person writes a letter in the air with a small device. The device's IMU (accelerometer + gyroscope) records the motion. A neural network running **on the microcontroller itself** recognizes the character in real time. The project covers the whole chain:
- acquisition and segmentation,
- signal processing (DSP),
- inference with TensorFlow Lite for Microcontrollers.

It is evaluated on three axes: recognition performance, latency and memory.

**Target hardware:** [M5Stack AtomS3R](https://docs.m5stack.com/en/core/AtomS3R)
- ESP32-S3, dual-core Xtensa LX7 at 240 MHz, 8 MB Flash, 8 MB PSRAM
- BMI270 6-axis IMU
- 128×128 LCD

## Research questions

1. **Architectures.** How do 1D-CNN, GRU and MLP compare on multivariate IMU time series?
   - Measured: accuracy, macro F1, confusion matrix, parameters, MACs.
2. **Quantization × SIMD.** FP32 vs INT8 post-training quantization (PTQ) vs INT8 quantization-aware training (QAT). Each runs with and without the ESP-NN optimized kernels (the ESP32-S3 SIMD counterpart of CMSIS-NN).
   - Measured: on-device latency, tensor arena size, Flash footprint.
3. **Coordinate transforms.** Does normalizing the coordinate frame make recognition robust to how the device is held? Methods: gravity alignment, principal-motion-axis (PCA) normalization, and both combined, compared against a baseline without normalization.
   - Evaluated on grip orientations held out from training.

## Pipeline

```
IMU (acc + gyro)
  → gravity removal        complementary filter on the gravity vector (gyro + acc), τ = 2 s
  → segmentation           energy-based start/stop with hysteresis (on device)
  → coordinate frame       none | gravity | pca | gravity_pca
  → resample to N = 64     linear interpolation
  → normalization          per-channel z-score (training statistics)
  → neural network         TFLM, INT8, model stored in Flash as a C array
  → result                 LCD + USB/BLE HID keyboard
```

The same DSP exists twice:
- in Python (`notebooks/src/dsp.py`), used for training,
- in C, on the device.

The two must give the same output. A hardware-in-the-loop (HIL) test checks this: the PC streams recorded gestures to the board and compares the board's predictions with the Python reference.

## Work plan

1. **Offline baseline** on the public [6DMG](https://mingyu623.github.io/6DMG.html) dataset (Wii Remote accelerometer + gyroscope, 25 people). ✅
2. **Conversion** of the model to `.tflite` and then to a C array: FP32 / INT8 PTQ (done), INT8 QAT (to do). 🟡
3. **HIL on the AtomS3R**: run the on-device DSP + TFLM on 6DMG gestures streamed over serial, and compare with Python. ✅ (MLP INT8, frame `none`: identical model input for 100 % of 1300 gestures, same letter for 100 %, accuracy 93.7 % on board = Python)
4. **Own dataset** recorded with the AtomS3R BMI270, live evaluation, and the grip-orientation experiment. ⏳

The first goal is one model (MLP, INT8) going through the whole chain end to end. The full experiments come after that.

## Results so far (6DMG, capital letters, 26 classes)

Protocol for all numbers below:
- 5-fold leave-subjects-out cross-validation: every fold tests on 5 people never seen in training,
- frame `none`, N = 64,
- 50 epochs, seed 0.

| Model | Accuracy | Macro F1 | Parameters | MACs / gesture |
|---|---|---|---|---|
| MLP | 93.8 ± 2.3 % | 0.938 | 30 490 | 30 k |
| 1D-CNN | 94.3 ± 2.1 % | 0.942 | 25 338 | 587 k |
| GRU (unrolled) | 93.5 ± 1.9 % | 0.935 | 15 514 | 862 k |

- **The three models are equally accurate within the fold-to-fold spread.** The MLP reaches this at 19–28× fewer MACs. Resampling every gesture to a fixed length aligns it in time, so a plain MLP is enough.
- **INT8 post-training quantization of the MLP costs no accuracy.**
  - Fold 1: Keras 93.2 %, TFLite FP32 93.2 %, TFLite INT8 93.7 %, with 99.5 % identical predictions.
  - Size: 121 KB → 36 KB.
- **The most frequent confusion is P ↔ D for all models.** The two letters differ mainly in the size of the loop.
- **Simulated grip changes (rotating the sensor):**
  - PCA normalization removes them completely.
  - Gravity alignment removes only rotations about its heading reference axis.

## Repository structure

```
notebooks/
  01_EDA.ipynb             dataset analysis: units, sampling, noise, drift, bandwidth → choice of N
  02_preprocessing.ipynb   DSP steps, gravity filter tuning, frame variants, grip simulation, split by person
  03_models.ipynb          experiment 1: MLP vs 1D-CNN vs GRU (cross-validation, cost, TFLite op check)
  04_conversion.ipynb      MLP → TFLite FP32 / INT8 → firmware/include/model_data.h
  05_hil.ipynb             HIL: send 6DMG gestures to the board, compare its DSP + model output with Python
  src/                     shared Python code: 6DMG loader/adapter, reference DSP, models
  tests/                   pytest tests for src/
firmware/                  PlatformIO project for the AtomS3R (Arduino as an ESP-IDF component; in progress)
env.sh                     creates and activates the Python virtual environment
THESIS_NOTES.md            running log of decisions, results and problems for the thesis text
```

## Getting started

```bash
source env.sh                  # creates .venv on first use, installs pinned packages, activates it
pytest notebooks/tests         # unit tests of the reference DSP, loader and models
jupyter lab notebooks/         # run the notebooks top to bottom
```

The notebooks expect the 6DMG database `MotionChar.db` in the repository root. Download it from the [6DMG website](https://mingyu623.github.io/6DMG.html).

The firmware uses PlatformIO with Arduino as an ESP-IDF component (`pio run`, `pio run -t upload`, `pio device monitor`).

## Dataset

6DMG: M. Chen, G. AlRegib, B.-H. Juang, *"6DMG: A New 6D Motion Gesture Database"*, Proc. ACM Multimedia Systems Conference (MMSys), 2012.

## TODO (next steps)

Done so far: dataset licence, review of notebooks 01–04, firmware decisions (Arduino as an ESP-IDF component), first firmware (tag `firmware-smoke-test`), working HIL (tag `hil-working`: C DSP + MLP INT8 on the board match Python on 1300 gestures).

Goal: the same end-to-end path, but **live on the device** (own sensor → DSP → model → result on the screen). After that, own data and the experiments.

### 1. HIL follow-ups (~1 h)
- [ ] **ESP-NN off check (20 min).** Build with `CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN=n` and re-run `05_hil.ipynb`. Expected: the model output is identical to Python for 100 % of gestures, which would confirm that the 6 differing outputs come from ESP-NN. Note the inference time too: it is the first "SIMD off" data point.
- [ ] **DSP fixed cost (20 min).** DSP takes ~450 µs even for short gestures. Time `remove_gravity`, `resample_to_n` and `quantize_input` separately and find the slow part (expected: the two divisions in `quantize_input`).
- [ ] **Latency definition (20 min).** Decide what the thesis reports: "warm" (back-to-back, 268 µs) or "cold" (one inference after other work, ~515 µs), or both. Write the decision into `THESIS_NOTES.md`.

### 2. Research before the live firmware (~2 h 30 min)
- [ ] **Pinout (20 min).** Find the AtomS3R I2C pins for the BMI270 (address 0x68), the LCD SPI pins and the button in the official M5Stack docs and the M5Unified sources. Write them down with the source link.
- [ ] **BMI270 settings (40 min)**, from the datasheet:
  - available ODRs vs the 60 Hz used for training (sample at 100 Hz and resample to 60 Hz, or sample directly at a nearby rate?),
  - accelerometer range vs 6DMG (find the max |acc| in 01_EDA Section 5),
  - gyroscope range,
  - FIFO vs timer-driven reads,
  - units and axis directions compared with the Wii Remote (needed for the adapter).
- [ ] **Libraries (20 min).** Check that M5Unified (BMI270, LCD, button) builds in our Arduino-as-component setup and what it adds to Flash/RAM. Check the Arduino `USBHIDKeyboard` example for sending the letter as a key press.
- [ ] **Segmentation (40 min).** Read 2–3 papers on energy-based gesture segmentation for IMU air-writing. Decide on:
  - the energy measure (e.g. gyro magnitude or linear acc magnitude),
  - start/stop thresholds with hysteresis, min/max duration.

  The 6DMG gestures are already cut out, so the thresholds have to come from our own recordings. Note what must be recorded to tune them (idle periods between letters).
- [ ] **Own dataset protocol (30 min).**
  - number of people, sessions per person, characters (capital letters first), repetitions,
  - grip orientations to record for experiment 3,
  - metadata to store (subject, session, grip, label),
  - file format for the raw recordings.

### 3. Live firmware, step by step (each step: build, flash, check)
- [ ] **Read the BMI270** at a fixed rate and stream raw acc + gyro over USB (JSON lines). Check units and axes against 6DMG with a few known motions (still on the table, rotate about each axis).
- [ ] **Recording tool**: a notebook that saves the stream with metadata (subject, session, grip, label). It is needed both for tuning the segmentation and for the own dataset.
- [ ] **Gravity filter running all the time** on the device (not only during a gesture), plus the button as a manual start/stop for the first tests.
- [ ] **Energy-based segmentation** in `dsp.c`, tuned on own recordings, and checked against the Python reference like in HIL.
- [ ] **Show the result** (letter + confidence) on the LCD; later send it as a USB HID key press.

### 4. Later
- [ ] **QAT dependency check (20 min).** Check whether `tensorflow-model-optimization` works with Keras 3 / TF 2.22 or needs `tf-keras`, and what that means for `src/models.py`.
- [ ] **Thesis text (1 h).** Draft the preprocessing section of the method chapter from `THESIS_NOTES.md`:
  - gravity filter and the choice of τ,
  - choice of N = 64,
  - frame variants,
  - leave-subjects-out split.
- [ ] **Experiments 2 and 3**, once the live path works.
