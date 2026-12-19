# CLAUDE.md

Master's thesis project: **real-time air-writing recognition (alphanumeric characters) from IMU signals, with DSP + NN inference on a microcontroller.**
Thesis title: *Efficiency Analysis of Quantized Neural Networks for IMU-Based Air-Writing Recognition on a Microcontroller*.
The **official thesis description** (research + engineering aspects below) defines the scope, even where the title is narrower: real-time embedded system (acquisition, segmentation, DSP, NN inference), evaluated on recognition performance vs latency vs memory.

## Language
- User talks to Claude in **Polish** → reply in Polish.
- Code, comments, commit messages, docs, figures and thesis text → **English**.

## Thesis notes log — `THESIS_NOTES.md` (always maintain)
Proactively append to [THESIS_NOTES.md](THESIS_NOTES.md), without being asked, whenever something comes up that the user may want in the thesis and could otherwise forget or lose:
- design decisions and their rationale (incl. rejected alternatives and why),
- measured results with exact conditions (firmware/commit, build flags, CPU clock, arena placement, number of runs),
- problems hit and how they were solved (bugs, hardware quirks, TFLM/converter limitations, workarounds),
- methodology choices (dataset splits, preprocessing params, hyperparameters, seeds),
- useful sources (papers, datasheets, docs) with the claim they support.

Rules: English; dated entry (YYYY-MM-DD) under the right section; 1–3 sentences + where it fits in the thesis + source/file. Don't duplicate — update an existing entry if it changes. Don't log trivia. Briefly tell the user when an entry was added.

## Project phases (work order)
1. **Offline baseline on public data**: train/evaluate models in Python on **6DMG** (https://mingyu623.github.io/6DMG.html, Wii Remote Plus accel+gyro + optical tracking, `.mat` export).
2. **Conversion**: FP32 / INT8 PTQ / INT8 QAT → `.tflite` → C array.
3. **HIL on AtomS3R**: stream 6DMG samples from PC over serial → run the on-device DSP + TFLM → return predictions + latency; compare to the Python results.
4. **Last**: collect own dataset with the AtomS3R BMI270 and do the live evaluation (incl. the grip-orientation experiment).

6DMG pitfalls: before relying on details (sampling rate, units, whether accel includes gravity, which characters the air-writing part contains), check the 6DMG technical report/loader. They are not stated on the web page. Device-frame axes, units, ODR and sensor range differ from the BMI270. Write one explicit adapter (resample, remap axes, convert units) used by both training and HIL, and expect domain shift when moving to own data.

## Hardware: M5Stack AtomS3R
- MCU: **ESP32-S3** (dual-core Xtensa LX7 @ 240 MHz), 8 MB Flash, 8 MB PSRAM, ~512 KB internal SRAM.
- IMU: **BMI270** (6-axis accel+gyro, I2C 0x68) + **BMM150** magnetometer (behind BMI270 aux bus).
- Display: 0.85" 128×128 IPS LCD (GC9107, SPI). One user button. Native USB (USB-OTG/TinyUSB) + BLE 5.
- Pinout: verify against the official M5Stack AtomS3R docs / M5Unified sources before hardcoding — do not guess pins.
- **Not ARM**: CMSIS-NN (bibliography [5]) does not run here. The SIMD equivalent is **ESP-NN** (uses ESP32-S3 PIE vector instructions), used by Espressif's `esp-tflite-micro`. "SIMD on vs off" experiments = TFLM reference kernels vs ESP-NN optimized kernels. In the thesis, discuss CMSIS-NN as related work and ESP-NN as the actual implementation.
- Tensor arena should live in internal SRAM for latency; PSRAM placement is a separate, measurable variant (slower).

## Toolchain
- **PlatformIO** (`platformio.ini`), C/C++ for firmware. Python (TensorFlow/Keras) for training + conversion.
- TFLM: Espressif `esp-tflite-micro` (with ESP-NN). Framework choice (pure ESP-IDF vs Arduino-as-component) must support this cleanly — check what's in `platformio.ini` before changing build setup.
- Common commands:
  - `pio run` — build; `pio run -t upload` — flash; `pio device monitor` — serial
  - `pio run -t size` / `pio run -v` — Flash/RAM footprint (used for experiments)
  - `pio test` — unit tests (DSP code should also be testable natively on host: `[env:native]`)

## System pipeline (firmware)
1. **Acquisition**: BMI270 accel+gyro at fixed ODR (timer/FIFO-driven, no jitter), ring buffer.
2. **DSP (plain C, real-time)**:
   - gravity removal (low-pass gravity estimate / complementary or Madgwick filter [4])
   - energy-based gesture segmentation (start/stop thresholds + hysteresis + min/max duration)
   - coordinate frame transformation: gravity alignment and/or principal-motion-axis (PCA) normalization
   - linear resampling to fixed length N for the model input
3. **Inference**: TFLM, model compiled into Flash as a C array (`xxd -i` / generated header).
4. **HMI**: result + confidence on LCD; recognized character sent as **USB HID keyboard** or **BLE HID**.

The **same DSP must be bit-compatible between C firmware and the Python training pipeline** (otherwise train/deploy mismatch). Keep a Python reference implementation and validate C against it on recorded data (HIL).

## Research experiments (what results must be produced; from the official thesis description)
1. **Architectures**: systematic comparison of **1D-CNN, GRU and MLP** for multivariate IMU time series → accuracy, macro F1, confusion matrix, params, MACs (computational complexity).
2. **Quantization × SIMD**: FP32 / INT8 PTQ / INT8 QAT, each with ESP-NN on/off → inference latency (µs, measured on device with `esp_timer`, many runs, mean±std), tensor arena size (`interpreter.arena_used_bytes()`), Flash footprint.
3. **Coordinate transforms**: does gravity alignment and/or principal-motion-axis (PCA) normalization improve recognition across grip orientations? Each method **individually and in combination** (baseline without coordinate normalization / gravity / PCA / gravity + PCA), including tests on **grip orientations held out from training**.
- Evaluation must avoid leakage: split by session/subject/grip, not by random sample.
- GRU in TFLM: check op support early (unrolled/stateless conversion may be required); INT8 recurrent ops are a known pain point — flag issues early.

Engineering aspects (official description): IMU acquisition pipeline on the MCU in C/C++; real-time DSP (gravity removal, energy-based segmentation, coordinate frame transformation, linear resampling); HIL test setup; custom gesture dataset; deployment of quantized models with TFLM.

## Code style
- Simple, student-level code. Readability over robustness. Skip non-essential asserts, checks and error handling.
- Simple names and short comments. Comment only the non-obvious "why", never restate the code.
- Smallest change that solves the task. Don't refactor or "improve" unrelated code, and don't add unrequested features, flags or configurability.
- No abstractions/helpers/classes for single-use logic. Plain functions and straight-line code are preferred.
- Never guess APIs, library functions or file paths: check them first. Ask before adding new dependencies.
- No dead code, commented-out code or placeholder/TODO stubs.
- If requirements are unclear or a design trade-off matters, say the assumption or ask before coding.

### Jupyter notebooks (main format for Python work)
- Edit notebooks with the NotebookEdit tool, not by rewriting the JSON.
- Must run top-to-bottom after "Restart & Run All": no hidden state, no cells that depend on run order.
- Cell order: imports → config (paths, seeds, hyperparameters as plain variables) → data loading → processing → training → evaluation/plots.
- One step per cell, with a short markdown header above each section.
- Markdown cells are written in **plain, simple language** (still English), for a reader who is not a signal-processing expert. Notebooks are working notes, not thesis text. In each section:
  - say what we check and **why** it matters for the project,
  - explain every technical term the first time it appears (e.g. IMU, device vs world frame, quaternion, frequency, Nyquist, "energy" of a signal), with an everyday analogy or a small number example where it helps,
  - add "How to read the plot" (what the axes, colours and lines mean, and what a "good" result looks like),
  - avoid unexplained jargon and dense one-line summaries.
- The notebook ends with a `## Findings` section: one bullet per finding with the measured numbers, and "→" followed by what it means for the next steps.
- Code shared with other notebooks or the HIL script (6DMG loader/adapter, Python reference DSP) lives in a plain `.py` file in `notebooks/src/` and is imported (`from src.xxx import ...`). Don't copy-paste it between notebooks.
- pytest tests for `src/xxx.py` go in `notebooks/tests/test_xxx.py` and import `from src.xxx import ...` (`tests/__init__.py` makes pytest put `notebooks/` on the path). Run with `pytest notebooks/tests`.
- `notebooks/` contains only `*.ipynb`, `src/` and `tests/`.
- Figures and tables stay inline in the notebooks. Don't save them to files (no `figures/` or `results/` dirs). Don't print huge outputs.
- Verify a changed notebook by running it: `jupyter nbconvert --to notebook --execute --inplace <file>.ipynb` (for long training runs, ask first). For firmware, `pio run` must build.

## Engineering conventions
- DSP and segmentation in portable C (no Arduino/ESP deps) so it builds on host for tests.
- No dynamic allocation in the real-time path; fixed-size static buffers.
- Every experiment must be reproducible: fixed seeds, config files, scripts that regenerate tables/plots for the thesis.
- Device-side measurements reported over serial in a machine-parsable format (e.g. CSV/JSON lines) for the HIL scripts.
- Own dataset (final phase): store raw recordings + metadata (subject, session, grip orientation, label).

