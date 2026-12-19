# Thesis Notes

Running log of facts, decisions, results and pitfalls worth citing or describing in the thesis.
Newest entries at the bottom of each section. Each entry: date, short statement, why it matters / where it goes in the thesis, source (file, commit, measurement, paper) if any.

## Design decisions & rationale

- **2026-11-28** — Target platform is M5Stack AtomS3R (ESP32-S3, Xtensa LX7), **not ARM Cortex-M**. CMSIS-NN [Lai et al. 2018] cannot be used; the SIMD-optimized kernel library is **ESP-NN** (ESP32-S3 PIE vector instructions), integrated in Espressif's `esp-tflite-micro`. *Thesis:* present CMSIS-NN in related work, ESP-NN as the actual implementation; "SIMD on/off" = TFLM reference kernels vs ESP-NN kernels.

## Methodology notes

- **2026-11-28**: Development order: baseline on the public **6DMG** dataset → quantization/conversion → HIL on AtomS3R (6DMG samples streamed over serial) → own BMI270 dataset collected last. *Thesis:* describe this staged validation in the methodology chapter. It separates model quality from sensor/domain effects. Source: https://mingyu623.github.io/6DMG.html (28 participants, 10 trials/gesture for the motion-gesture part; Wii Remote Plus + WorldViz PPT-X4; accel/gyro in device frame, position/orientation in world frame; "free for use in research projects").
- **2026-11-28**: 6DMG→AtomS3R is a cross-sensor domain shift (Wiimote vs BMI270: ODR, range, units, axis conventions, grip). *Thesis:* discuss as a limitation and motivation for the own dataset. The grip-orientation experiment (RQ3) most likely needs own data.

- **2026-11-28** — Train/test split must be by session / subject / grip orientation, not random per-sample, to avoid data leakage and inflated accuracy. *Thesis:* justify in the evaluation methodology chapter.
- **2026-11-28** — C (firmware) and Python (training) DSP pipelines must produce matching outputs; validated on recorded data in the HIL setup. *Thesis:* describe as a verification step of the deployment pipeline.
- **2026-12-19**: 6DMG `MotionChar.db` facts verified empirically in `notebooks/01_EDA.ipynb`: 8571 gestures, 62 classes, 25 testers, all `righthand=1`; uppercase recorded by all 25 testers, digits and lowercase only by 7 (C1 has 17/26 lowercase). Data blob = row-major float32, 14 columns `t, pos(3), quat wxyz(4), acc(3), gyro(3)`; 60 Hz (median dt 16.67 ms, jitter 13.5–46 ms); acc in g incl. gravity (world-frame mean (0, 1, 0) g, gravity on world +y); gyro in rad/s (quaternion rotation rate / |gyro| ≈ 1.09); stored quaternion rotates device → world. Gestures are pre-segmented, 27–412 samples (median 101, 1.7 s). *Thesis:* dataset description chapter; uppercase = primary subject-wise benchmark. Loader: `notebooks/src/data_6dmg.py`.
- **2026-12-19**: Choice of model input length N. Bandwidth of 6DMG acc+gyro (DC removed): 95 % of signal energy lies below 2.45 Hz (median gesture), 6.2 Hz (95th pct), 13.3 Hz (max). After time-normalizing each gesture to N samples, the effective Nyquist frequency drops below the gesture's 95 %-energy frequency for 1.2 % of gestures at N = 32, 0.4 % at N = 48, 0.01 % (1 of 8571) at N = 64, and 0 % at N ≥ 100. N = 64 keeps the signal content and cuts MACs/latency compared with N ≈ 100–128. *Thesis:* preprocessing/method chapter; possible N sweep as an additional experiment. Source: `notebooks/01_EDA.ipynb` Section 9.

## Experimental results

_(numbers, tables, measurement conditions — firmware version, compiler flags, clock, arena placement)_

- **2026-12-19**: IMU position by strapdown double integration (stored acc+gyro fusion orientation, gravity removed, v0 = 0) vs 6DMG optical tracking, all 8571 gestures: median end-point error 0.71 m (mean 0.87 m) vs median character size 0.46 m; error grows with duration. Error budget: Wiimote acc is quantized to ~0.04 g steps (≈25 levels/g, ~200 unique values per axis); residual mean world-frame acc per gesture ≈ 0.044 g (≈ 2.5° tilt error leaking gravity) → ½·b·T² ≈ 0.6 m at T = 1.7 s; unknown initial velocity (gestures are pre-segmented, median optical speed 0.2 m/s at the first sample) adds v0·T ≈ 0.33 m. *Thesis:* justification for classifying raw acc+gyro instead of a reconstructed trajectory (method chapter / related work on trajectory-based air-writing). Source: `notebooks/01_EDA.ipynb` Section 8.

## Problems encountered & solutions

## Risks / open questions

- **2026-11-28** — GRU support in TFLM, especially INT8 (PTQ/QAT), is limited; may require unrolled/stateless conversion or a fallback. Verify early (weeks 6–9). *Thesis:* if it causes deviations, document as a limitation.
- **2026-12-19**: Case-ambiguous characters (o/O, c/C, s/S, v/V, w/W, x/X, z/Z, …) produce nearly identical IMU signals (they differ only in size), so a 62-class model will confuse them. Decide: report the confusion or merge the pairs. *Thesis:* results discussion / limitations. Source: `notebooks/01_EDA.ipynb`.

## Literature & sources to cite

- **2026-11-28**: 6DMG: find the official citation (technical report linked from the 6DMG page). The air-writing part is likely described in Chen, AlRegib, Juang's air-writing papers (verify before citing).

_(papers, datasheets, docs found during work, with the claim they support)_
