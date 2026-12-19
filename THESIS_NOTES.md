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

## Experimental results

_(numbers, tables, measurement conditions — firmware version, compiler flags, clock, arena placement)_

## Problems encountered & solutions

## Risks / open questions

- **2026-11-28** — GRU support in TFLM, especially INT8 (PTQ/QAT), is limited; may require unrolled/stateless conversion or a fallback. Verify early (weeks 6–9). *Thesis:* if it causes deviations, document as a limitation.

## Literature & sources to cite

- **2026-11-28**: 6DMG: find the official citation (technical report linked from the 6DMG page). The air-writing part is likely described in Chen, AlRegib, Juang's air-writing papers (verify before citing).

_(papers, datasheets, docs found during work, with the claim they support)_
