// DSP in plain C (no Arduino), a line-by-line port of notebooks/src/dsp.py. Checked against Python in HIL (notebooks/05_hil.ipynb).
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MAX_SAMPLES 512

// acc [g], gyro [rad/s]: len x 3, uniform at fs. Writes linear acc (acc - gravity) to lin and the gravity estimate to grav.
void remove_gravity(const float acc[][3], const float gyro[][3], int len, float fs, float tau, const float g0[3],
                    float lin[][3], float grav[][3]);

// Linear interpolation of x (len samples, 3 channels) to n samples; first and last sample kept.
void resample_to_n(const float x[][3], int len, int n, float out[][3]);

// Frame "gravity_pca", in place on n samples: turn every sample so that gravity points to +z (x = device x axis laid flat),
// then turn all samples about z so that x is the main horizontal motion direction of lin.
void align_gravity_pca(float lin[][3], float gyro[][3], const float grav[][3], int n);

// (x - mean) / std per channel, then INT8 quantization with the model's input scale and zero point.
void quantize_input(const float x[][6], int n, const float mean[6], const float std[6], float scale, int zero_point,
                    int8_t out[]);

#ifdef __cplusplus
}
#endif
