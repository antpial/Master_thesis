#include "dsp.h"

#include <math.h>

void remove_gravity(const float acc[][3], const float gyro[][3], int len, float fs, float tau, const float g0[3],
                    float lin[][3]) {
  float dt = 1.0f / fs;
  float alpha = tau / (tau + dt);
  float gx = g0[0], gy = g0[1], gz = g0[2];
  for (int k = 0; k < len; k++) {
    float wx = gyro[k][0], wy = gyro[k][1], wz = gyro[k][2];
    // Seen from the rotating device, gravity turns the other way: dg/dt = -w x g.
    float nx = gx - dt * (wy * gz - wz * gy);
    float ny = gy - dt * (wz * gx - wx * gz);
    float nz = gz - dt * (wx * gy - wy * gx);
    gx = alpha * nx + (1 - alpha) * acc[k][0];
    gy = alpha * ny + (1 - alpha) * acc[k][1];
    gz = alpha * nz + (1 - alpha) * acc[k][2];
    lin[k][0] = acc[k][0] - gx;
    lin[k][1] = acc[k][1] - gy;
    lin[k][2] = acc[k][2] - gz;
  }
}

void resample_to_n(const float x[][3], int len, int n, float out[][3]) {
  for (int i = 0; i < n; i++) {
    float pos = (float)i * (len - 1) / (n - 1);
    int k = (int)pos;
    if (k >= len - 1) k = len - 2;
    float f = pos - k;
    for (int c = 0; c < 3; c++) out[i][c] = x[k][c] + f * (x[k + 1][c] - x[k][c]);
  }
}

void quantize_input(const float x[][6], int n, const float mean[6], const float std[6], float scale, int zero_point,
                    int8_t out[]) {
  for (int i = 0; i < n; i++) {
    for (int c = 0; c < 6; c++) {
      // lrintf rounds half to even, like np.round in the Python reference.
      long q = lrintf((x[i][c] - mean[c]) / std[c] / scale) + zero_point;
      if (q < -128) q = -128;
      if (q > 127) q = 127;
      out[i * 6 + c] = (int8_t)q;
    }
  }
}
