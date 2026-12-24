#include "dsp.h"

#include <math.h>

void remove_gravity(const float acc[][3], const float gyro[][3], int len, float fs, float tau, const float g0[3],
                    float lin[][3], float grav[][3]) {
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
    grav[k][0] = gx;
    grav[k][1] = gy;
    grav[k][2] = gz;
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

// New axes for one sample: z = up (gravity), x = device x axis without its vertical part, y = z cross x.
static void rotate_to_up(float v[3], const float g[3]) {
  float norm = sqrtf(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
  float ux = g[0] / norm, uy = g[1] / norm, uz = g[2] / norm;
  float xx = 1 - ux * ux, xy = -ux * uy, xz = -ux * uz;
  norm = sqrtf(xx * xx + xy * xy + xz * xz);
  xx /= norm;
  xy /= norm;
  xz /= norm;
  float yx = uy * xz - uz * xy, yy = uz * xx - ux * xz, yz = ux * xy - uy * xx;
  float a = xx * v[0] + xy * v[1] + xz * v[2];
  float b = yx * v[0] + yy * v[1] + yz * v[2];
  float c = ux * v[0] + uy * v[1] + uz * v[2];
  v[0] = a;
  v[1] = b;
  v[2] = c;
}

void align_gravity_pca(float lin[][3], float gyro[][3], const float grav[][3], int n) {
  for (int i = 0; i < n; i++) {
    rotate_to_up(lin[i], grav[i]);
    rotate_to_up(gyro[i], grav[i]);
  }

  // PCA of the horizontal part (x, y) of lin: the main direction of a 2x2 covariance has a closed form.
  float mx = 0, my = 0;
  for (int i = 0; i < n; i++) {
    mx += lin[i][0];
    my += lin[i][1];
  }
  mx /= n;
  my /= n;
  float sxx = 0, syy = 0, sxy = 0;
  for (int i = 0; i < n; i++) {
    float dx = lin[i][0] - mx, dy = lin[i][1] - my;
    sxx += dx * dx;
    syy += dy * dy;
    sxy += dx * dy;
  }
  float angle = 0.5f * atan2f(2 * sxy, sxx - syy);
  float c = cosf(angle), s = sinf(angle);

  // PCA gives no sign; choose it so that the motion along the direction is skewed to the positive side.
  float skew = 0;
  for (int i = 0; i < n; i++) {
    float p = c * (lin[i][0] - mx) + s * (lin[i][1] - my);
    skew += p * p * p;
  }
  if (skew < 0) {
    c = -c;
    s = -s;
  }

  for (int i = 0; i < n; i++) {
    float lx = lin[i][0], ly = lin[i][1], gx = gyro[i][0], gy = gyro[i][1];
    lin[i][0] = c * lx + s * ly;
    lin[i][1] = -s * lx + c * ly;
    gyro[i][0] = c * gx + s * gy;
    gyro[i][1] = -s * gx + c * gy;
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
