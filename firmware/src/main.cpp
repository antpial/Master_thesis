// Air-writing on the AtomS3R: DSP (dsp.c, frame "gravity_pca") + INT8 MLP from notebook 04.
//
// Live mode: hold the screen button while writing a letter in the air, release it, and the letter + confidence appear on the LCD.
// The BMI270 is read at 60 Hz (the 6DMG rate the model was trained on).
//
// HIL mode (notebooks/05_hil.ipynb): the PC sends 6DMG gestures over USB instead of the sensor, and gets back the model input and output.
// Message from the PC (little-endian): 'G', uint32 len, float32 g0[3], float32 acc[len][3], float32 gyro[len][3].
// acc in g, gyro in rad/s, uniform 60 Hz grid, g0 = gravity direction at the start of the gesture.
#include <M5Unified.h>

#include "dsp.h"
#include "esp_timer.h"
#include "model_data.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

const int ARENA_SIZE = 32 * 1024;
const int SAMPLE_US = 1000000 / MODEL_FS;
const int MIN_SAMPLES = 10;

alignas(16) static uint8_t tensor_arena[ARENA_SIZE];
static tflite::MicroMutableOpResolver<3> resolver;
static tflite::MicroInterpreter* interpreter;

static float acc[MAX_SAMPLES][3], gyro[MAX_SAMPLES][3], lin[MAX_SAMPLES][3], grav[MAX_SAMPLES][3];
static float lin_n[MODEL_N][3], gyro_n[MODEL_N][3], grav_n[MODEL_N][3], features[MODEL_N][6];
static int8_t quantized[MODEL_N * MODEL_CHANNELS];
static int dsp_us, infer_us;

// Live mode state.
static float g_live[3];  // gravity estimate, updated all the time so it is ready when the button is pressed
static float g_start[3];
static int live_len;
static int64_t next_sample_us;

static void recognize(int len, const float g0[3]) {
  TfLiteTensor* input = interpreter->input(0);
  int64_t t0 = esp_timer_get_time();
  remove_gravity(acc, gyro, len, MODEL_FS, MODEL_TAU, g0, lin, grav);
  resample_to_n(lin, len, MODEL_N, lin_n);
  resample_to_n(gyro, len, MODEL_N, gyro_n);
  resample_to_n(grav, len, MODEL_N, grav_n);
  align_gravity_pca(lin_n, gyro_n, grav_n, MODEL_N);
  for (int i = 0; i < MODEL_N; i++) {
    for (int c = 0; c < 3; c++) {
      features[i][c] = lin_n[i][c];
      features[i][3 + c] = gyro_n[i][c];
    }
  }
  quantize_input(features, MODEL_N, MODEL_MEAN, MODEL_STD, input->params.scale, input->params.zero_point, quantized);
  // A copy, because TFLM reuses the input tensor's memory for intermediate results during Invoke().
  memcpy(input->data.int8, quantized, sizeof(quantized));
  int64_t t1 = esp_timer_get_time();
  interpreter->Invoke();
  int64_t t2 = esp_timer_get_time();
  dsp_us = t1 - t0;
  infer_us = t2 - t1;
}

static void show(const char* big, const char* small) {
  M5.Display.fillScreen(TFT_BLACK);
  M5.Display.setTextDatum(middle_center);
  M5.Display.setTextSize(6);
  M5.Display.drawString(big, 64, 50);
  M5.Display.setTextSize(2);
  M5.Display.drawString(small, 64, 105);
}

static void handle_hil() {
  if (Serial.read() != 'G') return;
  uint32_t len;
  float g0[3];
  Serial.readBytes((uint8_t*)&len, 4);
  if (len < 2 || len > MAX_SAMPLES) {
    Serial.printf("{\"event\":\"error\",\"msg\":\"bad length %u\"}\n", (unsigned)len);
    return;
  }
  Serial.readBytes((uint8_t*)g0, sizeof(g0));
  Serial.readBytes((uint8_t*)acc, len * 3 * sizeof(float));
  Serial.readBytes((uint8_t*)gyro, len * 3 * sizeof(float));

  recognize(len, g0);

  TfLiteTensor* output = interpreter->output(0);
  Serial.printf("{\"event\":\"result\",\"len\":%u,\"dsp_us\":%d,\"infer_us\":%d,\"input\":\"", (unsigned)len, dsp_us,
                infer_us);
  for (int i = 0; i < MODEL_N * MODEL_CHANNELS; i++) Serial.printf("%02x", (uint8_t)quantized[i]);
  Serial.print("\",\"output\":[");
  for (int c = 0; c < MODEL_CLASSES; c++) Serial.printf(c ? ",%d" : "%d", output->data.int8[c]);
  Serial.println("]}");
}

static void live_sample() {
  float a[1][3], w[1][3], l[1][3], g[1][3];
  M5.Imu.getAccel(&a[0][0], &a[0][1], &a[0][2]);
  M5.Imu.getGyro(&w[0][0], &w[0][1], &w[0][2]);
  for (int c = 0; c < 3; c++) w[0][c] *= (float)M_PI / 180;  // M5Unified gives deg/s, the model was trained on rad/s

  if (M5.BtnA.wasPressed()) {
    memcpy(g_start, g_live, sizeof(g_start));
    live_len = 0;
    show("", "writing");
  }
  // The same gravity filter as in the gesture, one sample at a time.
  remove_gravity(a, w, 1, MODEL_FS, MODEL_TAU, g_live, l, g);
  memcpy(g_live, g[0], sizeof(g_live));

  if (M5.BtnA.isPressed() && live_len < MAX_SAMPLES) {
    memcpy(acc[live_len], a[0], sizeof(a[0]));
    memcpy(gyro[live_len], w[0], sizeof(w[0]));
    live_len++;
  }
  if (M5.BtnA.wasReleased()) {
    if (live_len < MIN_SAMPLES) {
      show("", "too short");
      return;
    }
    recognize(live_len, g_start);
    TfLiteTensor* output = interpreter->output(0);
    int best = 0;
    for (int c = 1; c < MODEL_CLASSES; c++) {
      if (output->data.int8[c] > output->data.int8[best]) best = c;
    }
    float score = (output->data.int8[best] - output->params.zero_point) * output->params.scale;
    char letter[2] = {MODEL_LABELS[best], 0};
    char percent[8];
    snprintf(percent, sizeof(percent), "%d%%", (int)(100 * score + 0.5f));
    show(letter, percent);
    Serial.printf("{\"event\":\"live\",\"len\":%d,\"letter\":\"%s\",\"score\":%.3f,\"dsp_us\":%d,\"infer_us\":%d}\n", live_len,
                  letter, score, dsp_us, infer_us);
  }
}

void setup() {
  auto cfg = M5.config();
  M5.begin(cfg);
  Serial.setRxBufferSize(16384);  // one gesture is up to 412 * 24 bytes
  Serial.begin(115200);
  Serial.setTimeout(2000);

  resolver.AddFullyConnected();
  resolver.AddReshape();
  resolver.AddSoftmax();
  static tflite::MicroInterpreter static_interpreter(tflite::GetModel(g_model), resolver, tensor_arena, ARENA_SIZE);
  interpreter = &static_interpreter;
  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("{\"event\":\"error\",\"msg\":\"AllocateTensors failed\"}");
    while (true) delay(1000);
  }

  M5.Imu.getAccel(&g_live[0], &g_live[1], &g_live[2]);
  next_sample_us = esp_timer_get_time();
  show("", "hold & write");
  Serial.printf("{\"event\":\"ready\",\"model_bytes\":%u,\"arena_used\":%u}\n", g_model_len,
                (unsigned)interpreter->arena_used_bytes());
}

void loop() {
  if (Serial.available()) {
    handle_hil();
    next_sample_us = esp_timer_get_time();
    return;
  }
  int64_t now = esp_timer_get_time();
  if (now < next_sample_us) {
    // Without a pause the idle task never runs and the task watchdog prints errors into the serial stream.
    delay(1);
    return;
  }
  // Fixed 60 Hz grid. If we fell far behind (e.g. while drawing), restart the grid instead of catching up.
  next_sample_us += SAMPLE_US;
  if (now - next_sample_us > SAMPLE_US) next_sample_us = now + SAMPLE_US;
  M5.update();
  live_sample();
}
