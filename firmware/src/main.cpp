// HIL test: the PC sends 6DMG gestures over USB, the board runs the DSP (dsp.c) and the INT8 MLP from notebook 04,
// and sends back the model input and output so the PC can compare them with Python (notebooks/05_hil.ipynb).
//
// Message from the PC (little-endian): 'G', uint32 len, float32 g0[3], float32 acc[len][3], float32 gyro[len][3].
// acc in g, gyro in rad/s, uniform 60 Hz grid, g0 = gravity direction at the start of the gesture.
#include <Arduino.h>

#include "dsp.h"
#include "esp_timer.h"
#include "model_data.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

const int ARENA_SIZE = 32 * 1024;

alignas(16) static uint8_t tensor_arena[ARENA_SIZE];
static tflite::MicroMutableOpResolver<3> resolver;
static tflite::MicroInterpreter* interpreter;

static float acc[MAX_SAMPLES][3], gyro[MAX_SAMPLES][3], lin[MAX_SAMPLES][3];
static float lin_n[MODEL_N][3], gyro_n[MODEL_N][3], features[MODEL_N][6];
static int8_t quantized[MODEL_N * MODEL_CHANNELS];

void setup() {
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
  Serial.printf("{\"event\":\"ready\",\"model_bytes\":%u,\"arena_used\":%u}\n", g_model_len,
                (unsigned)interpreter->arena_used_bytes());
}

void loop() {
  // Without a pause the idle task never runs and the task watchdog prints errors into the serial stream.
  if (!Serial.available()) {
    delay(1);
    return;
  }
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

  TfLiteTensor* input = interpreter->input(0);
  TfLiteTensor* output = interpreter->output(0);

  int64_t t0 = esp_timer_get_time();
  remove_gravity(acc, gyro, len, MODEL_FS, MODEL_TAU, g0, lin);
  resample_to_n(lin, len, MODEL_N, lin_n);
  resample_to_n(gyro, len, MODEL_N, gyro_n);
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

  Serial.printf("{\"event\":\"result\",\"len\":%u,\"dsp_us\":%d,\"infer_us\":%d,\"input\":\"", (unsigned)len,
                (int)(t1 - t0), (int)(t2 - t1));
  for (int i = 0; i < MODEL_N * MODEL_CHANNELS; i++) Serial.printf("%02x", (uint8_t)quantized[i]);
  Serial.print("\",\"output\":[");
  for (int c = 0; c < MODEL_CLASSES; c++) Serial.printf(c ? ",%d" : "%d", output->data.int8[c]);
  Serial.println("]}");
}
