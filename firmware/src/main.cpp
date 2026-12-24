// First test: run the INT8 MLP from notebook 04 with TFLM and measure the inference time.
// Input is a constant "average gesture" (normalized value 0 everywhere); correctness is checked later in HIL.
#include <Arduino.h>
#include <math.h>

#include "esp_timer.h"
#include "model_data.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

const int ARENA_SIZE = 32 * 1024;
const int RUNS = 100;

alignas(16) static uint8_t tensor_arena[ARENA_SIZE];
static tflite::MicroMutableOpResolver<3> resolver;
static tflite::MicroInterpreter* interpreter;

void setup() {
  Serial.begin(115200);
  delay(2000);  // give the PC time to open the port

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
  TfLiteTensor* input = interpreter->input(0);
  TfLiteTensor* output = interpreter->output(0);
  for (int i = 0; i < MODEL_N * MODEL_CHANNELS; i++) input->data.int8[i] = input->params.zero_point;

  double sum = 0, sum_sq = 0;
  for (int r = 0; r < RUNS; r++) {
    int64_t start = esp_timer_get_time();
    interpreter->Invoke();
    double t = esp_timer_get_time() - start;
    sum += t;
    sum_sq += t * t;
  }
  double mean = sum / RUNS;
  double std = sqrt(sum_sq / RUNS - mean * mean);

  int best = 0;
  for (int c = 1; c < MODEL_CLASSES; c++)
    if (output->data.int8[c] > output->data.int8[best]) best = c;
  float score = (output->data.int8[best] - output->params.zero_point) * output->params.scale;

  Serial.printf("{\"event\":\"bench\",\"runs\":%d,\"latency_us_mean\":%.1f,\"latency_us_std\":%.1f,\"top\":\"%c\",\"score\":%.3f}\n",
                RUNS, mean, std, MODEL_LABELS[best], score);
  delay(2000);
}
