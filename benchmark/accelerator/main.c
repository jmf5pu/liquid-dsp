#define _POSIX_C_SOURCE 200809L

#include <complex.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <liquid.h>

#include "bench.h"

static const struct bench_case cases[] = {
    // Name               Workload     Size  Batch Taps P  Q  Inputs       Outputs
    { "fft-1k-single",    FFT,         1024,  1,   0,   0, 0, 1024,        1024 },
    { "fft-1k-batch",     FFT,         1024, 64,   0,   0, 0, 1024 * 64,   1024 * 64 },
    { "fft-64k",          FFT,        65536,  1,   0,   0, 0, 65536,       65536 },
    { "spectrum-1k",     SPECTRUM,     1024, 16,   0,   0, 0, 256 * 16,   1024 },
    { "spectrum-4k",     SPECTRUM,     4096, 64,   0,   0, 0, 1024 * 64,   4096 },
    { "channelizer-64",  CHANNELIZER,   64,  8,   4,   0, 0, 32 * 8,     64 * 8 },
    { "channelizer-256", CHANNELIZER,  256, 64,   4,   0, 0, 128 * 64,    256 * 64 },
    { "fir-short",       DIRECT_FIR,   256,  1,  33,   0, 0, 256,        256 },
    { "fir-long",        DIRECT_FIR,  2048,  8, 513,   0, 0, 2048 * 8,    2048 * 8 },
    { "fftfilt-long",    FFT_FIR,     2048,  8, 513,   0, 0, 2048 * 8,    2048 * 8 },
    { "resample-up",     RESAMPLER,      0, 1024, 12,  3, 2, 2 * 1024,    3 * 1024 },
    { "resample-down",   RESAMPLER,      0, 4096, 12,  3, 8, 8 * 4096,    3 * 4096 },
};

static float next_sample(uint32_t *seed)
{
    *seed = *seed * UINT32_C(1664525) + UINT32_C(1013904223);
    return (float)(*seed >> 8) / 8388608.0f - 1.0f;
}

static int compare_times(const void *a, const void *b)
{
    double first = *(const double *)a;
    double second = *(const double *)b;
    return (first > second) - (first < second);
}

static void initialize_output(const struct bench_case *test, void *buffer)
{
    if (test->workload == SPECTRUM) {
        float *output = buffer;
        for (unsigned int i = 0; i < test->outputs; i++)
            output[i] = NAN;
    } else {
        liquid_float_complex *output = buffer;
        for (unsigned int i = 0; i < test->outputs; i++)
            output[i] = NAN;
    }
}

static int finite_output(const struct bench_case *test, const void *buffer)
{
    if (test->workload == SPECTRUM) {
        const float *output = buffer;
        for (unsigned int i = 0; i < test->outputs; i++) {
            if (!isfinite(output[i]))
                return 0;
        }
    } else {
        const liquid_float_complex *output = buffer;
        for (unsigned int i = 0; i < test->outputs; i++) {
            if (!isfinite(crealf(output[i])) || !isfinite(cimagf(output[i])))
                return 0;
        }
    }
    return 1;
}

static int run_case(const struct bench_case *test, unsigned int iterations)
{
    const struct bench_backend *backend = &accelerator_bench_backend;
    liquid_float_complex *input = malloc(test->inputs * sizeof(*input));
    size_t output_size = test->workload == SPECTRUM ? sizeof(float) : sizeof(*input);
    void *output = malloc(test->outputs * output_size);
    double *times = malloc(iterations * sizeof(*times));
    struct bench_state *state = NULL;
    const char *error = "buffer allocation failed";

    if (!input || !output || !times)
        goto cleanup;

    uint32_t seed = 1;
    for (unsigned int i = 0; i < test->inputs; i++) {
        float real = next_sample(&seed);
        float imag = next_sample(&seed);
        input[i] = real + imag * I;
    }

    error = "backend setup failed";
    state = backend->prepare(test, input, output);
    if (!state)
        goto cleanup;

    initialize_output(test, output);
    error = "warmup failed";
    for (unsigned int i = 0; i < 8; i++) {
        if (backend->run(state) != LIQUID_OK)
            goto cleanup;
    }

    double total = 0;
    for (unsigned int i = 0; i < iterations; i++) {
        struct timespec start, end;
        error = "monotonic clock failed";
        if (clock_gettime(CLOCK_MONOTONIC, &start) != 0)
            goto cleanup;
        int rc = backend->run(state);
        if (clock_gettime(CLOCK_MONOTONIC, &end) != 0)
            goto cleanup;
        error = "execution failed";
        if (rc != LIQUID_OK)
            goto cleanup;
        times[i] = (double)(end.tv_sec - start.tv_sec)
                   + 1e-9 * (double)(end.tv_nsec - start.tv_nsec);
        total += times[i];
    }

    error = "invalid output or timing";
    if (!finite_output(test, output) || total <= 0)
        goto cleanup;

    qsort(times, iterations, sizeof(*times), compare_times);
    unsigned int p50 = (50 * iterations + 99) / 100 - 1;
    unsigned int p99 = (99 * iterations + 99) / 100 - 1;
    printf("%s,%s,%u,%u,%u,%u,%u,%u,%u,%u,%.3f,%.3f,%.6f\n",
           backend->name, test->name, test->size, test->batch, test->taps,
           test->interp, test->decim, test->inputs, test->outputs, iterations,
           1e6 * times[p50], 1e6 * times[p99], 1e-6 * iterations * test->inputs / total);
    error = NULL;

cleanup:
    if (state)
        backend->destroy(state);
    free(times);
    free(output);
    free(input);
    if (error)
        fprintf(stderr, "%s/%s: %s\n", backend->name, test->name, error);
    return error == NULL ? EXIT_SUCCESS : EXIT_FAILURE;
}

int main(int argc, char **argv)
{
    const size_t count = sizeof(cases) / sizeof(cases[0]);
    if (argc == 2 && strcmp(argv[1], "--list") == 0) {
        for (size_t i = 0; i < count; i++)
            puts(cases[i].name);
        return EXIT_SUCCESS;
    }

    const char *name = argc > 1 ? argv[1] : "all";
    unsigned int iterations = 200;
    int valid_iterations = 1;
    if (argc == 3) {
        char *end;
        unsigned long value = strtoul(argv[2], &end, 10);
        valid_iterations = argv[2][0] >= '0' && argv[2][0] <= '9' &&
                           *end == '\0' && value >= 1 && value <= 100000;
        if (valid_iterations)
            iterations = (unsigned int)value;
    }

    size_t first = 0;
    size_t last = count;
    if (strcmp(name, "all") != 0) {
        while (first < count && strcmp(name, cases[first].name) != 0)
            first++;
        last = first + 1;
    }
    if (argc > 3 || !valid_iterations || first == count) {
        fprintf(stderr, "Usage: %s [--list | [CASE|all [ITERATIONS]]]\n", argv[0]);
        return EXIT_FAILURE;
    }

    puts("backend,case,size,batch,taps,interp,decim,input_samples,output_values,"
         "iterations,p50_us,p99_us,input_msamples_per_sec");
    for (size_t i = first; i < last; i++) {
        if (run_case(&cases[i], iterations) != EXIT_SUCCESS)
            return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
