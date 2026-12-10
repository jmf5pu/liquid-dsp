#include <complex.h>
#include <stdlib.h>

#include <liquid.h>

#include "bench.h"

struct bench_state {
    const struct bench_case *test;
    liquid_float_complex *input;
    void *output;
    void *object;
    fftplan *plans;
};

static void cpu_destroy(struct bench_state *state)
{
    if (state->plans) {
        for (unsigned int i = 0; i < state->test->batch; i++) {
            if (state->plans[i])
                fft_destroy_plan(state->plans[i]);
        }
        free(state->plans);
    }
    if (state->object) {
        switch (state->test->workload) {
        case FFT:         break;
        case SPECTRUM:    spgramcf_destroy(state->object); break;
        case CHANNELIZER: firpfbch2_crcf_destroy(state->object); break;
        case DIRECT_FIR:  firfilt_crcf_destroy(state->object); break;
        case FFT_FIR:     fftfilt_crcf_destroy(state->object); break;
        case RESAMPLER:   rresamp_crcf_destroy(state->object); break;
        }
    }
    free(state);
}

static struct bench_state *cpu_prepare(const struct bench_case *test,
                                       void *input, void *output)
{
    struct bench_state *state = calloc(1, sizeof(*state));
    if (!state)
        return NULL;
    state->test = test;
    state->input = input;
    state->output = output;

    switch (test->workload) {
    case FFT: {
        liquid_float_complex *samples = output;
        liquid_float_complex *source = input;
        state->plans = calloc(test->batch, sizeof(*state->plans));
        if (!state->plans)
            break;
        for (unsigned int i = 0; i < test->batch; i++) {
            state->plans[i] = fft_create_plan(test->size, source + i * test->size,
                                             samples + i * test->size,
                                             LIQUID_FFT_FORWARD, 0);
            if (!state->plans[i]) {
                cpu_destroy(state);
                return NULL;
            }
        }
        return state;
    }
    case SPECTRUM:
        state->object = spgramcf_create(test->size, LIQUID_WINDOW_KAISER,
                                        test->size / 2, test->size / 4);
        break;
    case CHANNELIZER:
        state->object = firpfbch2_crcf_create_kaiser(LIQUID_ANALYZER, test->size,
                                                    test->taps, 60.0f);
        break;
    case DIRECT_FIR:
    case FFT_FIR: {
        float *taps = malloc(test->taps * sizeof(*taps));
        if (!taps)
            break;
        if (liquid_firdes_kaiser(test->taps, 0.2f, 60.0f, 0.0f, taps) == LIQUID_OK) {
            if (test->workload == DIRECT_FIR)
                state->object = firfilt_crcf_create(taps, test->taps);
            else
                state->object = fftfilt_crcf_create(taps, test->taps, test->size);
        }
        free(taps);
        break;
    }
    case RESAMPLER:
        state->object = rresamp_crcf_create_kaiser(test->interp, test->decim,
                                                  test->taps, 0.45f, 60.0f);
        break;
    }

    if (state->object)
        return state;
    cpu_destroy(state);
    return NULL;
}

static int cpu_run(struct bench_state *state)
{
    const struct bench_case *test = state->test;
    liquid_float_complex *input = state->input;
    liquid_float_complex *output = state->output;

    switch (test->workload) {
    case FFT:
        for (unsigned int i = 0; i < test->batch; i++) {
            int rc = fft_execute(state->plans[i]);
            if (rc != LIQUID_OK)
                return rc;
        }
        return LIQUID_OK;
    case SPECTRUM: {
        int rc = spgramcf_write(state->object, input, test->inputs);
        return rc == LIQUID_OK ? spgramcf_get_psd(state->object, state->output) : rc;
    }
    case CHANNELIZER:
        for (unsigned int i = 0; i < test->batch; i++) {
            int rc = firpfbch2_crcf_execute(state->object, input + i * (test->size / 2),
                                           output + i * test->size);
            if (rc != LIQUID_OK)
                return rc;
        }
        return LIQUID_OK;
    case DIRECT_FIR:
        return firfilt_crcf_execute_block(state->object, input, test->inputs, output);
    case FFT_FIR:
        for (unsigned int i = 0; i < test->batch; i++) {
            int rc = fftfilt_crcf_execute(state->object, input + i * test->size,
                                         output + i * test->size);
            if (rc != LIQUID_OK)
                return rc;
        }
        return LIQUID_OK;
    case RESAMPLER:
        return rresamp_crcf_execute_block(state->object, input, test->batch, output);
    }
    return LIQUID_EINT;
}

const struct bench_backend accelerator_bench_backend = {
    .name = "cpu",
    .prepare = cpu_prepare,
    .run = cpu_run,
    .destroy = cpu_destroy,
};
