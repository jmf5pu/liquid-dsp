#ifndef LIQUID_ACCELERATOR_BENCH_H
#define LIQUID_ACCELERATOR_BENCH_H

enum workload {
    FFT,
    SPECTRUM,
    CHANNELIZER,
    DIRECT_FIR,
    FFT_FIR,
    RESAMPLER,
};

struct bench_case {
    const char *name;
    enum workload workload;
    unsigned int size;  // FFT length, channel count, or samples per filter block
    unsigned int batch; // Logical frames, hops, blocks, or resampling groups
    unsigned int taps;  // FIR length or prototype filter semi-length
    unsigned int interp;
    unsigned int decim;
    unsigned int inputs;
    unsigned int outputs;
};

struct bench_state;

// The runner owns host buffers for the lifetime of the prepared state.
// Input and complex output use the host C liquid_float_complex layout.
// Spectrum output is float.
// Each run consumes the complete submission, preserving streaming state,
// and returns only when its output is ready for the host to read.
struct bench_backend {
    const char *name;
    struct bench_state *(*prepare)(const struct bench_case *,
                                  void *input, void *output);
    int (*run)(struct bench_state *);
    void (*destroy)(struct bench_state *);
};

#ifdef __cplusplus
extern "C" {
#endif

extern const struct bench_backend accelerator_bench_backend;

#ifdef __cplusplus
}
#endif

#endif
