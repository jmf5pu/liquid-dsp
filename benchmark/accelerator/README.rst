Accelerator benchmarks
======================

Build and run
-------------

From the repository root, build a release binary with the benchmark target
enabled::

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_BENCHMARKS=ON
    cmake --build build --target accelerator_bench
    ./build/accelerator_bench --list
    ./build/accelerator_bench all 200 > cpu.csv
    ./build/accelerator_bench channelizer-256 1000

The default run measures 200 submissions per case. Use several runs on the
same machine and record the hardware, build flags, and whether FFTW and SIMD
are enabled when comparing results. The standalone FFT cases use the public
liquid FFT API. DSP objects that use the library's internal FFT selection
may use FFTW when the build finds it.

Workloads
---------

* Complex forward FFTs cover a single 1K transform, a batch of 64 1K
  transforms, and a single 64K transform.
* Spectrum estimation covers overlapping Kaiser windows with a length of
  half the FFT and a hop of one quarter of the FFT length. Each submission
  returns the current PSD in dB.
* Channelization covers 64 and 256 channels at 2x oversampling.
* FIR filtering covers a small direct FIR and a matched long-filter pair,
  with the same coefficients and input counts for direct and FFT convolution.
* Rational resampling covers 3/2 interpolation and 3/8 decimation.

Each case uses a fixed pseudorandom complex input block. The same block is
replayed, and streaming state persists across submissions. CSV reports
the case dimensions, input and output counts per submission, median and p99
submission latency in microseconds (nearest rank), and input throughput in
millions of samples per second. Throughput uses total input samples divided
by the sum of timed submission durations. Setup, eight warm-up submissions,
and a final finite-output check are outside the measured interval. The check
is a smoke test for output, with numerical parity tests needed for a new
backend.

Adding a CUDA adapter
---------------------

Build another executable from ``main.c`` and a backend source that defines
``accelerator_bench_backend`` in place of ``cpu.c``. The interface in ``bench.h``
can be included by CUDA C++ and keeps the case definitions, input generator,
timing, and CSV format shared. Cases describe a complete submission and
the CPU reference parameters. For resampling, ``batch`` is the number of
decimation groups. For channelization and resampling, ``taps`` is the prototype
semi-length rather than a full tap count.

Allocate reusable device buffers and plans in ``prepare``. Each ``run`` must read
the host input and return with the complete host output ready, including any
transfers and synchronization. The fixed host input allows reproducible runs.
Transfer it on each timed CUDA submission to measure host-to-host performance.
Use separately labeled measurements for workloads whose input and output stay
on the device.
