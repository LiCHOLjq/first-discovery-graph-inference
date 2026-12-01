# Email replay and fixed-batch certificate timing

This supplement reanalyses the SNAP email-Eu-core-temporal trace and benchmarks the Python implementation of the structural certificate. It uses Python 3.9 or later with NumPy. Obtain the timestamped input from [Stanford SNAP](https://snap.stanford.edu/data/email-Eu-core-temporal.html). The public research repository includes the input hash and fetch procedure. This package includes only derived counts, quantiles and reproducible code.

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B replay_certificate_audit.py email-Eu-core-temporal.txt.gz replay_certificate_audit.json --cpu 8 --passes 11
~~~

On Linux, choose an allowed logical CPU. On a machine without Linux affinity settings omit the CPU option. New host timings will vary. Code and input hashes, portable runtime metadata and per-pass quantiles are recorded in the JSON. The reference result came from a single logical CPU of the experimental Xeon server.

All controls use the same first-half historical graph and the same 89,111 held-out arrivals. The primary chronological policy has a cap of 32 events per elapsed day. The two deadline policies impose a 300- or 60-second maximum from the opening event, retaining events at an exact deadline, subject to the cap and the original (exclusive-end) day boundaries. Shuffled controls permute senders within day, preserving multiplicity and the 32-event cap. Discrete quantities use exact integer comparisons to the inclusive tolerance of 1/100. The replay records event-level gains *and* losses of certificate status internally and releases only their totals.

Per-root timings scan the unique members of an already-formed batch with the graph index resident. The separate whole-batch path starts from raw sender IDs, forms the distinct set and restores per-event outputs. Percentiles pool the calls of eleven complete passes following two warmups; index builds are timed separately. Clock overhead is reported and retained. These are Python execution timings on this workload, not serving latencies, model inference measurements or extrapolations to the CiteSeer benchmark.
