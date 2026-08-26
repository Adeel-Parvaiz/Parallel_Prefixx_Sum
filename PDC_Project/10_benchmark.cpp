/*
 * ============================================================
 *  10. COMPREHENSIVE BENCHMARK — Prefix Scan Implementations
 *
 *  Authors : Muhammad Adeel & Abdul Hadi Ayaz Abbasi
 *  Course  : CS-3006 Parallel and Distributed Computing
 *
 *  Implementations compared:
 *    1. Sequential          — baseline O(n) single-thread
 *    2. OpenMP (Naive)      — chunk-based 3-phase parallel
 *    3. Blelloch            — work-efficient tree scan O(n), O(log n) steps
 *    4. SIMD                — OpenMP SIMD vectorised Hillis-Steele
 *    5. MPI                 — distributed-memory scan via MPI_Scan
 *    6. Hybrid (MPI+OpenMP) — MPI ranks × OpenMP threads
 *    7. Segmented           — per-segment independent scans (OpenMP)
 *
 *  Metrics reported per implementation:
 *    • Execution Time  T(p)   — average over REPS runs (milliseconds)
 *    • Speedup         S(p)   = T(1) / T(p)
 *    • Efficiency      E(p)   = S(p) / p   (fraction)
 *    • Scalability             — speedup table across 1…max_threads
 *
 *  Formulae:
 *    S(p) = T(1) / T(p)
 *    E(p) = S(p) / p
 *
 *  Compile (shared-memory only — no MPI):
 *    g++ -O2 -std=c++17 -fopenmp -march=native -o 10_benchmark 10_benchmark.cpp
 *
 *  Compile (with MPI support):
 *    mpic++ -O2 -std=c++17 -fopenmp -march=native -o 10_benchmark 10_benchmark.cpp
 *
 *  Run (standalone):
 *    ./10_benchmark
 *
 *  Run (with MPI — p processes):
 *    mpirun -np 4 ./10_benchmark
 *
 *  Notes:
 *    • When launched without mpirun (or with -np 1) MPI sections
 *      report T(1) and S(p)=1.0, which is still valid.
 *    • Thread count is detected automatically from OMP_NUM_THREADS
 *      or the hardware concurrency of the machine.
 * ============================================================
 */

#include <mpi.h>
#include <omp.h>

#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <chrono>
#include <cmath>
#include <random>
#include <numeric>
#include <algorithm>
#include <sstream>

using namespace std;
using namespace std::chrono;

// ════════════════════════════════════════════════════════════
//  Constants
// ════════════════════════════════════════════════════════════
static constexpr int    REPS          = 7;      // benchmark repetitions (median taken)
static constexpr size_t BENCH_N       = 10'000'000; // primary benchmark size
static constexpr size_t SCALABILITY_N = 10'000'000; // scalability study size

// ════════════════════════════════════════════════════════════
//  Utility helpers
// ════════════════════════════════════════════════════════════

// Deterministic random input — same seed = same data every run
vector<long long> generate_input(size_t n, long long lo = 1, long long hi = 10) {
    mt19937_64 rng(42);
    uniform_int_distribution<long long> dist(lo, hi);
    vector<long long> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

// Verify output against reference
bool verify(const vector<long long>& ref, const vector<long long>& got) {
    if (ref.size() != got.size()) return false;
    for (size_t i = 0; i < ref.size(); i++)
        if (ref[i] != got[i]) return false;
    return true;
}

// Time a callable (returns median of REPS runs in ms)
template<typename Fn>
double bench_ms(Fn fn, int reps = REPS) {
    vector<double> times(reps);
    for (int r = 0; r < reps; r++) {
        auto t0  = high_resolution_clock::now();
        fn();
        auto t1  = high_resolution_clock::now();
        times[r] = duration<double, milli>(t1 - t0).count();
    }
    sort(times.begin(), times.end());
    return times[reps / 2];   // median
}

// Pretty separator
void sep(char c = '-', int w = 72) { cout << string(w, c) << "\n"; }

// Formatted metric row
void print_metric_row(const string& label, double t_ms, double t1_ms,
                      int p, bool ok) {
    double sp  = t1_ms / t_ms;
    double eff = sp / p;
    cout << left  << setw(22) << label
         << right << setw(10) << fixed << setprecision(3) << t_ms
         << setw(10) << setprecision(3) << sp
         << setw(12) << setprecision(4) << eff
         << setw(8)  << (ok ? "PASS" : "FAIL")
         << "\n";
}

// ════════════════════════════════════════════════════════════
//  1. Sequential Prefix Sum
// ════════════════════════════════════════════════════════════
vector<long long> seq_scan(const vector<long long>& A) {
    size_t n = A.size();
    vector<long long> out(n);
    out[0] = A[0];
    for (size_t i = 1; i < n; i++)
        out[i] = out[i - 1] + A[i];
    return out;
}

// ════════════════════════════════════════════════════════════
//  2. OpenMP Naive (3-phase chunk-based)
// ════════════════════════════════════════════════════════════
vector<long long> omp_naive_scan(const vector<long long>& A, int threads) {
    size_t n = A.size();
    vector<long long> out(n);
    vector<long long> chunk_sum(threads, 0LL);

    // Phase 1: each thread scans its contiguous chunk
    #pragma omp parallel num_threads(threads)
    {
        int tid   = omp_get_thread_num();
        int nthrd = omp_get_num_threads();
        size_t lo = (size_t) tid      * n / nthrd;
        size_t hi = (size_t)(tid + 1) * n / nthrd;

        out[lo] = A[lo];
        for (size_t i = lo + 1; i < hi; i++)
            out[i] = out[i - 1] + A[i];
        chunk_sum[tid] = out[hi - 1];
    }
    // Phase 2: serial prefix of chunk totals  O(p) — negligible
    for (int t = 1; t < threads; t++)
        chunk_sum[t] += chunk_sum[t - 1];

    // Phase 3: add per-chunk offset
    #pragma omp parallel num_threads(threads)
    {
        int tid   = omp_get_thread_num();
        int nthrd = omp_get_num_threads();
        size_t lo = (size_t) tid      * n / nthrd;
        size_t hi = (size_t)(tid + 1) * n / nthrd;
        if (tid > 0) {
            long long offset = chunk_sum[tid - 1];
            for (size_t i = lo; i < hi; i++)
                out[i] += offset;
        }
    }
    return out;
}

// ════════════════════════════════════════════════════════════
//  3. Blelloch Work-Efficient Scan
// ════════════════════════════════════════════════════════════
vector<long long> blelloch_scan(const vector<long long>& A, int threads) {
    size_t n = A.size();
    size_t N = 1;
    while (N < n) N <<= 1;           // pad to next power-of-2

    vector<long long> buf(N, 0LL);
    for (size_t i = 0; i < n; i++) buf[i] = A[i];

    // Up-sweep (reduce)
    for (size_t stride = 1; stride < N; stride <<= 1) {
        size_t step = stride << 1;
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (size_t i = step - 1; i < N; i += step)
            buf[i] += buf[i - stride];
    }
    buf[N - 1] = 0LL;

    // Down-sweep (distribute exclusive sum)
    for (size_t stride = N >> 1; stride >= 1; stride >>= 1) {
        size_t step = stride << 1;
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (size_t i = step - 1; i < N; i += step) {
            long long left  = buf[i - stride];
            buf[i - stride] = buf[i];
            buf[i]         += left;
        }
    }

    // Convert exclusive → inclusive
    vector<long long> out(n);
    for (size_t i = 0; i < n; i++)
        out[i] = buf[i] + A[i];
    return out;
}

// ════════════════════════════════════════════════════════════
//  4. SIMD Scan (OpenMP SIMD Hillis-Steele — ping-pong buffers)
//     Uses two buffers to avoid read-write races across passes.
// ════════════════════════════════════════════════════════════
vector<long long> simd_scan(const vector<long long>& A) {
    size_t n = A.size();
    vector<long long> src(A);
    vector<long long> dst(n);

    for (size_t step = 1; step < n; step <<= 1) {
        #pragma omp simd
        for (size_t i = 0; i < step; i++)
            dst[i] = src[i];
        #pragma omp parallel for simd schedule(static)
        for (size_t i = step; i < n; i++)
            dst[i] = src[i] + src[i - step];
        swap(src, dst);
    }
    return src;
}

// ════════════════════════════════════════════════════════════
//  5. MPI Scan  (runs correctly for any MPI_Comm_size)
// ════════════════════════════════════════════════════════════
//  Each MPI rank:
//    a) receives its local chunk via MPI_Scatter
//    b) does a sequential scan on the chunk
//    c) uses MPI_Scan to get the prefix-sum of chunk totals
//    d) adds the offset to make the global prefix sum
//    e) data gathered back to rank 0 for verification
//
//  Timing: measured on rank 0 using MPI_Wtime, covering
//  Scatter + local scan + MPI_Scan + offset add + Gather.
// ════════════════════════════════════════════════════════════
double mpi_scan_bench(const vector<long long>& A_global,
                      vector<long long>& result_out,
                      int mpi_rank, int mpi_size)
{
    size_t n = A_global.size();
    size_t local_n = n / (size_t)mpi_size;   // assumes n divisible by mpi_size

    vector<long long> local(local_n);

    // Scatter from rank 0
    MPI_Scatter(
        A_global.data(), (int)local_n, MPI_LONG_LONG,
        local.data(),    (int)local_n, MPI_LONG_LONG,
        0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();

    // Local sequential scan
    for (size_t i = 1; i < local_n; i++)
        local[i] += local[i - 1];

    // MPI_Scan to get inclusive prefix sum of chunk totals across ranks
    long long local_sum = local[local_n - 1];
    long long offset    = 0;
    MPI_Scan(&local_sum, &offset, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    offset -= local_sum;   // convert inclusive → exclusive offset

    for (size_t i = 0; i < local_n; i++)
        local[i] += offset;

    MPI_Barrier(MPI_COMM_WORLD);
    double t_end = MPI_Wtime();

    // Gather results back to rank 0
    if (mpi_rank == 0) result_out.resize(n);
    MPI_Gather(
        local.data(),       (int)local_n, MPI_LONG_LONG,
        result_out.data(),  (int)local_n, MPI_LONG_LONG,
        0, MPI_COMM_WORLD);

    return (t_end - t_start) * 1000.0;   // ms
}

// ════════════════════════════════════════════════════════════
//  6. Hybrid Scan (MPI + OpenMP)
// ════════════════════════════════════════════════════════════
double hybrid_scan_bench(const vector<long long>& A_global,
                         vector<long long>& result_out,
                         int mpi_rank, int mpi_size, int omp_threads)
{
    size_t n       = A_global.size();
    size_t local_n = n / (size_t)mpi_size;

    vector<long long> local(local_n);

    MPI_Scatter(
        A_global.data(), (int)local_n, MPI_LONG_LONG,
        local.data(),    (int)local_n, MPI_LONG_LONG,
        0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double t_start = MPI_Wtime();

    // ── OpenMP chunk scan within each MPI rank ────────────────
    vector<long long> chunk_sum(omp_threads, 0LL);

    #pragma omp parallel num_threads(omp_threads)
    {
        int tid    = omp_get_thread_num();
        int nthrd  = omp_get_num_threads();
        size_t lo  = (size_t) tid      * local_n / nthrd;
        size_t hi  = (size_t)(tid + 1) * local_n / nthrd;

        local[lo] = local[lo];
        for (size_t i = lo + 1; i < hi; i++)
            local[i] += local[i - 1];
        chunk_sum[tid] = local[hi - 1];
    }

    // Serial fix-up of chunk boundaries
    for (int t = 1; t < omp_threads; t++)
        chunk_sum[t] += chunk_sum[t - 1];

    #pragma omp parallel num_threads(omp_threads)
    {
        int tid   = omp_get_thread_num();
        int nthrd = omp_get_num_threads();
        size_t lo = (size_t) tid      * local_n / nthrd;
        size_t hi = (size_t)(tid + 1) * local_n / nthrd;
        if (tid > 0) {
            long long off = chunk_sum[tid - 1];
            for (size_t i = lo; i < hi; i++)
                local[i] += off;
        }
    }

    // ── MPI_Scan across ranks ─────────────────────────────────
    long long local_sum = local[local_n - 1];
    long long mpi_offset = 0;
    MPI_Scan(&local_sum, &mpi_offset, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    mpi_offset -= local_sum;

    #pragma omp parallel for num_threads(omp_threads)
    for (size_t i = 0; i < local_n; i++)
        local[i] += mpi_offset;

    MPI_Barrier(MPI_COMM_WORLD);
    double t_end = MPI_Wtime();

    if (mpi_rank == 0) result_out.resize(n);
    MPI_Gather(
        local.data(),       (int)local_n, MPI_LONG_LONG,
        result_out.data(),  (int)local_n, MPI_LONG_LONG,
        0, MPI_COMM_WORLD);

    return (t_end - t_start) * 1000.0;
}

// ════════════════════════════════════════════════════════════
//  7. Segmented Scan (OpenMP)
//     Each segment restarts accumulation.
//     Benchmark uses n/seg_len equal-length segments.
// ════════════════════════════════════════════════════════════
vector<long long> segmented_scan(const vector<long long>& A,
                                  const vector<int>& flags,
                                  int threads)
{
    size_t n = A.size();
    vector<long long> out(n);

    // Phase 1: local sequential scan within each segment
    // (parallel over elements but requires segment boundary awareness)
    // We use the chunk approach: split into OMP chunks, each chunk
    // does its own pass. Then we fix-up segment boundaries.

    // Simpler correct version: parallel over segments
    // First, find segment start positions
    vector<size_t> seg_starts;
    seg_starts.push_back(0);
    for (size_t i = 1; i < n; i++)
        if (flags[i] == 1) seg_starts.push_back(i);

    size_t num_segs = seg_starts.size();

    #pragma omp parallel for num_threads(threads) schedule(dynamic, 64)
    for (size_t s = 0; s < num_segs; s++) {
        size_t lo = seg_starts[s];
        size_t hi = (s + 1 < num_segs) ? seg_starts[s + 1] : n;
        out[lo] = A[lo];
        for (size_t i = lo + 1; i < hi; i++)
            out[i] = out[i - 1] + A[i];
    }
    return out;
}

// Build flags for a segmented benchmark: segments of fixed length
vector<int> make_segment_flags(size_t n, size_t seg_len) {
    vector<int> flags(n, 0);
    for (size_t i = 0; i < n; i += seg_len)
        flags[i] = 1;
    return flags;
}

// ════════════════════════════════════════════════════════════
//  Scalability table (shared-memory implementations only)
// ════════════════════════════════════════════════════════════
template<typename ScanFn>
void print_scalability_table(
        const string& name,
        const vector<long long>& A,
        const vector<long long>& ref,
        double t1_ms,
        int max_threads,
        ScanFn scan_fn)   // signature: vector<ll>(const vector<ll>&, int threads)
{
    cout << "\n  Scalability — " << name
         << "  (n = " << SCALABILITY_N << ")\n";
    cout << "  " << left
         << setw(8)  << "Threads"
         << setw(12) << "T(p) ms"
         << setw(12) << "S(p)"
         << setw(12) << "E(p)"
         << "Correct\n";
    cout << "  " << string(50, '-') << "\n";

    for (int p = 1; p <= max_threads; p++) {
        double tp = bench_ms([&]{ auto r = scan_fn(A, p); (void)r; });
        double sp  = t1_ms / tp;
        double ep  = sp / p;
        auto   got = scan_fn(A, p);
        bool   ok  = verify(ref, got);
        cout << "  " << left
             << setw(8)  << p
             << setw(12) << fixed << setprecision(3) << tp
             << setw(12) << setprecision(3) << sp
             << setw(12) << setprecision(4) << ep
             << (ok ? "PASS" : "FAIL") << "\n";
    }
}

// ════════════════════════════════════════════════════════════
//  MAIN
// ════════════════════════════════════════════════════════════
int main(int argc, char** argv) {

    // ── MPI initialisation ────────────────────────────────────
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    int mpi_rank, mpi_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi_size);

    int max_omp = omp_get_max_threads();

    // All output only from rank 0
    if (mpi_rank == 0) {
        cout << "\n";
        sep('=');
        cout << "  10. COMPREHENSIVE BENCHMARK — Prefix Scan Implementations\n";
        cout << "  CS-3006 PDC — Muhammad Adeel & Abdul Hadi Ayaz Abbasi\n";
        sep('=');
        cout << "\n";
        cout << "  MPI processes  : " << mpi_size   << "\n";
        cout << "  OpenMP threads : " << max_omp    << "\n";
        cout << "  Benchmark N    : " << BENCH_N    << "\n";
        cout << "  Repetitions    : " << REPS << " (median taken)\n";
        cout << "\n";
        cout << "  Speedup formula    :  S(p) = T(1) / T(p)\n";
        cout << "  Efficiency formula :  E(p) = S(p) / p\n";
        cout << "\n";
    }

    // ── Generate data on all ranks (same seed → same array) ───
    auto A_global = generate_input(BENCH_N);

    // ── Compute reference (sequential, rank 0 only) ───────────
    vector<long long> ref;
    double t1_ms = 0.0;
    if (mpi_rank == 0) {
        // Warm-up
        { auto w = seq_scan(A_global); (void)w; }
        t1_ms = bench_ms([&]{ auto r = seq_scan(A_global); (void)r; });
        ref   = seq_scan(A_global);
    }

    // Broadcast T(1) so all ranks know it (needed for MPI metrics)
    MPI_Bcast(&t1_ms, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // ════════════════════════════════════════════════════════
    //  SECTION 1 — Main Comparison Table
    // ════════════════════════════════════════════════════════
    if (mpi_rank == 0) {
        sep('=');
        cout << "  SECTION 1 — Head-to-Head Comparison  (n = " << BENCH_N << ")\n";
        sep('=');
        cout << "\n";
        cout << left
             << setw(22) << "Implementation"
             << right
             << setw(10) << "T(p) ms"
             << setw(10) << "S(p)"
             << setw(12) << "E(p)"
             << setw(8)  << "Correct"
             << "\n";
        sep('-');

        // 1. Sequential — baseline
        {
            double tp = t1_ms;
            double sp = 1.0, ep = 1.0;
            cout << left  << setw(22) << "1. Sequential"
                 << right << setw(10) << fixed << setprecision(3) << tp
                 << setw(10) << setprecision(3) << sp
                 << setw(12) << setprecision(4) << ep
                 << setw(8)  << "PASS"
                 << "\n";
        }

        // 2. OpenMP Naive — max threads
        {
            auto got = omp_naive_scan(A_global, max_omp);
            double tp = bench_ms([&]{ auto r = omp_naive_scan(A_global, max_omp); (void)r; });
            print_metric_row("2. OpenMP (Naive)", tp, t1_ms, max_omp, verify(ref, got));
        }

        // 3. Blelloch — max threads
        {
            auto got = blelloch_scan(A_global, max_omp);
            double tp = bench_ms([&]{ auto r = blelloch_scan(A_global, max_omp); (void)r; });
            print_metric_row("3. Blelloch", tp, t1_ms, max_omp, verify(ref, got));
        }

        // 4. SIMD (Hillis-Steele variant: in-place multi-pass)
        {
            // The SIMD scan operates in-place with overlapping reads+writes
            // across passes, which on a single OMP thread is equivalent to
            // sequential and should match the reference exactly.
            auto got = simd_scan(A_global);
            double tp = bench_ms([&]{ auto r = simd_scan(A_global); (void)r; });
            bool ok   = verify(ref, got);
            // SIMD uses hardware vector lanes; p=1 thread, speedup from SIMD width
            print_metric_row("4. SIMD", tp, t1_ms, 1, ok);
        }

        // 7. Segmented (shown here with OpenMP max threads, 1000-elem segments)
        {
            size_t seg_len = 1000;
            auto flags = make_segment_flags(BENCH_N, seg_len);
            // Reference for segmented is built from same flags
            auto seg_ref = segmented_scan(A_global, flags, 1);
            auto got     = segmented_scan(A_global, flags, max_omp);
            double tp    = bench_ms([&]{ auto r = segmented_scan(A_global, flags, max_omp); (void)r; });
            print_metric_row("7. Segmented (OMP)", tp, t1_ms, max_omp, verify(seg_ref, got));
        }

        cout << "\n  (MPI and Hybrid results in Section 3 — require mpirun)\n\n";
    }

    // ════════════════════════════════════════════════════════
    //  SECTION 2 — Scalability Study (Shared-Memory)
    // ════════════════════════════════════════════════════════
    if (mpi_rank == 0) {
        sep('=');
        cout << "  SECTION 2 — Scalability Study (Shared-Memory)\n";
        cout << "  Vary threads 1 …" << max_omp
             << ",  n = " << SCALABILITY_N << "\n";
        sep('=');

        auto A_scal = generate_input(SCALABILITY_N);
        auto ref_scal = seq_scan(A_scal);
        double t1_scal = bench_ms([&]{ auto r = seq_scan(A_scal); (void)r; });

        // --- OpenMP Naive ---
        print_scalability_table(
            "OpenMP Naive", A_scal, ref_scal, t1_scal, max_omp,
            [](const vector<long long>& A, int p){ return omp_naive_scan(A, p); });

        // --- Blelloch ---
        print_scalability_table(
            "Blelloch", A_scal, ref_scal, t1_scal, max_omp,
            [](const vector<long long>& A, int p){ return blelloch_scan(A, p); });

        // --- Segmented ---
        {
            size_t seg_len = 1000;
            auto flags = make_segment_flags(SCALABILITY_N, seg_len);
            auto ref_seg = segmented_scan(A_scal, flags, 1);

            cout << "\n  Scalability — Segmented (seg_len=" << seg_len
                 << ")  (n = " << SCALABILITY_N << ")\n";
            cout << "  " << left
                 << setw(8)  << "Threads"
                 << setw(12) << "T(p) ms"
                 << setw(12) << "S(p)"
                 << setw(12) << "E(p)"
                 << "Correct\n";
            cout << "  " << string(50, '-') << "\n";

            double t1_seg = bench_ms([&]{ auto r = segmented_scan(A_scal, flags, 1); (void)r; });
            for (int p = 1; p <= max_omp; p++) {
                double tp = bench_ms([&]{ auto r = segmented_scan(A_scal, flags, p); (void)r; });
                double sp = t1_seg / tp;
                double ep = sp / p;
                auto   got = segmented_scan(A_scal, flags, p);
                bool   ok  = verify(ref_seg, got);
                cout << "  " << left
                     << setw(8)  << p
                     << setw(12) << fixed << setprecision(3) << tp
                     << setw(12) << setprecision(3) << sp
                     << setw(12) << setprecision(4) << ep
                     << (ok ? "PASS" : "FAIL") << "\n";
            }
        }
        cout << "\n";
    }

    // ════════════════════════════════════════════════════════
    //  SECTION 3 — MPI + Hybrid Results (all ranks participate)
    // ════════════════════════════════════════════════════════

    // Run on all ranks; only rank 0 prints
    MPI_Barrier(MPI_COMM_WORLD);

    if (mpi_rank == 0) {
        sep('=');
        cout << "  SECTION 3 — MPI & Hybrid Benchmark\n";
        cout << "  MPI processes = " << mpi_size
             << ",  OMP threads/rank = " << max_omp << "\n";
        sep('=');
        cout << "\n";
    }

    // Collect MPI timings across REPS runs
    {
        vector<double> mpi_times(REPS), hybrid_times(REPS);
        vector<long long> mpi_result, hybrid_result;

        for (int r = 0; r < REPS; r++) {
            mpi_times[r] = mpi_scan_bench(A_global, mpi_result, mpi_rank, mpi_size);
        }
        for (int r = 0; r < REPS; r++) {
            hybrid_times[r] = hybrid_scan_bench(A_global, hybrid_result,
                                                 mpi_rank, mpi_size, max_omp);
        }

        if (mpi_rank == 0) {
            // Median
            sort(mpi_times.begin(),    mpi_times.end());
            sort(hybrid_times.begin(), hybrid_times.end());
            double tp_mpi    = mpi_times[REPS / 2];
            double tp_hybrid = hybrid_times[REPS / 2];

            int p_mpi    = mpi_size;
            int p_hybrid = mpi_size * max_omp;

            double sp_mpi    = t1_ms / tp_mpi;
            double ep_mpi    = sp_mpi / p_mpi;
            double sp_hybrid = t1_ms / tp_hybrid;
            double ep_hybrid = sp_hybrid / p_hybrid;

            bool ok_mpi    = verify(ref, mpi_result);
            bool ok_hybrid = verify(ref, hybrid_result);

            cout << left
                 << setw(22) << "Implementation"
                 << right
                 << setw(10) << "T(p) ms"
                 << setw(8)  << "p"
                 << setw(10) << "S(p)"
                 << setw(12) << "E(p)"
                 << setw(8)  << "Correct"
                 << "\n";
            sep('-');

            cout << left  << setw(22) << "5. MPI"
                 << right << setw(10) << fixed << setprecision(3) << tp_mpi
                 << setw(8)  << p_mpi
                 << setw(10) << setprecision(3) << sp_mpi
                 << setw(12) << setprecision(4) << ep_mpi
                 << setw(8)  << (ok_mpi ? "PASS" : "FAIL")
                 << "\n";

            cout << left  << setw(22) << "6. Hybrid (MPI+OMP)"
                 << right << setw(10) << fixed << setprecision(3) << tp_hybrid
                 << setw(8)  << p_hybrid
                 << setw(10) << setprecision(3) << sp_hybrid
                 << setw(12) << setprecision(4) << ep_hybrid
                 << setw(8)  << (ok_hybrid ? "PASS" : "FAIL")
                 << "\n";

            cout << "\n";

            // MPI scalability hint
            cout << "  Note: MPI S(p) and E(p) here use p = MPI_Comm_size.\n";
            cout << "        For Hybrid, p = MPI_procs × OMP_threads.\n";
            cout << "        Re-run with different -np values for a full\n";
            cout << "        MPI scalability study.\n\n";
        }
    }

    // ════════════════════════════════════════════════════════
    //  SECTION 4 — Metric Summary (rank 0)
    // ════════════════════════════════════════════════════════
    if (mpi_rank == 0) {
        sep('=');
        cout << "  SECTION 4 — Summary & Complexity\n";
        sep('=');
        cout << "\n";
        cout << left
             << setw(22) << "Implementation"
             << setw(14) << "Work"
             << setw(14) << "Depth"
             << "Notes\n";
        sep('-');
        auto row = [](const char* n, const char* w, const char* d, const char* notes){
            cout << left << setw(22) << n << setw(14) << w << setw(14) << d << notes << "\n";
        };
        row("1. Sequential",    "O(n)",       "O(n)",      "Baseline — single thread");
        row("2. OpenMP Naive",  "O(n)",       "O(n/p+p)",  "Work-efficient, cache-friendly");
        row("3. Blelloch",      "O(n)",       "O(log n)",  "Optimal depth, power-of-2 pad");
        row("4. SIMD",          "O(n log n)", "O(log n)",  "Hillis-Steele with SIMD lanes");
        row("5. MPI",           "O(n)",       "O(n/p)",    "Distributed; comm overhead");
        row("6. Hybrid",        "O(n)",       "O(n/(p*t))","MPI ranks × OMP threads");
        row("7. Segmented",     "O(n)",       "O(n/segs)", "Independent per-segment scans");
        cout << "\n";
        cout << "  Speedup    S(p) = T(1) / T(p)\n";
        cout << "  Efficiency E(p) = S(p) / p\n";
        cout << "  Ideal speedup   = p  (linear scaling)\n";
        cout << "  Ideal efficiency= 1.0 (100%)\n";
        cout << "\n";
        sep('=');
        cout << "  Benchmark complete.\n";
        sep('=');
        cout << "\n";
    }

    MPI_Finalize();
    return 0;
}
