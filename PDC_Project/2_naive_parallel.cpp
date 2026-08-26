/*
 * ============================================================
 *  2. NAIVE PARALLEL PREFIX SUM (OpenMP — Chunk-based)
 *
 *  Authors : Muhammad Adeel & Abdul Hadi Ayaz Abbasi
 *  Course  : CS-3006 Parallel and Distributed Computing
 *
 *  Algorithm (3-phase):
 *    Phase 1 — Each thread does a sequential scan on its chunk.
 *    Phase 2 — Serial prefix sum of chunk totals (tiny, O(p)).
 *    Phase 3 — Each thread adds the offset from previous chunks.
 *
 *  Complexity:
 *    Work : O(n)          — work-efficient
 *    Time : O(n/p + p)   — near-linear speedup when n >> p
 *
 *  Why it's fast in practice:
 *    * Each thread accesses a contiguous memory chunk  → cache friendly
 *    * No false sharing between threads
 *    * Minimal synchronisation (one barrier between phases)
 *
 *  Compile:
 *    g++ -O2 -fopenmp -o 2_naive_parallel 2_naive_parallel.cpp
 *
 *  Run:
 *    ./2_naive_parallel
 * ============================================================
 */

#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <random>
#include <omp.h>

using namespace std;
using namespace std::chrono;

// ── Generate random input ─────────────────────────────────────
vector<long long> generate_input(size_t n, long long lo = 1, long long hi = 10) {
    mt19937_64 rng(42);
    uniform_int_distribution<long long> dist(lo, hi);
    vector<long long> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

// ── Sequential (reference for verification & baseline time) ───
vector<long long> sequential_prefix_sum(const vector<long long>& A) {
    size_t n = A.size();
    vector<long long> out(n);
    out[0] = A[0];
    for (size_t i = 1; i < n; i++)
        out[i] = out[i - 1] + A[i];
    return out;
}

// ── Naive Parallel Prefix Sum ─────────────────────────────────
vector<long long> naive_parallel_prefix_sum(const vector<long long>& A, int threads) {
    size_t n = A.size();
    vector<long long> out(n);
    vector<long long> chunk_sum(threads, 0);

    // ── Phase 1: each thread scans its own contiguous chunk ───
    #pragma omp parallel num_threads(threads)
    {
        int tid   = omp_get_thread_num();
        int nthrd = omp_get_num_threads();
        size_t lo = (size_t) tid      * n / nthrd;
        size_t hi = (size_t)(tid + 1) * n / nthrd;

        out[lo] = A[lo];
        for (size_t i = lo + 1; i < hi; i++)
            out[i] = out[i - 1] + A[i];

        chunk_sum[tid] = out[hi - 1];  // store chunk total
    }
    // implicit barrier here — all chunks done

    // ── Phase 2: prefix sum of chunk totals (serial, O(p)) ────
    for (int t = 1; t < threads; t++)
        chunk_sum[t] += chunk_sum[t - 1];

    // ── Phase 3: add offset to every chunk except the first ───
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

// ── Verify against reference ──────────────────────────────────
bool verify(const vector<long long>& ref, const vector<long long>& test) {
    for (size_t i = 0; i < ref.size(); i++)
        if (ref[i] != test[i]) return false;
    return true;
}

// ── Print first few elements ──────────────────────────────────
void print_vec(const string& label, const vector<long long>& v, size_t max_show = 10) {
    cout << label << ": [";
    for (size_t i = 0; i < min(v.size(), max_show); i++) {
        if (i) cout << ", ";
        cout << v[i];
    }
    if (v.size() > max_show) cout << " ...";
    cout << "]\n";
}

int main() {
    cout << "============================================================\n";
    cout << "  2. Naive Parallel Prefix Sum (OpenMP)\n";
    cout << "  CS-3006 PDC — Muhammad Adeel & Abdul Hadi Ayaz Abbasi\n";
    cout << "============================================================\n\n";

    int max_threads = omp_get_max_threads();
    cout << "Available threads on this machine: " << max_threads << "\n\n";

    // ── Small demo ────────────────────────────────────────────
    cout << "── Small Demo (n = 8, 2 threads) ──────────────────────────\n";
    vector<long long> demo = {1, 2, 3, 4, 5, 6, 7, 8};
    print_vec("Input ", demo);
    print_vec("Output", naive_parallel_prefix_sum(demo, 2));
    cout << "Expected: [1, 3, 6, 10, 15, 21, 28, 36]\n\n";

    // ── Correctness check ─────────────────────────────────────
    cout << "── Correctness Verification (n = 1,000,000) ────────────────\n";
    {
        size_t n = 1'000'000;
        auto A   = generate_input(n);
        auto ref = sequential_prefix_sum(A);
        for (int t = 1; t <= max_threads; t++) {
            auto res = naive_parallel_prefix_sum(A, t);
            cout << "  " << t << " thread(s): " << (verify(ref, res) ? "[PASS]" : "[FAIL]") << "\n";
        }
    }

    // ── Benchmark: vary input size ────────────────────────────
    cout << "\n── Benchmark: Input Size vs Time ───────────────────────────\n";
    cout << left
         << setw(12) << "N"
         << setw(10) << "Threads"
         << setw(14) << "Seq (ms)"
         << setw(16) << "Parallel (ms)"
         << setw(10) << "Speedup"
         << "\n";
    cout << string(62, '-') << "\n";

    vector<size_t> sizes = {100'000, 500'000, 1'000'000, 5'000'000, 10'000'000};

    for (size_t n : sizes) {
        auto A = generate_input(n);

        // sequential time
        double t_seq = 0;
        int reps = 5;
        for (int r = 0; r < reps; r++) {
            auto t0 = high_resolution_clock::now();
            auto o  = sequential_prefix_sum(A); (void)o;
            t_seq  += duration<double, milli>(high_resolution_clock::now() - t0).count();
        }
        t_seq /= reps;

        for (int t = 1; t <= max_threads; t++) {
            double t_par = 0;
            for (int r = 0; r < reps; r++) {
                auto t0 = high_resolution_clock::now();
                auto o  = naive_parallel_prefix_sum(A, t); (void)o;
                t_par  += duration<double, milli>(high_resolution_clock::now() - t0).count();
            }
            t_par /= reps;

            cout << left
                 << setw(12) << n
                 << setw(10) << t
                 << setw(14) << fixed << setprecision(3) << t_seq
                 << setw(16) << t_par
                 << setprecision(2)   << t_seq / t_par << "\n";
        }
        cout << "\n";
    }

    // ── Scalability: fixed n, vary threads ────────────────────
    cout << "── Scalability Study (n = 10,000,000) ──────────────────────\n";
    cout << left
         << setw(10) << "Threads"
         << setw(16) << "Time (ms)"
         << setw(12) << "Speedup"
         << "Efficiency\n";
    cout << string(50, '-') << "\n";
    {
        size_t n = 10'000'000;
        auto A   = generate_input(n);

        double t_seq = 0;
        for (int r = 0; r < 5; r++) {
            auto t0 = high_resolution_clock::now();
            auto o  = sequential_prefix_sum(A); (void)o;
            t_seq  += duration<double, milli>(high_resolution_clock::now() - t0).count();
        }
        t_seq /= 5;

        for (int t = 1; t <= max_threads; t++) {
            double t_par = 0;
            for (int r = 0; r < 5; r++) {
                auto t0 = high_resolution_clock::now();
                auto o  = naive_parallel_prefix_sum(A, t); (void)o;
                t_par  += duration<double, milli>(high_resolution_clock::now() - t0).count();
            }
            t_par /= 5;
            double sp  = t_seq / t_par;
            double eff = sp / t * 100.0;
            cout << left
                 << setw(10) << t
                 << setw(16) << fixed << setprecision(3) << t_par
                 << setw(12) << setprecision(2) << sp
                 << setprecision(1) << eff << "%\n";
        }
    }

    cout << "\n── Complexity ──────────────────────────────────────────────\n";
    cout << "  Work : O(n)        — work-efficient (same as sequential)\n";
    cout << "  Time : O(n/p + p)  — near-linear speedup for n >> p\n";
    cout << "  Best for: large arrays on multi-core CPUs\n";
    cout << "============================================================\n";
    return 0;
}
