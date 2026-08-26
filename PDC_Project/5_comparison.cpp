/*
 * ============================================================
 *  5. COMPARISON — All Implementations Side-by-Side
 *
 *  Authors : Muhammad Adeel & Abdul Hadi Ayaz Abbasi
 *  Course  : CS-3006 Parallel and Distributed Computing
 *
 *  This file includes all four implementations and runs a
 *  full comparison: correctness + performance + scalability.
 *  Use this for your final Milestone-3 report results.
 *
 *  Compile:
 *    g++ -O2 -fopenmp -o 5_comparison 5_comparison.cpp
 *
 *  Run:
 *    ./5_comparison
 * ============================================================
 */

#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <random>
#include <string>
#include <omp.h>

using namespace std;
using namespace std::chrono;

// ─────────────────────────────────────────────────────────────
//  Input generator
// ─────────────────────────────────────────────────────────────
vector<long long> generate_input(size_t n, long long lo = 1, long long hi = 10) {
    mt19937_64 rng(42);
    uniform_int_distribution<long long> dist(lo, hi);
    vector<long long> v(n);
    for (auto& x : v) x = dist(rng);
    return v;
}

// ─────────────────────────────────────────────────────────────
//  1. Sequential Prefix Sum
// ─────────────────────────────────────────────────────────────
vector<long long> sequential(const vector<long long>& A) {
    size_t n = A.size();
    vector<long long> out(n);
    out[0] = A[0];
    for (size_t i = 1; i < n; i++)
        out[i] = out[i - 1] + A[i];
    return out;
}

// ─────────────────────────────────────────────────────────────
//  2. Naive Parallel (OpenMP chunk-based)
// ─────────────────────────────────────────────────────────────
vector<long long> naive_parallel(const vector<long long>& A, int threads) {
    size_t n = A.size();
    vector<long long> out(n);
    vector<long long> chunk_sum(threads, 0);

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
    for (int t = 1; t < threads; t++)
        chunk_sum[t] += chunk_sum[t - 1];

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

// ─────────────────────────────────────────────────────────────
//  3. Hillis-Steele Scan
// ─────────────────────────────────────────────────────────────
vector<long long> hillis_steele(const vector<long long>& A, int threads) {
    size_t n = A.size();
    vector<long long> src(A), dst(n);
    int steps = (int)ceil(log2((double)n));

    for (int d = 0; d < steps; d++) {
        size_t stride = (size_t)1 << d;
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (size_t i = 0; i < n; i++)
            dst[i] = (i >= stride) ? src[i] + src[i - stride] : src[i];
        swap(src, dst);
    }
    return src;
}

// ─────────────────────────────────────────────────────────────
//  4. Blelloch Work-Efficient Scan
// ─────────────────────────────────────────────────────────────
vector<long long> blelloch(const vector<long long>& A, int threads) {
    size_t n = A.size();
    size_t N = 1;
    while (N < n) N <<= 1;

    vector<long long> buf(N, 0LL);
    for (size_t i = 0; i < n; i++) buf[i] = A[i];

    // Up-sweep
    for (size_t stride = 1; stride < N; stride <<= 1) {
        size_t step = stride << 1;
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (size_t i = step - 1; i < N; i += step)
            buf[i] += buf[i - stride];
    }
    buf[N - 1] = 0;

    // Down-sweep
    for (size_t stride = N >> 1; stride >= 1; stride >>= 1) {
        size_t step = stride << 1;
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (size_t i = step - 1; i < N; i += step) {
            long long left  = buf[i - stride];
            buf[i - stride] = buf[i];
            buf[i]         += left;
        }
    }

    vector<long long> out(n);
    for (size_t i = 0; i < n; i++) out[i] = buf[i] + A[i];
    return out;
}

// ─────────────────────────────────────────────────────────────
//  Helpers
// ─────────────────────────────────────────────────────────────
bool verify(const vector<long long>& ref, const vector<long long>& test) {
    for (size_t i = 0; i < ref.size(); i++)
        if (ref[i] != test[i]) return false;
    return true;
}

template<typename Fn>
double bench(Fn fn, int reps = 5) {
    fn();  // warm-up
    double total = 0;
    for (int r = 0; r < reps; r++) {
        auto t0 = high_resolution_clock::now();
        fn();
        total += duration<double, milli>(high_resolution_clock::now() - t0).count();
    }
    return total / reps;
}

void separator(char c = '-', int w = 80) {
    cout << string(w, c) << "\n";
}

// ─────────────────────────────────────────────────────────────
//  MAIN
// ─────────────────────────────────────────────────────────────
int main() {
    cout << "============================================================\n";
    cout << "  5. Full Comparison — All Prefix Sum Implementations\n";
    cout << "  CS-3006 PDC — Muhammad Adeel & Abdul Hadi Ayaz Abbasi\n";
    cout << "============================================================\n\n";

    int max_threads = omp_get_max_threads();
    cout << "Available hardware threads: " << max_threads << "\n\n";

    // ═════════════════════════════════════════════════════════
    //  SECTION A: Correctness
    // ═════════════════════════════════════════════════════════
    cout << "═══ Section A: Correctness (n = 8 demo + n = 1,000,000) ════\n\n";

    // Small demo
    vector<long long> demo = {1, 2, 3, 4, 5, 6, 7, 8};
    cout << "Input: [1, 2, 3, 4, 5, 6, 7, 8]\n";
    cout << "Expected output: [1, 3, 6, 10, 15, 21, 28, 36]\n\n";

    auto show = [](const string& name, const vector<long long>& v) {
        cout << left << setw(22) << name << ": [";
        for (size_t i = 0; i < v.size(); i++) {
            if (i) cout << ", ";
            cout << v[i];
        }
        cout << "]\n";
    };

    show("1. Sequential",    sequential(demo));
    show("2. Naive Parallel", naive_parallel(demo, max_threads));
    show("3. Hillis-Steele",  hillis_steele(demo, max_threads));
    show("4. Blelloch",       blelloch(demo, max_threads));

    // Large correctness check
    cout << "\nCorrectness check (n = 1,000,000):\n";
    {
        size_t n = 1'000'000;
        auto A   = generate_input(n);
        auto ref = sequential(A);

        auto check = [&](const string& name, const vector<long long>& res) {
            cout << "  " << left << setw(20) << name
                 << (verify(ref, res) ? "[PASS]" : "[FAIL]") << "\n";
        };
        check("Naive Parallel",  naive_parallel(A, max_threads));
        check("Hillis-Steele",   hillis_steele(A, max_threads));
        check("Blelloch",        blelloch(A, max_threads));
    }

    // ═════════════════════════════════════════════════════════
    //  SECTION B: Performance vs Input Size
    // ═════════════════════════════════════════════════════════
    cout << "\n═══ Section B: Performance vs Input Size (" << max_threads << " threads) ════\n\n";
    separator();
    cout << left
         << setw(12) << "N"
         << setw(12) << "Seq(ms)"
         << setw(16) << "NaivePar(ms)"
         << setw(16) << "HillisSt(ms)"
         << setw(14) << "Blelloch(ms)"
         << setw(10) << "Sp(NP)"
         << setw(10) << "Sp(HS)"
         << "Sp(BL)\n";
    separator();

    vector<size_t> sizes = {100'000, 500'000, 1'000'000, 5'000'000, 10'000'000};

    for (size_t n : sizes) {
        auto A = generate_input(n);

        double t_seq = bench([&]{ auto o = sequential(A);                    (void)o; });
        double t_np  = bench([&]{ auto o = naive_parallel(A, max_threads);   (void)o; });
        double t_hs  = bench([&]{ auto o = hillis_steele(A, max_threads);    (void)o; });
        double t_bl  = bench([&]{ auto o = blelloch(A, max_threads);         (void)o; });

        cout << left
             << setw(12) << n
             << setw(12) << fixed << setprecision(2) << t_seq
             << setw(16) << t_np
             << setw(16) << t_hs
             << setw(14) << t_bl
             << setw(10) << setprecision(2) << t_seq / t_np
             << setw(10) << t_seq / t_hs
             << t_seq / t_bl << "\n";
    }

    // ═════════════════════════════════════════════════════════
    //  SECTION C: Scalability (fixed n, vary threads)
    // ═════════════════════════════════════════════════════════
    cout << "\n═══ Section C: Scalability (n = 10,000,000) ════════════════\n\n";
    separator();
    cout << left
         << setw(10) << "Threads"
         << setw(16) << "NaivePar(ms)"
         << setw(14) << "Blelloch(ms)"
         << setw(12) << "Speedup(NP)"
         << setw(14) << "Effic(NP)"
         << setw(12) << "Speedup(BL)"
         << "Effic(BL)\n";
    separator();
    {
        size_t n = 10'000'000;
        auto A   = generate_input(n);
        double t_seq = bench([&]{ auto o = sequential(A); (void)o; });

        for (int t = 1; t <= max_threads; t++) {
            double t_np = bench([&]{ auto o = naive_parallel(A, t); (void)o; });
            double t_bl = bench([&]{ auto o = blelloch(A, t);       (void)o; });
            double sp_np = t_seq / t_np, eff_np = sp_np / t * 100.0;
            double sp_bl = t_seq / t_bl, eff_bl = sp_bl / t * 100.0;

            cout << left
                 << setw(10) << t
                 << setw(16) << fixed << setprecision(2) << t_np
                 << setw(14) << t_bl
                 << setw(12) << setprecision(2) << sp_np
                 << setw(14) << setprecision(1) << eff_np << "%"
                 << setw(12) << setprecision(2) << sp_bl
                 << setprecision(1) << eff_bl << "%\n";
        }
    }

    // ═════════════════════════════════════════════════════════
    //  SECTION D: Summary Table
    // ═════════════════════════════════════════════════════════
    cout << "\n═══ Section D: Algorithm Summary ════════════════════════════\n\n";
    separator();
    cout << left
         << setw(24) << "Algorithm"
         << setw(16) << "Work"
         << setw(16) << "Parallel Steps"
         << setw(18) << "Memory Pattern"
         << "Practical Fit\n";
    separator();
    cout << setw(24) << "1. Sequential"
         << setw(16) << "O(n)"
         << setw(16) << "O(n)"
         << setw(18) << "Sequential"
         << "Baseline\n";
    cout << setw(24) << "2. Naive Parallel"
         << setw(16) << "O(n)"
         << setw(16) << "O(n/p + p)"
         << setw(18) << "Chunked (cache)"
         << "Best on multi-core CPU\n";
    cout << setw(24) << "3. Hillis-Steele"
         << setw(16) << "O(n log n)"
         << setw(16) << "O(log n)"
         << setw(18) << "Strided reads"
         << "Best on GPU (1000s cores)\n";
    cout << setw(24) << "4. Blelloch"
         << setw(16) << "O(n)"
         << setw(16) << "O(log n)"
         << setw(18) << "Strided reads"
         << "Theoretically optimal\n";
    separator();

    cout << "\n═══ Key Observations for Report ════════════════════════════\n";
    cout << "  1. Prefix Sum is MEMORY-BOUND — bandwidth limits speedup.\n";
    cout << "  2. Naive Parallel is most cache-friendly → best practical.\n";
    cout << "  3. Hillis-Steele does extra O(n log n) work → slower.\n";
    cout << "  4. Blelloch is theoretically optimal but has higher\n";
    cout << "     constant (2 passes, strided access, power-of-2 pad).\n";
    cout << "  5. Speedup saturates after p cores due to memory bandwidth.\n";
    cout << "============================================================\n";
    return 0;
}
