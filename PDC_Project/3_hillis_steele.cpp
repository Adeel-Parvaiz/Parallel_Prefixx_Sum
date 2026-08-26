/*
 * ============================================================
 *  3. HILLIS-STEELE SCAN (OpenMP)
 *
 *  Authors : Muhammad Adeel & Abdul Hadi Ayaz Abbasi
 *  Course  : CS-3006 Parallel and Distributed Computing
 *
 *  Algorithm:
 *    For d = 0, 1, 2, ..., log2(n)-1:
 *      stride = 2^d
 *      for each i in parallel:
 *        if i >= stride:  out[i] = src[i] + src[i - stride]
 *        else:            out[i] = src[i]
 *      swap(src, out)
 *
 *  This is the "naive" parallel scan from Hillis & Steele (1986).
 *  It is NOT work-efficient but has minimum number of parallel steps.
 *
 *  Complexity:
 *    Work  : O(n log n)   — does more total work than sequential
 *    Steps : O(log n)     — minimum possible parallel depth
 *
 *  Trade-off: Simple to understand & implement, but wastes work.
 *             Good when processors >> problem size (GPU-style).
 *
 *  Compile:
 *    g++ -O2 -fopenmp -o 3_hillis_steele 3_hillis_steele.cpp
 *
 *  Run:
 *    ./3_hillis_steele
 * ============================================================
 */

#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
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

// ── Sequential (reference) ────────────────────────────────────
vector<long long> sequential_prefix_sum(const vector<long long>& A) {
    size_t n = A.size();
    vector<long long> out(n);
    out[0] = A[0];
    for (size_t i = 1; i < n; i++)
        out[i] = out[i - 1] + A[i];
    return out;
}

// ── Hillis-Steele Scan ────────────────────────────────────────
vector<long long> hillis_steele_scan(const vector<long long>& A, int threads) {
    size_t n = A.size();
    vector<long long> src(A);   // current source values
    vector<long long> dst(n);   // destination for each step

    int steps = (int)ceil(log2((double)n));

    for (int d = 0; d < steps; d++) {
        size_t stride = (size_t)1 << d;   // 2^d

        // Each element i reads from src[i] and src[i - stride]
        #pragma omp parallel for num_threads(threads) schedule(static)
        for (size_t i = 0; i < n; i++) {
            if (i >= stride)
                dst[i] = src[i] + src[i - stride];
            else
                dst[i] = src[i];
        }

        swap(src, dst);   // result of this step becomes source for next
    }

    return src;   // final inclusive prefix sum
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

// ── Step-by-step trace for small input ───────────────────────
void trace_steps(const vector<long long>& A) {
    size_t n = A.size();
    vector<long long> src(A);
    vector<long long> dst(n);

    int steps = (int)ceil(log2((double)n));
    cout << "  Initial : ";
    for (auto x : src) cout << setw(4) << x;
    cout << "\n";

    for (int d = 0; d < steps; d++) {
        size_t stride = (size_t)1 << d;
        for (size_t i = 0; i < n; i++)
            dst[i] = (i >= stride) ? src[i] + src[i - stride] : src[i];
        swap(src, dst);

        cout << "  Step " << d + 1
             << " (stride=" << stride << "): ";
        for (auto x : src) cout << setw(4) << x;
        cout << "\n";
    }
}

int main() {
    cout << "============================================================\n";
    cout << "  3. Hillis-Steele Scan (OpenMP)\n";
    cout << "  CS-3006 PDC — Muhammad Adeel & Abdul Hadi Ayaz Abbasi\n";
    cout << "============================================================\n\n";

    int max_threads = omp_get_max_threads();
    cout << "Available threads: " << max_threads << "\n\n";

    // ── Small demo with step trace ────────────────────────────
    cout << "── Small Demo + Step Trace (n = 8) ─────────────────────────\n";
    vector<long long> demo = {1, 2, 3, 4, 5, 6, 7, 8};
    print_vec("Input ", demo);
    cout << "\nStep-by-step execution:\n";
    trace_steps(demo);
    print_vec("\nFinal Output", hillis_steele_scan(demo, 2));
    cout << "Expected    : [1, 3, 6, 10, 15, 21, 28, 36]\n\n";

    // ── Correctness check ─────────────────────────────────────
    cout << "── Correctness Verification (n = 1,000,000) ────────────────\n";
    {
        size_t n = 1'000'000;
        auto A   = generate_input(n);
        auto ref = sequential_prefix_sum(A);
        for (int t = 1; t <= max_threads; t++) {
            auto res = hillis_steele_scan(A, t);
            cout << "  " << t << " thread(s): "
                 << (verify(ref, res) ? "[PASS]" : "[FAIL]") << "\n";
        }
    }

    // ── Benchmark ─────────────────────────────────────────────
    cout << "\n── Benchmark: Input Size vs Time ───────────────────────────\n";
    cout << left
         << setw(12) << "N"
         << setw(10) << "Threads"
         << setw(14) << "Seq (ms)"
         << setw(18) << "HillisSteele(ms)"
         << setw(10) << "Speedup"
         << "\n";
    cout << string(64, '-') << "\n";

    vector<size_t> sizes = {100'000, 500'000, 1'000'000, 5'000'000};

    for (size_t n : sizes) {
        auto A = generate_input(n);

        double t_seq = 0;
        int reps = 5;
        for (int r = 0; r < reps; r++) {
            auto t0 = high_resolution_clock::now();
            auto o  = sequential_prefix_sum(A); (void)o;
            t_seq  += duration<double, milli>(high_resolution_clock::now() - t0).count();
        }
        t_seq /= reps;

        for (int t = 1; t <= max_threads; t++) {
            double t_hs = 0;
            for (int r = 0; r < reps; r++) {
                auto t0 = high_resolution_clock::now();
                auto o  = hillis_steele_scan(A, t); (void)o;
                t_hs   += duration<double, milli>(high_resolution_clock::now() - t0).count();
            }
            t_hs /= reps;

            cout << left
                 << setw(12) << n
                 << setw(10) << t
                 << setw(14) << fixed << setprecision(3) << t_seq
                 << setw(18) << t_hs
                 << setprecision(2) << t_seq / t_hs << "\n";
        }
        cout << "\n";
    }

    // ── Work analysis ─────────────────────────────────────────
    cout << "── Work Analysis ───────────────────────────────────────────\n";
    cout << left << setw(12) << "N" << setw(14) << "log2(N) steps"
         << "Total Work (n*log2(n))\n";
    cout << string(50, '-') << "\n";
    for (size_t n : {100000UL, 1000000UL, 10000000UL}) {
        int steps = (int)ceil(log2((double)n));
        cout << left
             << setw(12) << n
             << setw(14) << steps
             << (long long)n * steps << "\n";
    }

    cout << "\n── Complexity ──────────────────────────────────────────────\n";
    cout << "  Work  : O(n log n) — NOT work-efficient\n";
    cout << "  Steps : O(log n)   — minimum parallel depth\n";
    cout << "  Why slower than sequential for large n on few cores:\n";
    cout << "    The extra O(n log n) work dominates the O(log n) time gain.\n";
    cout << "    Best suited for GPU (thousands of cores) not multi-core CPU.\n";
    cout << "============================================================\n";
    return 0;
}
