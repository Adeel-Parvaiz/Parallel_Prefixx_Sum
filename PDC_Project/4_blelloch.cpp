/*
 * ============================================================
 *  4. BLELLOCH SCAN — Work-Efficient Parallel Scan (OpenMP)
 *
 *  Authors : Muhammad Adeel & Abdul Hadi Ayaz Abbasi
 *  Course  : CS-3006 Parallel and Distributed Computing
 *
 *  Algorithm (two-phase tree):
 *
 *  Phase 1 — UP-SWEEP (Reduce):
 *    Build a reduction tree bottom-up.
 *    For stride = 1, 2, 4, ..., N/2:
 *      for each i = stride*2-1, stride*4-1, ... (in parallel):
 *        buf[i] += buf[i - stride]
 *    After up-sweep: buf[N-1] = total sum.
 *
 *  Phase 2 — DOWN-SWEEP (Distribute):
 *    Set buf[N-1] = 0  (identity for +)
 *    For stride = N/2, N/4, ..., 1:
 *      for each i (in parallel):
 *        left         = buf[i - stride]
 *        buf[i-stride] = buf[i]          (pass parent down-left)
 *        buf[i]       += left            (parent + left child)
 *    Result is EXCLUSIVE prefix sum.
 *
 *  Convert exclusive → inclusive:
 *    out[i] = buf[i] + A[i]
 *
 *  Complexity:
 *    Work  : O(n)       — work-efficient (same as sequential)
 *    Steps : O(log n)   — optimal parallel depth
 *
 *  Compile:
 *    g++ -O2 -fopenmp -o 4_blelloch 4_blelloch.cpp
 *
 *  Run:
 *    ./4_blelloch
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

// ── Blelloch Scan (inclusive output) ─────────────────────────
vector<long long> blelloch_scan(const vector<long long>& A, int threads) {
    size_t n = A.size();

    // Pad to next power of two (required by tree structure)
    size_t N = 1;
    while (N < n) N <<= 1;

    vector<long long> buf(N, 0LL);
    for (size_t i = 0; i < n; i++) buf[i] = A[i];

    // ── Phase 1: UP-SWEEP (Reduce) ────────────────────────────
    //  stride doubles each level: 1, 2, 4, 8, ...
    //  At each level we combine pairs separated by stride.
    for (size_t stride = 1; stride < N; stride <<= 1) {
        size_t step = stride << 1;   // 2 * stride

        #pragma omp parallel for num_threads(threads) schedule(static)
        for (size_t i = step - 1; i < N; i += step) {
            buf[i] += buf[i - stride];
        }
    }
    // buf[N-1] now holds the total sum of all elements

    // ── Set root to identity (0 for addition) ─────────────────
    buf[N - 1] = 0;

    // ── Phase 2: DOWN-SWEEP (Distribute) ─────────────────────
    //  stride halves each level: N/2, N/4, ..., 1
    for (size_t stride = N >> 1; stride >= 1; stride >>= 1) {
        size_t step = stride << 1;

        #pragma omp parallel for num_threads(threads) schedule(static)
        for (size_t i = step - 1; i < N; i += step) {
            long long left    = buf[i - stride];   // save left child
            buf[i - stride]   = buf[i];             // left = parent
            buf[i]           += left;              // right = parent + old left
        }
    }
    // buf[] is now EXCLUSIVE prefix sum: buf[i] = A[0]+...+A[i-1]

    // ── Convert exclusive → inclusive ─────────────────────────
    vector<long long> out(n);
    for (size_t i = 0; i < n; i++)
        out[i] = buf[i] + A[i];

    return out;
}

// ── Verify against reference ──────────────────────────────────
bool verify(const vector<long long>& ref, const vector<long long>& test) {
    for (size_t i = 0; i < ref.size(); i++)
        if (ref[i] != test[i]) return false;
    return true;
}

// ── Print array ───────────────────────────────────────────────
void print_vec(const string& label, const vector<long long>& v, size_t max_show = 10) {
    cout << label << ": [";
    for (size_t i = 0; i < min(v.size(), max_show); i++) {
        if (i) cout << ", ";
        cout << v[i];
    }
    if (v.size() > max_show) cout << " ...";
    cout << "]\n";
}

// ── Tree trace for small input ────────────────────────────────
void trace_blelloch(const vector<long long>& A) {
    size_t n = A.size();
    size_t N = 1;
    while (N < n) N <<= 1;

    vector<long long> buf(N, 0LL);
    for (size_t i = 0; i < n; i++) buf[i] = A[i];

    auto print_buf = [&](const string& tag) {
        cout << "  " << left << setw(30) << tag << "[";
        for (size_t i = 0; i < N; i++) {
            if (i) cout << ", ";
            cout << setw(3) << buf[i];
        }
        cout << "]\n";
    };

    print_buf("Initial:");

    cout << "\n  ── Up-sweep ──\n";
    for (size_t stride = 1; stride < N; stride <<= 1) {
        size_t step = stride << 1;
        for (size_t i = step - 1; i < N; i += step)
            buf[i] += buf[i - stride];
        print_buf("  stride=" + to_string(stride) + ":");
    }

    buf[N - 1] = 0;
    cout << "\n  Set root = 0:\n";
    print_buf("  root=0:");

    cout << "\n  ── Down-sweep ──\n";
    for (size_t stride = N >> 1; stride >= 1; stride >>= 1) {
        size_t step = stride << 1;
        for (size_t i = step - 1; i < N; i += step) {
            long long left  = buf[i - stride];
            buf[i - stride] = buf[i];
            buf[i]         += left;
        }
        print_buf("  stride=" + to_string(stride) + ":");
    }

    cout << "\n  Exclusive scan result above.\n";
    cout << "  Adding A[i] to get inclusive: ";
    for (size_t i = 0; i < n; i++) cout << buf[i] + A[i] << " ";
    cout << "\n";
}

int main() {
    cout << "============================================================\n";
    cout << "  4. Blelloch Work-Efficient Scan (OpenMP)\n";
    cout << "  CS-3006 PDC — Muhammad Adeel & Abdul Hadi Ayaz Abbasi\n";
    cout << "============================================================\n\n";

    int max_threads = omp_get_max_threads();
    cout << "Available threads: " << max_threads << "\n\n";

    // ── Small demo with tree trace ────────────────────────────
    cout << "── Small Demo + Tree Trace (n = 8) ─────────────────────────\n";
    vector<long long> demo = {1, 2, 3, 4, 5, 6, 7, 8};
    print_vec("Input ", demo);
    cout << "\nTree execution trace:\n";
    trace_blelloch(demo);
    cout << "\n";
    print_vec("Final Output", blelloch_scan(demo, 2));
    cout << "Expected    : [1, 3, 6, 10, 15, 21, 28, 36]\n\n";

    // ── Correctness ───────────────────────────────────────────
    cout << "── Correctness Verification (n = 1,000,000) ────────────────\n";
    {
        size_t n = 1'000'000;
        auto A   = generate_input(n);
        auto ref = sequential_prefix_sum(A);
        for (int t = 1; t <= max_threads; t++) {
            auto res = blelloch_scan(A, t);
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
         << setw(16) << "Blelloch (ms)"
         << setw(10) << "Speedup"
         << "\n";
    cout << string(62, '-') << "\n";

    vector<size_t> sizes = {100'000, 500'000, 1'000'000, 5'000'000, 10'000'000};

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
            double t_bl = 0;
            for (int r = 0; r < reps; r++) {
                auto t0 = high_resolution_clock::now();
                auto o  = blelloch_scan(A, t); (void)o;
                t_bl   += duration<double, milli>(high_resolution_clock::now() - t0).count();
            }
            t_bl /= reps;

            cout << left
                 << setw(12) << n
                 << setw(10) << t
                 << setw(14) << fixed << setprecision(3) << t_seq
                 << setw(16) << t_bl
                 << setprecision(2) << t_seq / t_bl << "\n";
        }
        cout << "\n";
    }

    // ── Scalability ───────────────────────────────────────────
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
            double t_bl = 0;
            for (int r = 0; r < 5; r++) {
                auto t0 = high_resolution_clock::now();
                auto o  = blelloch_scan(A, t); (void)o;
                t_bl   += duration<double, milli>(high_resolution_clock::now() - t0).count();
            }
            t_bl /= 5;
            double sp  = t_seq / t_bl;
            double eff = sp / t * 100.0;
            cout << left
                 << setw(10) << t
                 << setw(16) << fixed << setprecision(3) << t_bl
                 << setw(12) << setprecision(2) << sp
                 << setprecision(1) << eff << "%\n";
        }
    }

    cout << "\n── Complexity ──────────────────────────────────────────────\n";
    cout << "  Work  : O(n)      — work-efficient (2n operations total)\n";
    cout << "  Steps : O(log n)  — optimal parallel depth\n";
    cout << "  Note  : Padding to power-of-2 adds small overhead.\n";
    cout << "          Synchronisation at each tree level limits speedup\n";
    cout << "          on cache-coherent shared-memory machines.\n";
    cout << "============================================================\n";
    return 0;
}
