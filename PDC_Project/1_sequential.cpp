/*
 * ============================================================
 *  1. SEQUENTIAL PREFIX SUM (Inclusive Scan)
 *
 *  Authors : Muhammad Adeel & Abdul Hadi Ayaz Abbasi
 *  Course  : CS-3006 Parallel and Distributed Computing
 *
 *  Algorithm:
 *    out[0] = A[0]
 *    out[i] = out[i-1] + A[i]   for i = 1 .. n-1
 *
 *  Complexity:
 *    Work : O(n)
 *    Time : O(n)   (single thread)
 *
 *  Compile:
 *    g++ -O2 -o 1_sequential 1_sequential.cpp
 *
 *  Run:
 *    ./1_sequential
 * ============================================================
 */

#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <random>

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

// ── Sequential Prefix Sum ─────────────────────────────────────
vector<long long> sequential_prefix_sum(const vector<long long>& A) {
    size_t n = A.size();
    vector<long long> out(n);
    out[0] = A[0];
    for (size_t i = 1; i < n; i++)
        out[i] = out[i - 1] + A[i];
    return out;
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
    cout << "  1. Sequential Prefix Sum\n";
    cout << "  CS-3006 PDC — Muhammad Adeel & Abdul Hadi Ayaz Abbasi\n";
    cout << "============================================================\n\n";

    // ── Small demo ────────────────────────────────────────────
    cout << "── Small Demo (n = 8) ──────────────────────────────────────\n";
    vector<long long> demo = {1, 2, 3, 4, 5, 6, 7, 8};
    print_vec("Input ", demo);
    print_vec("Output", sequential_prefix_sum(demo));
    cout << "Expected: [1, 3, 6, 10, 15, 21, 28, 36]\n\n";

    // ── Performance benchmark ─────────────────────────────────
    cout << "── Performance Benchmark ───────────────────────────────────\n";
    cout << left << setw(14) << "N" << setw(14) << "Time (ms)" << "Throughput (M elem/s)\n";
    cout << string(50, '-') << "\n";

    vector<size_t> sizes = {100'000, 500'000, 1'000'000, 5'000'000, 10'000'000};

    for (size_t n : sizes) {
        auto A = generate_input(n);

        // warm-up
        sequential_prefix_sum(A);

        // benchmark (5 runs average)
        double total = 0;
        int reps = 5;
        for (int r = 0; r < reps; r++) {
            auto t0  = high_resolution_clock::now();
            auto out = sequential_prefix_sum(A);
            auto t1  = high_resolution_clock::now();
            total += duration<double, milli>(t1 - t0).count();
            (void)out; // prevent optimisation away
        }
        double avg_ms    = total / reps;
        double throughput = (double)n / avg_ms / 1000.0; // M elem/s

        cout << left
             << setw(14) << n
             << setw(14) << fixed << setprecision(3) << avg_ms
             << setprecision(2)   << throughput << "\n";
    }

    cout << "\n── Complexity ──────────────────────────────────────────────\n";
    cout << "  Work : O(n)\n";
    cout << "  Time : O(n)  — single threaded, no parallelism\n";
    cout << "  This file is the BASELINE for speedup calculation.\n";
    cout << "============================================================\n";
    return 0;
}
