# ============================================================
#  PDC Project — Prefix Scan Implementations
#  Authors: Muhammad Adeel & Abdul Hadi Ayaz Abbasi
#  Course : CS-3006 Parallel and Distributed Computing
# ============================================================

CXX      := g++
MPICXX   := mpic++
CXXFLAGS := -std=c++17 -O2 -Wall
OMP      := -fopenmp
SIMD     := -fopenmp -march=native
MPIFLAGS := -std=c++17 -O2 -Wall

# ── MPI process count (override: make run_mpi MPI_NP=8) ──────
MPI_NP ?= 4

# ── Output directory ─────────────────────────────────────────
BINDIR := bin
$(shell mkdir -p $(BINDIR))

# ── All targets ───────────────────────────────────────────────
TARGETS := \
	$(BINDIR)/1_sequential \
	$(BINDIR)/2_naive_parallel \
	$(BINDIR)/3_hillis_steele \
	$(BINDIR)/4_blelloch \
	$(BINDIR)/5_comparison \
	$(BINDIR)/6_mpi_scan \
	$(BINDIR)/7_hybrid_scan \
	$(BINDIR)/8_simd_scan \
	$(BINDIR)/9_segmented_scan \
	$(BINDIR)/cache_check \
	$(BINDIR)/10_benchmark

.PHONY: all clean \
        run run_sequential run_omp run_mpi run_hybrid run_benchmark \
        help

# ════════════════════════════════════════════════════════════
#  Build rules
# ════════════════════════════════════════════════════════════

all: $(TARGETS)

# 1. Sequential ───────────────────────────────────────────────
$(BINDIR)/1_sequential: 1_sequential.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

# 2. Naive Parallel (OpenMP) ──────────────────────────────────
$(BINDIR)/2_naive_parallel: 2_naive_parallel.cpp
	$(CXX) $(CXXFLAGS) $(OMP) $< -o $@

# 3. Hillis-Steele (OpenMP) ───────────────────────────────────
$(BINDIR)/3_hillis_steele: 3_hillis_steele.cpp
	$(CXX) $(CXXFLAGS) $(OMP) $< -o $@

# 4. Blelloch (OpenMP) ────────────────────────────────────────
$(BINDIR)/4_blelloch: 4_blelloch.cpp
	$(CXX) $(CXXFLAGS) $(OMP) $< -o $@

# 5. Comparison — all shared-memory side-by-side (OpenMP) ─────
$(BINDIR)/5_comparison: 5_comparison.cpp
	$(CXX) $(CXXFLAGS) $(OMP) $< -o $@

# 6. MPI Scan ─────────────────────────────────────────────────
$(BINDIR)/6_mpi_scan: 6_mpi_scan.cpp
	$(MPICXX) $(MPIFLAGS) $< -o $@

# 7. Hybrid MPI + OpenMP ──────────────────────────────────────
$(BINDIR)/7_hybrid_scan: 7_hybrid_scan.cpp
	$(MPICXX) $(MPIFLAGS) $(OMP) $< -o $@

# 8. SIMD Scan (OpenMP SIMD + march=native) ───────────────────
$(BINDIR)/8_simd_scan: 8_simd_scan.cpp
	$(CXX) $(CXXFLAGS) $(SIMD) $< -o $@

# 9. Segmented Scan (OpenMP) ──────────────────────────────────
$(BINDIR)/9_segmented_scan: 9_segmented_scan.cpp
	$(CXX) $(CXXFLAGS) $(OMP) $< -o $@

# Cache Check (OpenMP) ────────────────────────────────────────
$(BINDIR)/cache_check: Cache_Check.cpp
	$(CXX) $(CXXFLAGS) $(OMP) $< -o $@

# ════════════════════════════════════════════════════════════
#  10. Comprehensive Benchmark
#      Compares all 7 implementations with:
#        Execution Time, Speedup S(p)=T(1)/T(p), Efficiency E(p)=S(p)/p
#      Requires MPI + OpenMP.
# ════════════════════════════════════════════════════════════
$(BINDIR)/10_benchmark: 10_benchmark.cpp
	$(MPICXX) $(MPIFLAGS) $(SIMD) $< -o $@

# ════════════════════════════════════════════════════════════
#  Run targets
# ════════════════════════════════════════════════════════════

# Run every binary (sequential, OpenMP, MPI, benchmark)
run: run_sequential run_omp run_mpi run_benchmark

# Sequential only
run_sequential: $(BINDIR)/1_sequential
	@echo "\n=== 1. Sequential Prefix Sum ==="
	$(BINDIR)/1_sequential

# All shared-memory (OpenMP / SIMD) binaries
run_omp: \
	$(BINDIR)/2_naive_parallel \
	$(BINDIR)/3_hillis_steele \
	$(BINDIR)/4_blelloch \
	$(BINDIR)/5_comparison \
	$(BINDIR)/8_simd_scan \
	$(BINDIR)/9_segmented_scan \
	$(BINDIR)/cache_check
	@echo "\n=== 2. Naive Parallel (OpenMP) ===" && $(BINDIR)/2_naive_parallel
	@echo "\n=== 3. Hillis-Steele (OpenMP) ===" && $(BINDIR)/3_hillis_steele
	@echo "\n=== 4. Blelloch (OpenMP) ===" && $(BINDIR)/4_blelloch
	@echo "\n=== 5. Comparison ===" && $(BINDIR)/5_comparison
	@echo "\n=== 8. SIMD Scan ===" && $(BINDIR)/8_simd_scan
	@echo "\n=== 9. Segmented Scan ===" && $(BINDIR)/9_segmented_scan
	@echo "\n=== Cache Check ===" && $(BINDIR)/cache_check

# MPI-only binaries (adjust process count with MPI_NP=N)
run_mpi: $(BINDIR)/6_mpi_scan $(BINDIR)/7_hybrid_scan
	@echo "\n=== 6. MPI Scan ($(MPI_NP) processes) ==="
	mpirun -np $(MPI_NP) $(BINDIR)/6_mpi_scan
	@echo "\n=== 7. Hybrid MPI+OpenMP ($(MPI_NP) processes) ==="
	mpirun -np $(MPI_NP) $(BINDIR)/7_hybrid_scan

# ── Full benchmark (the main deliverable) ────────────────────
#  Runs 10_benchmark with MPI_NP processes.
#  Section 1 : Head-to-head comparison table
#  Section 2 : Scalability study (1…max OMP threads)
#  Section 3 : MPI + Hybrid timing
#  Section 4 : Complexity summary
#
#  Usage:
#    make run_benchmark           # uses MPI_NP=4
#    make run_benchmark MPI_NP=8  # 8 MPI processes
# ─────────────────────────────────────────────────────────────
run_benchmark: $(BINDIR)/10_benchmark
	@echo "\n=== 10. Comprehensive Benchmark ($(MPI_NP) MPI processes) ==="
	mpirun -np $(MPI_NP) $(BINDIR)/10_benchmark

# ════════════════════════════════════════════════════════════
#  Utilities
# ════════════════════════════════════════════════════════════
clean:
	rm -rf $(BINDIR)

help:
	@echo ""
	@echo "PDC Project — Makefile targets"
	@echo "────────────────────────────────────────────────────────"
	@echo "  make all              Build all 11 binaries into bin/"
	@echo ""
	@echo "  make run              Run everything (seq + omp + mpi + benchmark)"
	@echo "  make run_sequential   Run the sequential implementation"
	@echo "  make run_omp          Run all shared-memory (OpenMP/SIMD) binaries"
	@echo "  make run_mpi          Run MPI and Hybrid binaries"
	@echo "  make run_benchmark    Run the comprehensive benchmark (10_benchmark)"
	@echo ""
	@echo "  make clean            Remove all compiled binaries"
	@echo ""
	@echo "  Override MPI process count (default 4):"
	@echo "    make run_mpi MPI_NP=8"
	@echo "    make run_benchmark MPI_NP=8"
	@echo ""
	@echo "  Benchmark metrics:"
	@echo "    Execution Time  T(p)"
	@echo "    Speedup         S(p) = T(1) / T(p)"
	@echo "    Efficiency      E(p) = S(p) / p"
	@echo "    Scalability     (thread sweep in Section 2)"
	@echo "────────────────────────────────────────────────────────"
