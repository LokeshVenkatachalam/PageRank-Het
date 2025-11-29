# AGENTS.md - PageRank-Het Repository Guide

## Repository Overview

**Name:** PageRank-Het (Heterogeneous PageRank)
**Purpose:** CUDA-based PageRank algorithm implementation with dynamic vertex processing strategies
**License:** MIT License (Copyright 2021-23 Subhajit Sahu)
**Primary Language:** C++/CUDA
**DOI:** 10.5281/zenodo.5599776

This repository implements a high-performance GPU-accelerated PageRank algorithm that dynamically switches between thread-per-vertex and block-per-vertex processing based on vertex in-degree characteristics.

---

## Repository Structure

```
PageRank-Het/
├── src/                    # Header-only library (23 files)
│   ├── Core Algorithm
│   │   ├── pagerank.hxx           # PageRank options and result structures
│   │   ├── pagerankCuda.hxx       # CUDA PageRank implementation (217 lines)
│   │   └── pagerankNvgraph.hxx    # NVIDIA nvGraph wrapper (64 lines)
│   │
│   ├── Graph Data Structures
│   │   ├── DiGraph.hxx            # Directed graph implementation (134 lines)
│   │   ├── vertices.hxx           # Vertex operations (147 lines)
│   │   ├── edges.hxx              # Edge operations (86 lines)
│   │   ├── csr.hxx                # CSR format utilities (59 lines)
│   │   └── transpose.hxx          # Graph transposition (47 lines)
│   │
│   ├── I/O and Utilities
│   │   ├── mtx.hxx                # MatrixMarket format reader (97 lines)
│   │   ├── copy.hxx               # Graph copy operations (48 lines)
│   │   └── _iostream.hxx          # I/O utilities (73 lines)
│   │
│   ├── CUDA Infrastructure
│   │   ├── _cuda.hxx              # CUDA kernel utilities (680 lines)
│   │   └── _nvgraph.hxx           # nvGraph error handling (24 lines)
│   │
│   └── Helper Libraries
│       ├── _algorithm.hxx         # STL algorithm wrappers (321 lines)
│       ├── _vector.hxx            # Vector operations (721 lines)
│       ├── _iterator.hxx          # Custom iterators (612 lines)
│       ├── _cmath.hxx             # Math utilities (65 lines)
│       ├── _ctypes.hxx            # Type definitions (48 lines)
│       ├── _utility.hxx           # Timing utilities (44 lines)
│       ├── _main.hxx              # Main header aggregator (13 lines)
│       └── main.hxx               # Top-level includes (17 lines)
│
├── main.cu                 # Main CUDA entry point (1,252 bytes)
├── main.py                 # Kaggle/Jupyter notebook runner (2,062 bytes)
├── main.sh                 # Shell script for batch testing (1,892 bytes)
├── process.js              # Node.js log processor for CSV generation (2,327 bytes)
├── README.md               # Comprehensive documentation (11,754 bytes)
├── CITATION.cff            # Citation metadata
├── system.txt              # Hardware specifications
└── LICENSE                 # MIT License
```

---

## Build System

### Compilation

**Standard Build:**
```bash
nvcc -std=c++17 -Xcompiler -lnvgraph -O3 main.cu
```

**Without nvGraph (Kaggle):**
```bash
nvcc -std=c++17 -Xcompiler -DNVGRAPH_DISABLE -O3 main.cu
```

**Output:** Produces `a.out` executable

### Requirements

**Hardware:**
- NVIDIA CUDA-capable GPU (tested on Tesla V100)
- Minimum 16GB RAM (128GB for large graphs)

**Software:**
- CUDA Toolkit (C++17 support)
- nvcc compiler
- NVIDIA nvGraph library (optional)
- C++17 compatible compiler (GCC 9+)

**Optional:**
- Node.js (for log processing)
- Python 3 (for Kaggle execution)
- Bash/Zsh (for batch testing)

---

## Core Algorithms

### 1. PageRank Variants

#### Thread-per-Vertex (`pagerankThreadCu`)
- **Strategy:** Each CUDA thread processes one vertex
- **Best for:** Vertices with low in-degree
- **Launch Config:** 128 threads/block, 8192 grid limit
- **Location:** [src/_cuda.hxx](src/_cuda.hxx)

#### Block-per-Vertex (`pagerankBlockCu`)
- **Strategy:** Each CUDA block processes one vertex (cooperative threads)
- **Best for:** Vertices with high in-degree
- **Uses:** Shared memory for reduction
- **Launch Config:** 64 threads/block, max grid limit
- **Location:** [src/_cuda.hxx](src/_cuda.hxx)

#### Switched-per-Vertex (`pagerankSwitchedCu`)
- **Strategy:** Dynamic partitioning by vertex in-degree
- **Logic:**
  - Degree < `switch_degree` → thread-per-vertex
  - Degree ≥ `switch_degree` → block-per-vertex
- **Optimization:** Adaptively handles heterogeneous graph structures
- **Recommended Parameters:** `switch_degree=64`, `switch_limit=32`
- **Location:** [src/pagerankCuda.hxx](src/pagerankCuda.hxx)

### 2. Key CUDA Kernels

#### Reduction Kernels ([src/_cuda.hxx](src/_cuda.hxx))
- `sumKernel` - Generic reduction sum
- `sumAtKernel` - Indexed sum reduction
- `sumIfNotKernel` - Conditional sum reduction
- `maxKernel` - Maximum reduction
- `l1NormKernel` / `l2NormKernel` / `liNormKernel` - Distance metrics

#### Map Kernels ([src/_cuda.hxx](src/_cuda.hxx))
- `fillKernel` / `fillAtKernel` - Memory initialization
- `multiplyKernel` - Element-wise multiplication

#### PageRank-Specific Kernels ([src/_cuda.hxx](src/_cuda.hxx))
- `pagerankFactorKernel` - Computes damping factors (p/degree)
- `pagerankBlockKernel` - Block-based rank computation
- `pagerankThreadKernel` - Thread-based rank computation

### 3. Graph Processing

#### Graph I/O ([src/mtx.hxx](src/mtx.hxx))
- `readMtx()` - Parses MatrixMarket format
- Supports symmetric/asymmetric matrices
- Handles 1-indexed vertices

#### Graph Transformation ([src/transpose.hxx](src/transpose.hxx))
- `transpose()` - Computes graph transpose
- `transposeWithDegree()` - Transpose with out-degree data
- CSR format conversion for GPU efficiency

#### Vertex/Edge Operations
- `sourceOffsets()` - CSR row pointers ([src/vertices.hxx](src/vertices.hxx))
- `destinationIndices()` - CSR column indices ([src/edges.hxx](src/edges.hxx))
- `vertexData()` / `edgeData()` - Data extraction with transformations

---

## Main Entry Point

### [main.cu](main.cu) - Primary Execution Flow

**Command Line:**
```bash
./a.out <graph_file.mtx> [repeat_count=5]
```

**Execution Steps:**
1. Load graph from MatrixMarket file
2. Compute graph transpose with degree information
3. Run nvGraph PageRank (reference implementation)
4. Run CUDA Switched-per-vertex PageRank with varying parameters:
   - `switch_degree`: 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024
   - `switch_limit`: 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024

**Output Format:**
```
[<time_ms> ms; <iterations> iters.] [<error> err.] <technique> [degree=<d>; limit=<l>]
```

### Batch Testing

**[main.sh](main.sh)** - Automated batch processing:
- Processes multiple graphs from a directory
- Configurable repeat count
- Outputs to timestamped log files

**[process.js](process.js)** - Log to CSV converter:
- Parses execution logs
- Generates CSV data for analysis

**[main.py](main.py)** - Kaggle notebook runner:
- Optimized for Kaggle environment
- Disables nvGraph if unavailable

---

## Algorithm Parameters

### PageRank Configuration

**Convergence Criteria:**
- **Tolerance:** 1e-6 (L1-norm of rank differences)
- **Max Iterations:** 500
- **Damping Factor:** 0.85 (standard)

**Error Measurement:**
- L1-norm against nvGraph reference

### CUDA Configuration

**Thread/Block Dimensions:**
```cpp
#define BLOCK_DIM_PR 128    // Thread-per-vertex threads/block
#define GRID_DIM_PR  8192   // Thread-per-vertex grid limit
#define BLOCK_DIM_PB 64     // Block-per-vertex threads/block
#define BLOCK_LIMIT  1024   // Shared memory block limit
```

**Memory Management:**
- Pinned memory allocation (`cudaHostAlloc`)
- Automatic device selection (`cudaSetDevice`)
- Comprehensive error checking (`TRY` macros)

---

## Key Functions Reference

### Graph Loading
```cpp
// Location: src/mtx.hxx
template <class G>
G readMtx(const char* file);
```

### PageRank Computation
```cpp
// Location: src/pagerankCuda.hxx
template <class H, class G, class T>
PagerankResult<T> pagerankCuda(const H& xt, const G& x,
    const vector<T> *q, const PagerankOptions<T>& o);
```

### Graph Transpose
```cpp
// Location: src/transpose.hxx
template <class G, class H>
void transposeWithDegree(G& a, H& xt, const G& x);
```

### Vector Operations
```cpp
// Location: src/_vector.hxx
template <class T> void fillValueCu(T *a, size_t N, const T& v);
template <class T> T sumCu(const T *x, size_t N);
template <class T> T l1NormCu(const T *x, const T *y, size_t N);
```

---

## Data Flow Diagram

```
Input: graph.mtx (MatrixMarket format)
    ↓
[readMtx] → DiGraph object
    ↓
[transposeWithDegree] → Transposed graph + degree data
    ↓
    ├─→ [pagerankNvgraph] → Reference results
    │
    └─→ [pagerankCuda] → CUDA switched implementation
            ↓
        Vertex partitioning by degree
            ↓
        ├─→ Low-degree vertices → pagerankThreadKernel
        └─→ High-degree vertices → pagerankBlockKernel
            ↓
        Iterative convergence (L1-norm < tolerance)
            ↓
        Output: PageRank scores + timing + error metrics
```

---

## Testing and Validation

### Test Graphs

The repository has been tested on 17 graphs from the SuiteSparse Matrix Collection:

**Web Graphs:**
- stanford, BerkStan, google, NotreDame

**Social Networks:**
- slashdot, digg, epinions, livejournal

**Citation Networks:**
- DBLP, citeseer, cit-Patents

**Road Networks:**
- italy_osm, germany_osm, asia_osm, europe_osm

**Large Graphs:**
- indochina-2004, uk-2005, webbase-2001

### Performance Metrics

**Measured:**
- Execution time (milliseconds)
- Iteration count
- L1 error vs. nvGraph
- Speedup over reference implementation

**Optimal Switch Points (Empirical):**
- `switch_degree=64` (vertex degree threshold)
- `switch_limit=32` (partition limit)

---

## Hardware Specifications

**Test System (system.txt):**
- **Model:** Dell PowerEdge R740
- **CPU:** 2× Intel Xeon Silver 4116 (12 cores each, 24 threads)
- **Total Cores:** 96 (with hyperthreading)
- **GPU:** NVIDIA Tesla V100 PCIe 16GB
- **RAM:** 128GB
- **OS:** Linux (Ubuntu-based)

---

## Design Patterns

### Architecture Highlights

1. **Header-Only Library:**
   - All implementation in `.hxx` files
   - Single compilation unit design
   - Template-heavy for type flexibility

2. **Modular Organization:**
   - Clear separation: graph structure / algorithms / CUDA kernels / utilities
   - Prefixed helper files (`_cuda.hxx`, `_vector.hxx`, etc.)

3. **CUDA Best Practices:**
   - Configurable launch parameters
   - Shared memory for reductions
   - Comprehensive error checking
   - Pinned memory allocation

4. **Performance Focus:**
   - `-O3` optimization
   - Minimal data transfers
   - Batched measurements
   - Microsecond-precision timing

---

## Key Innovations

### Switched-Per-Vertex Strategy

**Problem:** Heterogeneous graphs have vertices with vastly different in-degrees
- Low-degree vertices: Thread-per-vertex is efficient
- High-degree vertices: Block-per-vertex is more efficient

**Solution:** Dynamic runtime partitioning
- Partition vertices by in-degree at launch
- Use optimal kernel for each partition
- Adjustable threshold via `switch_degree` parameter

**Result:** Significant performance improvement over uniform approaches
- Up to 2× speedup on heterogeneous graphs
- Minimal overhead for degree-based partitioning
- Robust across diverse graph types

---

## References

### Academic Citations

- **Original Algorithm:** Page, Lawrence, et al. "The PageRank Citation Ranking: Bringing Order to the Web." (1999)
- **CUDA Optimization:** NVIDIA CUDA C Programming Guide
- **Graph Processing:** SuiteSparse Matrix Collection

### External Resources

- **Zenodo DOI:** [10.5281/zenodo.5599776](https://doi.org/10.5281/zenodo.5599776)
- **License:** MIT License
- **Author:** Subhajit Sahu

---

## Usage Examples

### Basic Execution
```bash
# Compile
nvcc -std=c++17 -Xcompiler -lnvgraph -O3 main.cu

# Run with default 5 repetitions
./a.out /path/to/graph.mtx

# Run with 10 repetitions
./a.out /path/to/graph.mtx 10
```

### Batch Processing
```bash
# Process all graphs in a directory
bash main.sh /path/to/graphs/directory 5

# Convert logs to CSV
node process.js < output.log > results.csv
```

### Kaggle Execution
```python
# Run in Kaggle notebook
python main.py
```

---

## Troubleshooting

### Common Issues

**Compilation Error: nvGraph not found**
```bash
# Solution: Disable nvGraph
nvcc -std=c++17 -Xcompiler -DNVGRAPH_DISABLE -O3 main.cu
```

**Runtime Error: CUDA out of memory**
- Use smaller graphs
- Increase GPU memory
- Check `system.txt` for memory requirements

**Error: Invalid MatrixMarket file**
- Ensure graph is in `.mtx` format
- Check for 1-indexed vertices
- Verify symmetric/asymmetric tag

---

## Future Work

### Potential Enhancements

1. **Multi-GPU Support:** Partition graphs across multiple GPUs
2. **Dynamic Graph Updates:** Incremental PageRank for evolving graphs
3. **Personalized PageRank:** Support for seed vectors
4. **Alternative Algorithms:** HITS, SimRank, etc.
5. **Compressed Formats:** CSC, COO support

---

## Contact and Contributions

**Author:** Subhajit Sahu
**License:** MIT License (2021-23)
**Repository:** PageRank-Het

For issues, contributions, or research collaboration, please refer to the repository's issue tracker and contribution guidelines.

---

*Last Updated: 2025-11-29*
*Generated by: Claude Code Analysis Agent*
