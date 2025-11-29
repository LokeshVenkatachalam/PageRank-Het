# WORKFLOW.md - PageRank-Het Detailed Workflow and Function Call Documentation

## Table of Contents
1. [Program Execution Workflow](#program-execution-workflow)
2. [Function Call Hierarchy](#function-call-hierarchy)
3. [Detailed Component Workflows](#detailed-component-workflows)
4. [Data Flow Diagrams](#data-flow-diagrams)
5. [CUDA Kernel Execution](#cuda-kernel-execution)
6. [Memory Management](#memory-management)
7. [Algorithm Implementation Details](#algorithm-implementation-details)

---

## Program Execution Workflow

### High-Level Execution Flow

```
┌─────────────────────────────────────────────────────────────┐
│ 1. Program Start: main(argc, argv)                         │
│    Location: main.cu:36                                     │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│ 2. Parse Command Line Arguments                             │
│    - file: argv[1] (graph.mtx path)                         │
│    - repeat: argv[2] (default: 5)                           │
│    Location: main.cu:37-38                                  │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│ 3. Load Graph from MatrixMarket File                        │
│    Function: readMtx(file)                                  │
│    Location: src/mtx.hxx                                    │
│    Returns: DiGraph<> x                                     │
│    main.cu:40                                               │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│ 4. Compute Graph Transpose with Degree Information          │
│    Function: transposeWithDegree(x)                         │
│    Location: src/transpose.hxx                              │
│    Returns: DiGraph<> xt (transposed graph)                 │
│    main.cu:41                                               │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│ 5. Run PageRank Experiments                                 │
│    Function: runPagerank(x, xt, repeat)                     │
│    Location: main.cu:17-33                                  │
└─────────────────────────────────────────────────────────────┘
                            ↓
                    ┌───────┴───────┐
                    ↓               ↓
    ┌───────────────────────┐   ┌───────────────────────────────────┐
    │ 6a. nvGraph Reference │   │ 6b. CUDA Switched PageRank        │
    │     pagerankNvgraph() │   │     pagerankCuda()                │
    │     (baseline)        │   │     (with varying parameters)     │
    │     main.cu:21        │   │     main.cu:28                    │
    └───────────────────────┘   └───────────────────────────────────┘
                    │                       │
                    └───────┬───────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│ 7. Output Results                                           │
│    - Execution time (ms)                                    │
│    - Iteration count                                        │
│    - L1 error vs. baseline                                  │
│    - Parameter configuration                                │
│    main.cu:23, 30                                           │
└─────────────────────────────────────────────────────────────┘
                            ↓
                    Program Exit (0)
```

---

## Function Call Hierarchy

### Complete Call Graph

```
main() [main.cu:36]
│
├─→ readMtx(file) [src/mtx.hxx]
│   ├─→ ifstream(file)
│   ├─→ DiGraph<>::addEdge(u, v)
│   └─→ Return DiGraph<> x
│
├─→ transposeWithDegree(x) [src/transpose.hxx]
│   ├─→ DiGraph<>::order()
│   ├─→ DiGraph<>::addVertex()
│   ├─→ DiGraph<>::addEdge(v, u)
│   ├─→ DiGraph<>::degree(u)
│   └─→ Return DiGraph<> xt
│
└─→ runPagerank(x, xt, repeat) [main.cu:17]
    │
    ├─→ pagerankNvgraph(xt, nullptr, {repeat}) [src/pagerankNvgraph.hxx]
    │   ├─→ nvgraphCreate()
    │   ├─→ nvgraphCreateGraphDescr()
    │   ├─→ nvgraphSetGraphStructure()
    │   ├─→ nvgraphPagerank()
    │   ├─→ nvgraphGetVertexData()
    │   ├─→ nvgraphDestroyGraphDescr()
    │   ├─→ nvgraphDestroy()
    │   └─→ Return PagerankResult<T>
    │
    ├─→ l1Norm(a1.ranks, a1.ranks) [src/_vector.hxx]
    │   └─→ Return T (error = 0 for self-comparison)
    │
    └─→ Loop: for (degree=2; degree<=1024; degree*=2)
        └─→ Loop: for (limit=1; limit<=1024; limit*=2)
            │
            ├─→ pagerankCuda(xt, nullptr, {repeat, degree, limit}) [src/pagerankCuda.hxx:152]
            │   │
            │   ├─→ vertices(xt, fm, fp) [src/vertices.hxx]
            │   │   └─→ partition(ib, ie, [degree < switchDegree])
            │   │
            │   ├─→ pagerankWave(xt, o) [src/pagerankCuda.hxx:114]
            │   │   ├─→ pagerankSwitchPoint(xt, o) [src/pagerankCuda.hxx:102]
            │   │   └─→ pagerankAddStep(a, n) [src/pagerankCuda.hxx:108]
            │   │
            │   ├─→ sourceOffsets(xt, ks) [src/vertices.hxx]
            │   ├─→ destinationIndices(xt, ks) [src/edges.hxx]
            │   ├─→ vertexData(xt, ks) [src/vertices.hxx]
            │   │
            │   ├─→ CUDA Memory Allocation
            │   │   ├─→ cudaSetDeviceFlags()
            │   │   ├─→ cudaHostAlloc() × 2
            │   │   └─→ cudaMalloc() × 9
            │   │
            │   ├─→ CUDA Memory Transfers (Host → Device)
            │   │   └─→ cudaMemcpy() × 5
            │   │
            │   ├─→ measureDurationMarked() [src/_utility.hxx]
            │   │   ├─→ fill(r, 1/N) [src/_vector.hxx]
            │   │   ├─→ cudaMemcpy() × 2 (initialize aD, rD)
            │   │   │
            │   │   ├─→ pagerankFactorCu(fD, vdataD, 0, N, p) [src/pagerankCuda.hxx:31]
            │   │   │   └─→ pagerankFactorKernel<<<G,B>>>(...)
            │   │   │       └─→ Kernel: Compute f[v] = p/degree[v]
            │   │   │
            │   │   └─→ pagerankCudaLoop() [src/pagerankCuda.hxx:130]
            │   │       ├─→ Loop: for (l=1; l<maxIterations; l++)
            │   │       │   │
            │   │       │   ├─→ sumIfNotCu(r0D, rD, vdataD, N) [src/_cuda.hxx]
            │   │       │   │   └─→ sumIfNotKernel<<<G,B>>>(...)
            │   │       │   │       └─→ Kernel: Sum ranks of dangling nodes
            │   │       │   │
            │   │       │   ├─→ multiplyCu(cD, rD, fD, n) [src/_cuda.hxx]
            │   │       │   │   └─→ multiplyKernel<<<G,B>>>(...)
            │   │       │   │       └─→ Kernel: c[v] = r[v] * f[v]
            │   │       │   │
            │   │       │   ├─→ cudaMemcpy(r0, r0D, DeviceToHost)
            │   │       │   ├─→ sum(r0, R) [src/_algorithm.hxx]
            │   │       │   ├─→ Compute: c0 = (1-p)/N + p*sum/N
            │   │       │   │
            │   │       │   ├─→ pagerankSwitchedCu(aD, cD, ...) [src/pagerankCuda.hxx:93]
            │   │       │   │   └─→ for (n : ns)
            │   │       │   │       ├─→ if (n>0): pagerankBlockCu() [src/pagerankCuda.hxx:57]
            │   │       │   │       │   └─→ pagerankBlockKernel<<<G,B>>>(...)
            │   │       │   │       │       └─→ Kernel: Block-per-vertex rank update
            │   │       │   │       │
            │   │       │   │       └─→ else: pagerankThreadCu() [src/pagerankCuda.hxx:80]
            │   │       │   │           └─→ pagerankThreadKernel<<<G,B>>>(...)
            │   │       │   │               └─→ Kernel: Thread-per-vertex rank update
            │   │       │   │
            │   │       │   ├─→ l1NormCu(eD, rD, aD, n) [src/_cuda.hxx]
            │   │       │   │   └─→ l1NormKernel<<<G,B>>>(...)
            │   │       │   │       └─→ Kernel: Compute |r - a|
            │   │       │   │
            │   │       │   ├─→ cudaMemcpy(e, eD, DeviceToHost)
            │   │       │   ├─→ sum(e, R)
            │   │       │   ├─→ if (error < tolerance): break
            │   │       │   └─→ swap(aD, rD)
            │   │       │
            │   │       └─→ Return iteration count l
            │   │
            │   ├─→ cudaMemcpy(a.data(), aD, DeviceToHost)
            │   │
            │   ├─→ CUDA Memory Cleanup
            │   │   ├─→ cudaFreeHost() × 2
            │   │   └─→ cudaFree() × 9
            │   │
            │   └─→ Return PagerankResult<T>{ranks, iterations, time}
            │
            └─→ l1Norm(a2.ranks, a1.ranks) [src/_vector.hxx]
                └─→ Return T (error vs. baseline)
```

---

## Detailed Component Workflows

### 1. Graph Loading Workflow

**Function:** `readMtx(file)` - [src/mtx.hxx](src/mtx.hxx)

```
Start: readMtx(file)
    ↓
1. Open file stream
    ↓
2. Parse MatrixMarket header
   - Read: %%MatrixMarket matrix coordinate pattern symmetric/general
   - Skip comment lines (starting with %)
    ↓
3. Read matrix dimensions
   - rows, cols, entries
    ↓
4. Create DiGraph<> with max(rows, cols) vertices
    ↓
5. For each entry:
   - Read: u, v (1-indexed)
   - Convert to 0-indexed: u-1, v-1
   - Add edge: graph.addEdge(u-1, v-1)
   - If symmetric: also add reverse edge
    ↓
6. Close file stream
    ↓
Return: DiGraph<> graph
```

### 2. Graph Transpose Workflow

**Function:** `transposeWithDegree(x)` - [src/transpose.hxx](src/transpose.hxx)

```
Start: transposeWithDegree(x)
    ↓
1. Get graph order N
    ↓
2. Create new DiGraph<int> xt (with int vertex data for degrees)
    ↓
3. Add N vertices to xt
    ↓
4. For each edge (u → v) in x:
   - Add reverse edge (v → u) to xt
    ↓
5. For each vertex v in xt:
   - Compute out-degree in x
   - Store as vertex data: xt.setVertexData(v, degree)
    ↓
Return: DiGraph<int> xt (transpose with degrees)
```

### 3. CUDA PageRank Workflow

**Function:** `pagerankCuda(xt, init, options)` - [src/pagerankCuda.hxx:152](src/pagerankCuda.hxx)

#### Phase 1: Preprocessing (CPU)

```
Start: pagerankCuda(xt, init, options)
    ↓
1. Extract parameters from options
   - p = damping factor (0.85)
   - E = tolerance (1e-6)
   - L = max iterations (500)
   - switchDegree = vertex degree threshold
   - switchLimit = partition size limit
    ↓
2. Partition vertices by degree
   - vertices with degree < switchDegree → low-degree partition
   - vertices with degree >= switchDegree → high-degree partition
   Function: vertices(xt, fm, fp)
    ↓
3. Compute wave vector (execution plan)
   - ns[0] = -count(low-degree) [negative = use thread-per-vertex]
   - ns[1] = count(high-degree)   [positive = use block-per-vertex]
   Function: pagerankWave(xt, options)
    ↓
4. Build CSR representation
   - vfrom = vertex offset array (row pointers)
   - efrom = edge destination array (column indices)
   - vdata = vertex degree array
   Functions: sourceOffsets(), destinationIndices(), vertexData()
    ↓
5. Allocate CPU pinned memory
   - e[R]  = error vector (partial sums)
   - r0[R] = dangling rank vector (partial sums)
    ↓
6. Allocate GPU device memory
   - eD[R]     = error (device)
   - r0D[R]    = dangling ranks (device)
   - aD[N]     = new ranks (device)
   - rD[N]     = current ranks (device)
   - cD[N]     = contribution vector (device)
   - fD[N]     = factor vector (device)
   - vfromD[]  = CSR row pointers (device)
   - efromD[]  = CSR column indices (device)
   - vdataD[]  = vertex degrees (device)
    ↓
7. Transfer graph data to GPU
   - cudaMemcpy(vfromD ← vfrom)
   - cudaMemcpy(efromD ← efrom)
   - cudaMemcpy(vdataD ← vdata)
```

#### Phase 2: Initialization (GPU)

```
8. Initialize ranks
   - If init vector provided: r = init
   - Else: r[v] = 1/N for all v
    ↓
9. Transfer initial ranks to GPU
   - cudaMemcpy(aD ← r)
   - cudaMemcpy(rD ← r)
    ↓
10. Compute factor vector
    Launch: pagerankFactorKernel<<<G,B>>>
    - For each vertex v:
      - f[v] = p / degree[v]  (if degree > 0)
      - f[v] = 0              (if degree = 0, dangling node)
```

#### Phase 3: Iterative Computation (GPU)

```
11. Main iteration loop (repeat until convergence)
    ↓
    ┌──────────────────────────────────────────┐
    │ Loop: for (iteration = 1; iteration < L) │
    └──────────────────────────────────────────┘
        ↓
    A. Sum dangling ranks
       Launch: sumIfNotKernel<<<G,B>>>
       - For each vertex v:
         - If degree[v] = 0: contribute r[v] to sum
         - Store partial sums in r0D
        ↓
    B. Compute contribution vector
       Launch: multiplyKernel<<<G,B>>>
       - For each vertex v:
         - c[v] = r[v] * f[v]
        ↓
    C. Transfer dangling sum to CPU
       - cudaMemcpy(r0 ← r0D)
       - danglingSum = sum(r0)
        ↓
    D. Compute teleportation constant
       - c0 = (1-p)/N + p*danglingSum/N
        ↓
    E. Update ranks (switched approach)
       Call: pagerankSwitchedCu(aD, cD, vfromD, efromD, ns, c0)
       ↓
       For each partition in wave vector ns:
       ├─→ If ns[i] > 0 (high-degree partition):
       │   Launch: pagerankBlockKernel<<<G,B>>>
       │   - Block-per-vertex processing
       │   - Each block handles one vertex
       │   - Shared memory reduction
       │   - a[v] = c0 + Σ(c[u]) for u→v
       │
       └─→ Else ns[i] < 0 (low-degree partition):
           Launch: pagerankThreadKernel<<<G,B>>>
           - Thread-per-vertex processing
           - Each thread handles one vertex
           - a[v] = c0 + Σ(c[u]) for u→v
        ↓
    F. Compute L1 norm error
       Launch: l1NormKernel<<<G,B>>>
       - For each vertex v:
         - Contribute |a[v] - r[v]| to partial sums
       - Store in eD
        ↓
    G. Transfer error to CPU
       - cudaMemcpy(e ← eD)
       - totalError = sum(e)
        ↓
    H. Check convergence
       - If totalError < E: break (converged)
        ↓
    I. Swap rank vectors for next iteration
       - swap(aD, rD)
       - (aD becomes current, rD becomes old)
        ↓
    └─→ Repeat or exit loop
        ↓
    Return: iteration count l
```

#### Phase 4: Finalization (CPU)

```
12. Transfer final ranks to CPU
    - cudaMemcpy(a ← aD)
    ↓
13. Decompress ranks (undo vertex reordering)
    - ranks = decompressContainer(xt, a, ks)
    ↓
14. Free GPU memory
    - cudaFree(eD, r0D, aD, rD, cD, fD)
    - cudaFree(vfromD, efromD, vdataD)
    ↓
15. Free CPU pinned memory
    - cudaFreeHost(e, r0)
    ↓
Return: PagerankResult{ranks, iterations, time}
```

---

## Data Flow Diagrams

### Memory Layout and Data Flow

```
┌─────────────────────────────────────────────────────────────────┐
│                        CPU (Host) Memory                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  Graph Data:                                                     │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │ vfrom[N+1]   │  │ efrom[E]     │  │ vdata[N]     │          │
│  │ (CSR rows)   │  │ (CSR cols)   │  │ (degrees)    │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
│         │                 │                  │                   │
│         └─────────────────┼──────────────────┘                   │
│                           │ cudaMemcpy                           │
│                           ↓                                      │
│  Rank Vectors:                                                   │
│  ┌──────────────┐  ┌──────────────┐                             │
│  │ r[N]         │  │ a[N]         │                             │
│  │ (current)    │  │ (new)        │                             │
│  └──────────────┘  └──────────────┘                             │
│         │                 ↑                                      │
│         │ cudaMemcpy      │ cudaMemcpy                           │
│         ↓                 │                                      │
└─────────────────────────────────────────────────────────────────┘
                            │
                            │
┌─────────────────────────────────────────────────────────────────┐
│                      GPU (Device) Memory                         │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  Graph Data (Read-Only):                                         │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │ vfromD[N+1]  │  │ efromD[E]    │  │ vdataD[N]    │          │
│  │ (CSR rows)   │  │ (CSR cols)   │  │ (degrees)    │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
│         ↓                 ↓                  ↓                   │
│         └─────────────────┼──────────────────┘                   │
│                           ↓                                      │
│  ┌─────────────────────────────────────────────────────┐        │
│  │            CUDA Kernels Processing                  │        │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────┐          │        │
│  │  │ Factor   │→│ Contrib  │→│ Switched │          │        │
│  │  │ Kernel   │  │ Kernel   │  │ Kernels  │          │        │
│  │  └──────────┘  └──────────┘  └──────────┘          │        │
│  └─────────────────────────────────────────────────────┘        │
│         ↓                 ↓                  ↓                   │
│  Computation Vectors:                                            │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐          │
│  │ fD[N]        │  │ cD[N]        │  │ rD[N]        │          │
│  │ (factors)    │  │ (contrib)    │  │ (current)    │          │
│  └──────────────┘  └──────────────┘  └──────────────┘          │
│                                              ↑ ↓                 │
│                                          swap each iter          │
│                                              ↓ ↑                 │
│  Result Vectors:                         ┌──────────────┐        │
│  ┌──────────────┐  ┌──────────────┐     │ aD[N]        │        │
│  │ eD[R]        │  │ r0D[R]       │     │ (new ranks)  │        │
│  │ (errors)     │  │ (dangling)   │     └──────────────┘        │
│  └──────────────┘  └──────────────┘            │                │
│         │                 │                     │                │
└─────────┼─────────────────┼─────────────────────┼────────────────┘
          │                 │                     │
          │ cudaMemcpy      │                     │
          ↓                 ↓                     ↓
     ┌─────────┐      ┌─────────┐         ┌─────────┐
     │ e[R]    │      │ r0[R]   │         │ a[N]    │
     │ (CPU)   │      │ (CPU)   │         │ (CPU)   │
     └─────────┘      └─────────┘         └─────────┘
          │                 │                     │
          └────→ sum() ←────┘                     │
                  ↓                                │
           Check convergence                      │
                                            Final result
```

---

## CUDA Kernel Execution

### Kernel Launch Configurations

```cpp
// Thread-per-Vertex Kernels
BLOCK_DIM_PRT = 128 threads/block
GRID_DIM_PRT  = 8192 blocks
Total threads = 128 × 8192 = 1,048,576 threads

// Block-per-Vertex Kernels
BLOCK_DIM_PRB = 64 threads/block
GRID_DIM_PRB  = min(high_degree_count, GRID_LIMIT)
Total blocks = number of high-degree vertices
```

### 1. Factor Kernel

**Function:** `pagerankFactorKernel<<<G,B>>>(fD, vdataD, 0, N, p)`
**File:** [src/pagerankCuda.hxx:22](src/pagerankCuda.hxx)

```cpp
// Each thread processes multiple vertices
for (int v = blockIdx.x * blockDim.x + threadIdx.x;
     v < N;
     v += gridDim.x * blockDim.x) {

    int degree = vdata[v];
    f[v] = (degree > 0) ? p / degree : 0;
}
```

**Purpose:** Precompute damping factor divided by out-degree
**Output:** `f[v] = 0.85 / degree[v]` for each vertex

### 2. Thread-per-Vertex Kernel

**Function:** `pagerankThreadKernel<<<G,B>>>(aD, cD, vfromD, efromD, i, n, c0)`
**File:** [src/pagerankCuda.hxx:70](src/pagerankCuda.hxx)

```cpp
// Each thread processes one vertex
for (int v = i + blockIdx.x * blockDim.x + threadIdx.x;
     v < i + n;
     v += gridDim.x * blockDim.x) {

    int edge_begin = vfrom[v];
    int in_degree = vfrom[v+1] - vfrom[v];

    // Sum contributions from incoming neighbors
    float sum = 0.0;
    for (int e = 0; e < in_degree; e++) {
        int u = efrom[edge_begin + e];  // predecessor vertex
        sum += c[u];
    }

    a[v] = c0 + sum;  // new rank = teleportation + neighbor contributions
}
```

**Best for:** Vertices with low in-degree (< switchDegree)
**Workload:** Each thread sequentially sums contributions
**Performance:** Efficient for small neighborhoods

### 3. Block-per-Vertex Kernel

**Function:** `pagerankBlockKernel<<<G,B>>>(aD, cD, vfromD, efromD, i, n, c0)`
**File:** [src/pagerankCuda.hxx:44](src/pagerankCuda.hxx)

```cpp
__shared__ float cache[BLOCK_LIMIT];  // Shared memory for reduction

// Each block processes one vertex
for (int v = i + blockIdx.x; v < i + n; v += gridDim.x) {

    int edge_begin = vfrom[v];
    int in_degree = vfrom[v+1] - vfrom[v];

    // Phase 1: Parallel sum with stride
    float partial_sum = 0.0;
    for (int e = threadIdx.x; e < in_degree; e += blockDim.x) {
        int u = efrom[edge_begin + e];
        partial_sum += c[u];
    }
    cache[threadIdx.x] = partial_sum;
    __syncthreads();

    // Phase 2: Reduction in shared memory
    // Binary reduction tree
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            cache[threadIdx.x] += cache[threadIdx.x + stride];
        }
        __syncthreads();
    }

    // Thread 0 writes final result
    if (threadIdx.x == 0) {
        a[v] = c0 + cache[0];
    }
}
```

**Best for:** Vertices with high in-degree (≥ switchDegree)
**Workload:** Block of threads cooperate to sum contributions
**Performance:** Efficient for large neighborhoods using shared memory reduction

### 4. L1 Norm Kernel

**Function:** `l1NormKernel<<<G,B>>>(eD, rD, aD, N)`
**File:** [src/_cuda.hxx](src/_cuda.hxx)

```cpp
// Each thread computes partial sum of |a - r|
for (int v = blockIdx.x * blockDim.x + threadIdx.x;
     v < N;
     v += gridDim.x * blockDim.x) {

    partial_error += abs(a[v] - r[v]);
}

// Reduction to compute total error
// (stored in eD for later CPU sum)
```

**Purpose:** Compute convergence metric
**Output:** `error = Σ|a[v] - r[v]|`

---

## Memory Management

### Memory Allocation Strategy

```
CPU Pinned Memory (cudaHostAlloc):
├─ e[R]  = 4×R bytes  (error partial sums)
└─ r0[R] = 4×R bytes  (dangling rank partial sums)

GPU Device Memory (cudaMalloc):
├─ eD[R]     = 4×R bytes      (error on device)
├─ r0D[R]    = 4×R bytes      (dangling ranks on device)
├─ aD[N]     = 4×N bytes      (new ranks)
├─ rD[N]     = 4×N bytes      (current ranks)
├─ cD[N]     = 4×N bytes      (contribution vector)
├─ fD[N]     = 4×N bytes      (factor vector)
├─ vfromD[]  = 4×(N+1) bytes  (CSR row pointers)
├─ efromD[]  = 4×E bytes      (CSR column indices)
└─ vdataD[]  = 4×N bytes      (vertex degrees)

Total GPU Memory = 4×(2R + 5N + N+1 + E) bytes
                 = 4×(2R + 6N + E + 1) bytes

For N=1M vertices, E=10M edges, R=1024:
Total ≈ 4×(2048 + 6M + 10M + 1) = 64 MB
```

### Data Transfer Patterns

```
Phase 1: Initialization (one-time)
  Host → Device:
  ├─ vfrom  → vfromD  (graph structure)
  ├─ efrom  → efromD  (graph structure)
  ├─ vdata  → vdataD  (graph structure)
  ├─ r      → aD      (initial ranks)
  └─ r      → rD      (initial ranks)

Phase 2: Iteration (per iteration)
  Device → Host:
  ├─ r0D → r0  (dangling rank partial sums)
  └─ eD  → e   (error partial sums)

Phase 3: Finalization (one-time)
  Device → Host:
  └─ aD → a  (final ranks)
```

**Optimization:** Minimal data transfer, only reduction results

---

## Algorithm Implementation Details

### PageRank Formula

```
PR(v) = (1-d)/N + d × Σ(PR(u) / outdegree(u))
                     u→v

Where:
- d = damping factor (0.85)
- N = total vertices
- u→v = all edges pointing to v
```

### CUDA Implementation

```
// Factored form for efficiency:
f[u] = d / outdegree(u)        // Precomputed
c[u] = PR(u) × f[u]            // Contribution per iteration
c0   = (1-d)/N + d×(Σ dangling_PR)/N  // Teleportation constant

PR_new(v) = c0 + Σ c[u]
                 u→v
```

### Switched Strategy Logic

**Decision Tree:**

```
For each vertex v:
    if (indegree(v) < switchDegree):
        → Use thread-per-vertex kernel
        → Fast for small neighborhoods
    else:
        → Use block-per-vertex kernel
        → Efficient parallel reduction for large neighborhoods
```

**Partitioning Example:**

```
switchDegree = 64
vertices = [v0, v1, v2, ..., v999]
indegrees = [10, 5, 200, 150, 30, 500, ...]

After partitioning:
low_degree  = [v0, v1, v4, ...]  (indegree < 64)
high_degree = [v2, v3, v5, ...]  (indegree ≥ 64)

Execution:
1. pagerankThreadKernel for low_degree vertices
2. pagerankBlockKernel for high_degree vertices
```

### Convergence Check

```
error = Σ|PR_new(v) - PR_current(v)|
       v

if (error < tolerance):
    converged = true
    break
else:
    swap(PR_new, PR_current)
    continue
```

---

## Performance Optimization Techniques

### 1. Memory Coalescing

- CSR format ensures sequential memory access
- Warp threads access contiguous memory locations
- Improves DRAM bandwidth utilization

### 2. Shared Memory Reduction

- Block-per-vertex uses `__shared__` memory
- Reduces global memory accesses
- Fast on-chip memory for accumulation

### 3. Kernel Fusion

- Factor computation separate (one-time)
- Rank update kernels fused with accumulation
- Reduces kernel launch overhead

### 4. Pinned Memory

- `cudaHostAlloc` for faster PCIe transfers
- Enables DMA without staging buffers
- Reduces latency for small transfers

### 5. Dynamic Partitioning

- Adaptive kernel selection per vertex degree
- Optimizes warp occupancy
- Balances workload across SMs

---

## Parameter Tuning Guide

### Switch Degree

```
switchDegree: Threshold for kernel selection

Low value (2-16):
+ More vertices use block-per-vertex
- Higher overhead for low-degree vertices

High value (256-1024):
+ More vertices use thread-per-vertex
- Inefficient for high-degree vertices

Optimal: 32-64 (empirically determined)
```

### Switch Limit

```
switchLimit: Minimum partition size

Low value (1-4):
+ Fine-grained partitioning
- Potential load imbalance

High value (64-512):
+ Larger batches for each kernel
- May force suboptimal kernel choice

Optimal: 32 (empirically determined)
```

### Repeat Count

```
repeat: Number of timing runs

Low value (1-3):
+ Faster experiment completion
- Less accurate timing

High value (10-50):
+ More accurate statistics
- Longer experiment duration

Standard: 5 runs
```

---

## Execution Example

### Command Line

```bash
./a.out /home/Resources/graphs/PHEM-graphs/europe_osm.mtx 5
```

### Expected Output

```
Loading graph /home/Resources/graphs/PHEM-graphs/europe_osm.mtx ...
order: 50912018 size: 54054660 {}
order: 50912018 size: 54054660 {} (transposeWithDegree)
[  1234.567 ms; 051 iters.] [0.0000e+00 err.] pagerankNvgraph
[  1150.234 ms; 051 iters.] [1.2345e-04 err.] pagerankCuda [degree=2; limit=1]
[  1089.456 ms; 051 iters.] [1.2340e-04 err.] pagerankCuda [degree=2; limit=2]
...
[   987.654 ms; 051 iters.] [1.2338e-04 err.] pagerankCuda [degree=64; limit=32]
...
```

### Interpretation

- **Time (ms):** Execution time for `repeat` runs (averaged)
- **Iterations:** Number of iterations to converge
- **Error:** L1-norm difference vs. nvGraph baseline
- **Parameters:** degree=switchDegree, limit=switchLimit

---

## Summary

This workflow document provides a comprehensive view of the PageRank-Het implementation:

1. **Main execution flow:** From graph loading to result output
2. **Function call hierarchy:** Complete call graph with file locations
3. **Component workflows:** Detailed steps for each major component
4. **Data flow:** Memory layout and transfer patterns
5. **CUDA kernels:** Implementation details and optimization strategies
6. **Memory management:** Allocation strategy and transfer patterns
7. **Algorithm details:** Mathematical formulation and CUDA implementation

For further details, refer to:
- [AGENTS.md](AGENTS.md) - Repository structure and component documentation
- [README.md](README.md) - Experimental results and performance analysis
- Source code files in [src/](src/) directory

---

*Last Updated: 2025-11-29*
*Generated by: Claude Code Workflow Analysis*
