// First GPU check: y = a x + y in FP32 and FP64, timed, checked against the CPU.
// Three versions of the same kernel, to see what keeps the memory busy:
//   1 "one per thread"  : thread i updates y[i]                                  (the first version, kept as the baseline)
//   2 "grid-stride"     : a fixed grid of 4 blocks per SM; each thread loops over i, i + stride, i + 2 stride, ...
//   3 "vector loads"    : as 2, but each thread loads 16 bytes at once (float4 = 4 floats, double2 = 2 doubles)
// The kernel is memory-bound: 2 flop per element against 3 * sizeof(T) bytes. Its speed is the bytes per second.
// Builds for H100 (sm_90, CLAIX) and B200 (sm_100, Engaging) in one binary; see gpu_test_engaging.sh.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#define CK(c) do { cudaError_t e = (c); if (e != cudaSuccess) { printf("CUDA error %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)

// 1: one element per thread
template <typename T> __global__ void axpy_one(int n, T a, const T* x, T* y) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = a * x[i] + y[i];
    }
}

// 2: grid-stride loop, several elements per thread
template <typename T> __global__ void axpy_stride(int n, T a, const T* x, T* y) {
    int first = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = first; i < n; i += stride) {
        y[i] = a * x[i] + y[i];
    }
}

// 3: grid-stride loop over 16-byte vectors. V is float4 for float and double2 for double.
// cudaMalloc returns 256-byte aligned memory, so x and y may be read as V. The last n % width elements are done one by one.
template <typename T> struct Vec;
template <> struct Vec<float>  { using V = float4;  static constexpr int width = 4; };
template <> struct Vec<double> { using V = double2; static constexpr int width = 2; };

__device__ inline float4 axpy_vec(float a, float4 x, float4 y) {
    float4 r;
    r.x = a * x.x + y.x;
    r.y = a * x.y + y.y;
    r.z = a * x.z + y.z;
    r.w = a * x.w + y.w;
    return r;
}
__device__ inline double2 axpy_vec(double a, double2 x, double2 y) {
    double2 r;
    r.x = a * x.x + y.x;
    r.y = a * x.y + y.y;
    return r;
}

template <typename T> __global__ void axpy_vector(int n, T a, const T* x, T* y) {
    using V = typename Vec<T>::V;
    const int width = Vec<T>::width;
    int n_vec = n / width;                                   // number of whole vectors
    const V* xv = reinterpret_cast<const V*>(x);
    V* yv = reinterpret_cast<V*>(y);
    int first = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int k = first; k < n_vec; k += stride) {
        yv[k] = axpy_vec(a, xv[k], yv[k]);
    }
    for (int i = n_vec * width + first; i < n; i += stride) {   // the tail
        y[i] = a * x[i] + y[i];
    }
}

template <typename T> void run(const char* name, int n, int sms) {
    std::vector<T> x(n), y0(n), y(n);
    for (int i = 0; i < n; ++i) { x[i] = T(i % 97) / 97; y0[i] = T(1); }
    T *dx, *dy; CK(cudaMalloc(&dx, n * sizeof(T))); CK(cudaMalloc(&dy, n * sizeof(T)));
    CK(cudaMemcpy(dx, x.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    const int block = 256, reps = 50;
    const int grid_one = (n + block - 1) / block;            // version 1: one thread per element
    const int grid_fixed = 4 * sms;                          // versions 2 and 3: 4 blocks of 256 threads per SM
    const char* labels[3] = {"one per thread", "grid-stride", "vector loads"};
    for (int version = 0; version < 3; ++version) {
        CK(cudaMemcpy(dy, y0.data(), n * sizeof(T), cudaMemcpyHostToDevice));
        for (int r = 0; r < reps + 1; ++r) {                 // call 0 is the warm-up, calls 1..reps are timed
            if (r == 1) cudaEventRecord(t0);
            if (version == 0) axpy_one<<<grid_one, block>>>(n, T(2), dx, dy);
            if (version == 1) axpy_stride<<<grid_fixed, block>>>(n, T(2), dx, dy);
            if (version == 2) axpy_vector<<<grid_fixed, block>>>(n, T(2), dx, dy);
        }
        cudaEventRecord(t1); CK(cudaEventSynchronize(t1)); CK(cudaGetLastError());
        float ms; cudaEventElapsedTime(&ms, t0, t1);
        CK(cudaMemcpy(y.data(), dy, n * sizeof(T), cudaMemcpyDeviceToHost));
        double err = 0;                                       // y = 1 + (reps + 1) * 2 x
        for (int i = 0; i < n; ++i) err = fmax(err, fabs((double)y[i] - (1.0 + (reps + 1) * 2.0 * (double)x[i])));
        double gbs = 3.0 * n * sizeof(T) * reps / (ms * 1e-3) / 1e9;   // read x, read y, write y
        printf("%s  %-15s n = %d  %.3f ms per call  %5.0f GB/s  max error %.1e\n", name, labels[version], n, ms / reps, gbs, err);
    }
    cudaFree(dx); cudaFree(dy);
}

int main() {
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    printf("GPU: %s, %.0f GB, compute capability %d.%d, %d SMs\n", p.name, p.totalGlobalMem / 1e9, p.major, p.minor, p.multiProcessorCount);
    run<float>("FP32", 1 << 28, p.multiProcessorCount);
    run<double>("FP64", 1 << 27, p.multiProcessorCount);
    return 0;
}
