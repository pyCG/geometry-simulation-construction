// gpu_kernels.cu -- device code of gpufem.gpu (milestones M3, M4 and M5 on the GPU), compiled at run time by
// CuPy (NVRTC) for the GPU that runs it. Same arithmetic as the C++ core (src/cpp/gpufem_core.cpp):
//
//   spmv_csr_vector<T>   CSR SpMV, one warp per row (as results/M3/cuda/kernels.cuh), float or double
//   spmv_csr_scalar<T>   CSR SpMV, one thread per row
//   hex8_assemble_colour Hex8 element stiffness computed on the GPU and added straight into the CSR values of a
//                        known pattern; one launch per element colour (elements of one colour share no node), so
//                        no atomics and the result does not change from run to run
//   mf_apply_colour<P,T> matrix-free Q_P elasticity, y += K_e x_e per element with sum factorisation; one launch
//                        per colour (deterministic)
//   mf_apply_atomic<P,T> the same over all elements at once, scatter with atomicAdd (order of the sums changes
//                        from run to run, last bits differ)
//
// Conventions as in gpufem.mesh: DOF = 3*node + component; Voigt [xx, yy, zz, yz, xz, xy], engineering shear.
// Only features of sm_90 and older are used, so the same source runs on the H100 (sm_90) and the B200 (sm_100).

// ------------------------------------------------------------------------------------------------ SpMV
template <class T>
__device__ __forceinline__ T warp_sum(T v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, offset);
    return v;
}

template <class T>
__global__ void spmv_csr_vector(int n_rows, const int* __restrict__ indptr, const int* __restrict__ indices,
                                const T* __restrict__ data, const T* __restrict__ x, T* __restrict__ y) {
    const long long warp = (blockIdx.x * (long long)blockDim.x + threadIdx.x) >> 5;
    const long long n_warps = ((long long)blockDim.x * gridDim.x) >> 5;
    const int lane = threadIdx.x & 31;
    for (long long row = warp; row < n_rows; row += n_warps) {
        T acc = 0;
        for (int k = indptr[row] + lane; k < indptr[row + 1]; k += 32) {
            acc += data[k] * x[indices[k]];
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            y[row] = acc;
        }
    }
}

template <class T>
__global__ void spmv_csr_scalar(int n_rows, const int* __restrict__ indptr, const int* __restrict__ indices,
                                const T* __restrict__ data, const T* __restrict__ x, T* __restrict__ y) {
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (long long row = blockIdx.x * (long long)blockDim.x + threadIdx.x; row < n_rows; row += stride) {
        T acc = 0;
        for (int k = indptr[row]; k < indptr[row + 1]; ++k) {
            acc += data[k] * x[indices[k]];
        }
        y[row] = acc;
    }
}

// ------------------------------------------------------------------------------------------------ Hex8 assembly
// Nonzeros of the B column of DOF (a, c): the Voigt rows and the gradient component they hold.
__device__ const int B_ROW[3][3] = {{0, 4, 5}, {1, 3, 5}, {2, 3, 4}};
__device__ const int B_GRAD[3][3] = {{0, 2, 1}, {1, 2, 0}, {2, 1, 0}};

// Position of column `col` in CSR row `row` (columns sorted); -1 if it is not in the pattern.
__device__ int csr_find(const int* __restrict__ indptr, const int* __restrict__ indices, int row, int col) {
    int lo = indptr[row];
    int hi = indptr[row + 1] - 1;
    while (lo <= hi) {
        const int mid = (lo + hi) >> 1;
        const int v = indices[mid];
        if (v == col) return mid;
        if (v < col) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}

// One thread per element of one colour. For every quadrature point: Jacobian, its inverse, physical gradients
// G[q][a][j]. Then every 3 x 3 block (a, b) of K_e = sum_q w_q det J_q B_a^T D B_b is formed and added to the CSR
// values. The rows of node a are found once per (a, b) pair: the 3 x 3 block columns are contiguous and sorted.
// dN: (8 quadrature points, 8 nodes, 3) reference gradients; w: 8 weights; D: 6 x 6. bad[0] is set to 1 when
// det J <= 0 at a quadrature point (element inverted) or a block is missing from the pattern.
__global__ void hex8_assemble_colour(int m, const int* __restrict__ elems, const int* __restrict__ conn,
                                     const double* __restrict__ nodes, const double* __restrict__ dN,
                                     const double* __restrict__ w, const double* __restrict__ D,
                                     const int* __restrict__ indptr, const int* __restrict__ indices,
                                     double* __restrict__ data, int* __restrict__ bad) {
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x; t < m; t += stride) {
        const int e = elems[t];
        int node[8];
        double X[8][3];
        for (int a = 0; a < 8; ++a) {
            node[a] = conn[8 * e + a];
            for (int j = 0; j < 3; ++j) X[a][j] = nodes[3 * node[a] + j];
        }

        // physical gradients and w det J at the 8 quadrature points
        double G[8][8][3];
        double wd[8];
        for (int q = 0; q < 8; ++q) {
            const double* dNq = dN + q * 24;
            double J[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};   // J[i][j] = dx_j / dxi_i
            for (int a = 0; a < 8; ++a)
                for (int i = 0; i < 3; ++i)
                    for (int j = 0; j < 3; ++j) J[i][j] += dNq[a * 3 + i] * X[a][j];
            const double det = J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1]) -
                               J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0]) +
                               J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]);
            if (!(det > 0.0)) {
                bad[0] = 1;
            }
            double inv[3][3];
            inv[0][0] = (J[1][1] * J[2][2] - J[1][2] * J[2][1]) / det;
            inv[0][1] = (J[0][2] * J[2][1] - J[0][1] * J[2][2]) / det;
            inv[0][2] = (J[0][1] * J[1][2] - J[0][2] * J[1][1]) / det;
            inv[1][0] = (J[1][2] * J[2][0] - J[1][0] * J[2][2]) / det;
            inv[1][1] = (J[0][0] * J[2][2] - J[0][2] * J[2][0]) / det;
            inv[1][2] = (J[0][2] * J[1][0] - J[0][0] * J[1][2]) / det;
            inv[2][0] = (J[1][0] * J[2][1] - J[1][1] * J[2][0]) / det;
            inv[2][1] = (J[0][1] * J[2][0] - J[0][0] * J[2][1]) / det;
            inv[2][2] = (J[0][0] * J[1][1] - J[0][1] * J[1][0]) / det;
            for (int a = 0; a < 8; ++a)                          // dN/dx_j = sum_i invJ[j][i] dN/dxi_i
                for (int j = 0; j < 3; ++j)
                    G[q][a][j] = inv[j][0] * dNq[a * 3 + 0] + inv[j][1] * dNq[a * 3 + 1] + inv[j][2] * dNq[a * 3 + 2];
            wd[q] = w[q] * det;
        }

        // blocks (a, b): Kab[c][cc] = sum_q wd_q (B column (a, c))^T D (B column (b, cc))
        for (int a = 0; a < 8; ++a) {
            const int row0 = 3 * node[a];
            for (int b = 0; b < 8; ++b) {
                double Kab[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
                for (int q = 0; q < 8; ++q) {
                    for (int cc = 0; cc < 3; ++cc) {
                        // DB = D times the B column of DOF (b, cc): a 6-vector
                        const double g0 = G[q][b][B_GRAD[cc][0]];
                        const double g1 = G[q][b][B_GRAD[cc][1]];
                        const double g2 = G[q][b][B_GRAD[cc][2]];
                        double DB[6];
                        for (int mrow = 0; mrow < 6; ++mrow) {
                            DB[mrow] = D[mrow * 6 + B_ROW[cc][0]] * g0 + D[mrow * 6 + B_ROW[cc][1]] * g1 +
                                       D[mrow * 6 + B_ROW[cc][2]] * g2;
                        }
                        for (int c = 0; c < 3; ++c) {
                            const double b0 = wd[q] * G[q][a][B_GRAD[c][0]];
                            const double b1 = wd[q] * G[q][a][B_GRAD[c][1]];
                            const double b2 = wd[q] * G[q][a][B_GRAD[c][2]];
                            Kab[c][cc] += b0 * DB[B_ROW[c][0]] + b1 * DB[B_ROW[c][1]] + b2 * DB[B_ROW[c][2]];
                        }
                    }
                }
                // the block's place in the CSR values: same offset in the three rows of node a
                const int k0 = csr_find(indptr, indices, row0, 3 * node[b]);
                if (k0 < 0) {
                    bad[0] = 1;
                    continue;
                }
                const int offset = k0 - indptr[row0];
                for (int c = 0; c < 3; ++c) {
                    const int start = indptr[row0 + c] + offset;
                    for (int cc = 0; cc < 3; ++cc) {
                        data[start + cc] += Kab[c][cc];
                    }
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ matrix-free Q_P
// Local node a = i + nd*(j + nd*k) (lexicographic, x fastest); quadrature point q = qx + nq*(qy + nq*qz).
// geo holds per quadrature point dxi_d/dx_j (9 values) and w det J (1 value), stored component-major for
// coalesced loads: geo[(q * 10 + t) * ne + e]. Dmat (6 x 6), B1 and D1 ((P+1) x (P+1), [q][i]) are small tables.
template <int P, class T, bool ATOMIC>
__device__ void mf_element(int e, int ne, const int* __restrict__ conn, const T* __restrict__ geo,
                           const T* __restrict__ Dmat, const T* __restrict__ B1, const T* __restrict__ D1,
                           const T* __restrict__ x, T* __restrict__ y) {
    constexpr int nd = P + 1;
    constexpr int nq = P + 1;
    constexpr int nn = nd * nd * nd;
    constexpr int NQ = nq * nq * nq;
    const int* en = conn + (long long)e * nn;

    // H[c][d][q]: reference gradient d of displacement component c at q; later overwritten in place by
    // the test-function weights Q[c][d][q] (each q only needs its own H values)
    T H[3][3][NQ];
    for (int c = 0; c < 3; ++c) {
        T u[nn];
        for (int a = 0; a < nn; ++a) u[a] = x[3 * en[a] + c];
        T UB[nd][nd][nq], UD[nd][nd][nq];                 // [k][j][qx]
        for (int k = 0; k < nd; ++k)
            for (int j = 0; j < nd; ++j)
                for (int qx = 0; qx < nq; ++qx) {
                    T sb = 0, sd = 0;
                    for (int i = 0; i < nd; ++i) {
                        const T v = u[i + nd * (j + nd * k)];
                        sb += B1[qx * nd + i] * v;
                        sd += D1[qx * nd + i] * v;
                    }
                    UB[k][j][qx] = sb;
                    UD[k][j][qx] = sd;
                }
        T UBB[nd][nq][nq], UBD[nd][nq][nq], UDB[nd][nq][nq];   // [k][qy][qx]
        for (int k = 0; k < nd; ++k)
            for (int qy = 0; qy < nq; ++qy)
                for (int qx = 0; qx < nq; ++qx) {
                    T bb = 0, bd = 0, db = 0;
                    for (int j = 0; j < nd; ++j) {
                        bb += B1[qy * nd + j] * UB[k][j][qx];
                        bd += D1[qy * nd + j] * UB[k][j][qx];
                        db += B1[qy * nd + j] * UD[k][j][qx];
                    }
                    UBB[k][qy][qx] = bb;
                    UBD[k][qy][qx] = bd;
                    UDB[k][qy][qx] = db;
                }
        for (int qz = 0; qz < nq; ++qz)
            for (int qy = 0; qy < nq; ++qy)
                for (int qx = 0; qx < nq; ++qx) {
                    T d0 = 0, d1 = 0, d2 = 0;
                    for (int k = 0; k < nd; ++k) {
                        d0 += B1[qz * nd + k] * UDB[k][qy][qx];
                        d1 += B1[qz * nd + k] * UBD[k][qy][qx];
                        d2 += D1[qz * nd + k] * UBB[k][qy][qx];
                    }
                    const int q = qx + nq * (qy + nq * qz);
                    H[c][0][q] = d0;
                    H[c][1][q] = d1;
                    H[c][2][q] = d2;
                }
    }

    // quadrature-point physics: strain -> stress -> Q[i][d][q] (stored in H)
    for (int q = 0; q < NQ; ++q) {
        T gq[10];
        for (int t = 0; t < 10; ++t) gq[t] = geo[((long long)q * 10 + t) * ne + e];
        T g[3][3];                                        // g[c][j] = du_c / dx_j
        for (int c = 0; c < 3; ++c)
            for (int j = 0; j < 3; ++j)
                g[c][j] = H[c][0][q] * gq[0 * 3 + j] + H[c][1][q] * gq[1 * 3 + j] + H[c][2][q] * gq[2 * 3 + j];
        const T eps[6] = {g[0][0], g[1][1], g[2][2], g[1][2] + g[2][1], g[0][2] + g[2][0], g[0][1] + g[1][0]};
        T sig[6];
        for (int mrow = 0; mrow < 6; ++mrow) {
            T s = 0;
            for (int k = 0; k < 6; ++k) s += Dmat[mrow * 6 + k] * eps[k];
            sig[mrow] = s * gq[9];
        }
        const T S[3][3] = {{sig[0], sig[5], sig[4]}, {sig[5], sig[1], sig[3]}, {sig[4], sig[3], sig[2]}};
        for (int i = 0; i < 3; ++i)
            for (int d = 0; d < 3; ++d)
                H[i][d][q] = S[i][0] * gq[d * 3 + 0] + S[i][1] * gq[d * 3 + 1] + S[i][2] * gq[d * 3 + 2];
    }

    // transposed sum factorisation (z, then y, then x) and scatter
    for (int c = 0; c < 3; ++c) {
        T Z0[nd][nq][nq], Z1[nd][nq][nq], Z2[nd][nq][nq];   // [k][qy][qx]
        for (int k = 0; k < nd; ++k)
            for (int qy = 0; qy < nq; ++qy)
                for (int qx = 0; qx < nq; ++qx) {
                    T a0 = 0, a1 = 0, a2 = 0;
                    for (int qz = 0; qz < nq; ++qz) {
                        const int q = qx + nq * (qy + nq * qz);
                        a0 += B1[qz * nd + k] * H[c][0][q];
                        a1 += B1[qz * nd + k] * H[c][1][q];
                        a2 += D1[qz * nd + k] * H[c][2][q];
                    }
                    Z0[k][qy][qx] = a0;
                    Z1[k][qy][qx] = a1;
                    Z2[k][qy][qx] = a2;
                }
        T YD[nd][nd][nq], YB[nd][nd][nq];                 // [k][j][qx]
        for (int k = 0; k < nd; ++k)
            for (int j = 0; j < nd; ++j)
                for (int qx = 0; qx < nq; ++qx) {
                    T yd = 0, yb = 0;
                    for (int qy = 0; qy < nq; ++qy) {
                        yd += B1[qy * nd + j] * Z0[k][qy][qx];
                        yb += D1[qy * nd + j] * Z1[k][qy][qx] + B1[qy * nd + j] * Z2[k][qy][qx];
                    }
                    YD[k][j][qx] = yd;
                    YB[k][j][qx] = yb;
                }
        for (int k = 0; k < nd; ++k)
            for (int j = 0; j < nd; ++j)
                for (int i = 0; i < nd; ++i) {
                    T s = 0;
                    for (int qx = 0; qx < nq; ++qx) s += D1[qx * nd + i] * YD[k][j][qx] + B1[qx * nd + i] * YB[k][j][qx];
                    const long long dof = 3LL * en[i + nd * (j + nd * k)] + c;
                    if (ATOMIC) {
                        atomicAdd(&y[dof], s);
                    } else {
                        y[dof] += s;
                    }
                }
    }
}

template <int P, class T>
__global__ void mf_apply_colour(int m, const int* __restrict__ elems, int ne, const int* __restrict__ conn,
                                const T* __restrict__ geo, const T* __restrict__ Dmat, const T* __restrict__ B1,
                                const T* __restrict__ D1, const T* __restrict__ x, T* __restrict__ y) {
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x; t < m; t += stride) {
        mf_element<P, T, false>(elems[t], ne, conn, geo, Dmat, B1, D1, x, y);
    }
}

template <int P, class T>
__global__ void mf_apply_atomic(int ne, const int* __restrict__ conn, const T* __restrict__ geo,
                                const T* __restrict__ Dmat, const T* __restrict__ B1, const T* __restrict__ D1,
                                const T* __restrict__ x, T* __restrict__ y) {
    const long long stride = (long long)blockDim.x * gridDim.x;
    for (long long e = blockIdx.x * (long long)blockDim.x + threadIdx.x; e < ne; e += stride) {
        mf_element<P, T, true>((int)e, ne, conn, geo, Dmat, B1, D1, x, y);
    }
}
