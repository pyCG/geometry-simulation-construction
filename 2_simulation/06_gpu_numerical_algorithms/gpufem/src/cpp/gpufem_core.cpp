// gpufem._core: C++17 kernels of gpufem (milestones M2 and M4), bound to Python with pybind11.
//
// M2: element stiffness of any tensor-product hexahedron (Hex8 = Q1, Q2) from reference gradients,
//     assembly straight into CSR (no COO stage), CSR SpMV, Jacobi-PCG (the M1 loop, op for op).
// M4: matrix-free elasticity operator for Q1 and Q2 with sum factorisation, in float64 and float32.
//
// Determinism: every parallel loop writes disjoint memory. Scatters go colour by colour (elements of
// one colour share no node), dot products sum fixed blocks in a fixed order. Results therefore do not
// depend on the number of threads, which is what lets M2 reproduce the M1 iteration counts.
//
// Conventions as in gpufem.mesh: DOF = 3*node + component; Voigt [xx, yy, zz, yz, xz, xy] with
// engineering shear. Reference gradients dN[q][a][d] = dN_a/dxi_d at quadrature point q.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;
using i32 = std::int32_t;
using i64 = std::int64_t;

template <class T>
using carr = py::array_t<T, py::array::c_style | py::array::forcecast>;

// ---------------------------------------------------------------------------------------------
// threads
// ---------------------------------------------------------------------------------------------
static int get_num_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

static void set_num_threads(int n) {
#ifdef _OPENMP
    omp_set_num_threads(std::max(1, n));
#else
    (void)n;
#endif
}

// ---------------------------------------------------------------------------------------------
// mesh graphs: node -> elements, node -> neighbour nodes, greedy element colouring
// ---------------------------------------------------------------------------------------------
struct NodeElements {
    std::vector<i64> ptr;  // n_nodes + 1
    std::vector<i64> elem;
};

static NodeElements node_elements(const i64* conn, i64 ne, int nn, i64 n_nodes) {
    NodeElements g;
    g.ptr.assign(n_nodes + 1, 0);
    for (i64 k = 0; k < ne * nn; ++k) g.ptr[conn[k] + 1]++;
    for (i64 n = 0; n < n_nodes; ++n) g.ptr[n + 1] += g.ptr[n];
    g.elem.resize(g.ptr[n_nodes]);
    std::vector<i64> fill(g.ptr.begin(), g.ptr.end() - 1);
    for (i64 e = 0; e < ne; ++e)
        for (int a = 0; a < nn; ++a) g.elem[fill[conn[e * nn + a]]++] = e;
    return g;
}

// Greedy colouring: no two elements of one colour share a node. Elements of a colour in ascending id.
static std::vector<std::vector<i64>> colour_elements(const i64* conn, i64 ne, int nn, i64 n_nodes) {
    NodeElements g = node_elements(conn, ne, nn, n_nodes);
    std::vector<int> colour(ne, -1);
    std::vector<char> used;
    int n_colours = 0;
    for (i64 e = 0; e < ne; ++e) {
        used.assign(n_colours + 1, 0);
        for (int a = 0; a < nn; ++a) {
            const i64 n = conn[e * nn + a];
            for (i64 k = g.ptr[n]; k < g.ptr[n + 1]; ++k) {
                const int c = colour[g.elem[k]];
                if (c >= 0) used[c] = 1;
            }
        }
        int c = 0;
        while (used[c]) ++c;
        colour[e] = c;
        n_colours = std::max(n_colours, c + 1);
    }
    std::vector<std::vector<i64>> groups(n_colours);
    for (i64 e = 0; e < ne; ++e) groups[colour[e]].push_back(e);
    return groups;
}

struct NodeGraph {
    std::vector<i64> ptr;  // n_nodes + 1
    std::vector<i32> adj;  // sorted neighbour node ids (including the node itself)
};

static NodeGraph node_graph(const i64* conn, i64 ne, int nn, i64 n_nodes) {
    NodeElements g = node_elements(conn, ne, nn, n_nodes);
    std::vector<std::vector<i32>> nb(n_nodes);
#pragma omp parallel for schedule(dynamic, 256)
    for (i64 n = 0; n < n_nodes; ++n) {
        std::vector<i32>& v = nb[n];
        for (i64 k = g.ptr[n]; k < g.ptr[n + 1]; ++k) {
            const i64 e = g.elem[k];
            for (int a = 0; a < nn; ++a) v.push_back(static_cast<i32>(conn[e * nn + a]));
        }
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
    }
    NodeGraph out;
    out.ptr.assign(n_nodes + 1, 0);
    for (i64 n = 0; n < n_nodes; ++n) out.ptr[n + 1] = out.ptr[n] + static_cast<i64>(nb[n].size());
    out.adj.resize(out.ptr[n_nodes]);
#pragma omp parallel for schedule(static)
    for (i64 n = 0; n < n_nodes; ++n) std::copy(nb[n].begin(), nb[n].end(), out.adj.begin() + out.ptr[n]);
    return out;
}

// ---------------------------------------------------------------------------------------------
// element stiffness K_e = sum_q w_q det(J_q) B_q^T D B_q, for nn nodes and NQ quadrature points
// ---------------------------------------------------------------------------------------------
// Nonzeros of the B column of DOF (a, c): Voigt rows and the gradient component they hold.
static const int B_ROW[3][3] = {{0, 4, 5}, {1, 3, 5}, {2, 3, 4}};
static const int B_GRAD[3][3] = {{0, 2, 1}, {1, 2, 0}, {2, 1, 0}};

// Returns false when an element is inverted or degenerate (det J <= 0 at a quadrature point).
static bool element_K(int nn, int NQ, const double* X, const double* dN, const double* w, const double* D,
                      double* Ke, double* G, double* DB) {
    const int nd = 3 * nn;
    std::fill(Ke, Ke + nd * nd, 0.0);
    for (int q = 0; q < NQ; ++q) {
        const double* dNq = dN + q * nn * 3;
        double J[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};  // J_ij = dx_j / dxi_i
        for (int a = 0; a < nn; ++a)
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) J[i][j] += dNq[a * 3 + i] * X[a * 3 + j];
        const double det = J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1]) -
                           J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0]) +
                           J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]);
        if (!(det > 0.0)) return false;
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
        for (int a = 0; a < nn; ++a)  // dN/dx_j = sum_i invJ[j][i] dN/dxi_i
            for (int j = 0; j < 3; ++j)
                G[a * 3 + j] = inv[j][0] * dNq[a * 3 + 0] + inv[j][1] * dNq[a * 3 + 1] + inv[j][2] * dNq[a * 3 + 2];
        // DB = D * B (6 x nd)
        for (int col = 0; col < nd; ++col) {
            const int a = col / 3, c = col % 3;
            const double g0 = G[a * 3 + B_GRAD[c][0]], g1 = G[a * 3 + B_GRAD[c][1]], g2 = G[a * 3 + B_GRAD[c][2]];
            for (int m = 0; m < 6; ++m)
                DB[m * nd + col] = D[m * 6 + B_ROW[c][0]] * g0 + D[m * 6 + B_ROW[c][1]] * g1 + D[m * 6 + B_ROW[c][2]] * g2;
        }
        const double wd = w[q] * det;
        for (int p = 0; p < nd; ++p) {
            const int a = p / 3, c = p % 3;
            const double b0 = wd * G[a * 3 + B_GRAD[c][0]], b1 = wd * G[a * 3 + B_GRAD[c][1]],
                         b2 = wd * G[a * 3 + B_GRAD[c][2]];
            const double* r0 = DB + B_ROW[c][0] * nd;
            const double* r1 = DB + B_ROW[c][1] * nd;
            const double* r2 = DB + B_ROW[c][2] * nd;
            double* Kp = Ke + p * nd;
            for (int col = 0; col < nd; ++col) Kp[col] += b0 * r0[col] + b1 * r1[col] + b2 * r2[col];
        }
    }
    return true;
}

static void check_tables(const carr<double>& dN, const carr<double>& w, const carr<double>& D, int nn) {
    if (dN.ndim() != 3 || dN.shape(1) != nn || dN.shape(2) != 3)
        throw py::value_error("dN_ref must have shape (n_quad, n_nodes_per_element, 3)");
    if (w.ndim() != 1 || w.shape(0) != dN.shape(0)) throw py::value_error("weights must have shape (n_quad,)");
    if (D.ndim() != 2 || D.shape(0) != 6 || D.shape(1) != 6) throw py::value_error("D must be 6 x 6");
}

// X (ne, nn, 3) -> K_e (ne, 3nn, 3nn)
static py::array_t<double> element_stiffness(carr<double> X, carr<double> D, carr<double> dN, carr<double> w) {
    if (X.ndim() != 3 || X.shape(2) != 3) throw py::value_error("X must have shape (ne, nn, 3)");
    const i64 ne = X.shape(0);
    const int nn = static_cast<int>(X.shape(1)), NQ = static_cast<int>(dN.shape(0)), nd = 3 * nn;
    check_tables(dN, w, D, nn);
    py::array_t<double> out({ne, static_cast<i64>(nd), static_cast<i64>(nd)});
    double* K = out.mutable_data();
    const double *Xp = X.data(), *Dp = D.data(), *dNp = dN.data(), *wp = w.data();
    std::atomic<i64> bad{-1};
    {
        py::gil_scoped_release release;
#pragma omp parallel
        {
            std::vector<double> G(nn * 3), DB(6 * nd);
#pragma omp for schedule(static)
            for (i64 e = 0; e < ne; ++e)
                if (!element_K(nn, NQ, Xp + e * nn * 3, dNp, wp, Dp, K + e * nd * nd, G.data(), DB.data()))
                    bad.store(e);
        }
    }
    if (bad.load() >= 0)
        throw py::value_error("element(s) inverted or degenerate (det J <= 0), e.g. " + std::to_string(bad.load()));
    return out;
}

// ---------------------------------------------------------------------------------------------
// assembly straight into CSR
// ---------------------------------------------------------------------------------------------
// Returns (indptr int64, indices int32, data float64, n_colours). Pattern = every node pair that
// shares an element, as 3x3 blocks, columns sorted: the same pattern scipy builds from COO in M1.
static py::tuple assemble_csr(carr<double> nodes, carr<i64> elements, carr<double> D, carr<double> dN,
                              carr<double> w) {
    const i64 n_nodes = nodes.shape(0), ne = elements.shape(0);
    const int nn = static_cast<int>(elements.shape(1)), NQ = static_cast<int>(dN.shape(0)), nd = 3 * nn;
    check_tables(dN, w, D, nn);
    const i64* conn = elements.data();
    for (i64 k = 0; k < ne * nn; ++k)
        if (conn[k] < 0 || conn[k] >= n_nodes) throw py::value_error("element node id out of range");
    const double *Xn = nodes.data(), *Dp = D.data(), *dNp = dN.data(), *wp = w.data();

    py::gil_scoped_release release;
    NodeGraph graph = node_graph(conn, ne, nn, n_nodes);
    std::vector<std::vector<i64>> colours = colour_elements(conn, ne, nn, n_nodes);

    const i64 n_rows = 3 * n_nodes;
    std::vector<i64> indptr(n_rows + 1, 0);
    for (i64 n = 0; n < n_nodes; ++n) {
        const i64 len = 3 * (graph.ptr[n + 1] - graph.ptr[n]);
        for (int i = 0; i < 3; ++i) indptr[3 * n + i + 1] = indptr[3 * n + i] + len;
    }
    const i64 nnz = indptr[n_rows];
    std::vector<i32> indices(nnz);
    std::vector<double> data(nnz, 0.0);
#pragma omp parallel for schedule(static)
    for (i64 n = 0; n < n_nodes; ++n)
        for (int i = 0; i < 3; ++i) {
            i64 pos = indptr[3 * n + i];
            for (i64 k = graph.ptr[n]; k < graph.ptr[n + 1]; ++k)
                for (int j = 0; j < 3; ++j) indices[pos++] = 3 * graph.adj[k] + j;
        }

    std::atomic<i64> bad{-1};
    for (const auto& group : colours) {
        const i64 m = static_cast<i64>(group.size());
#pragma omp parallel
        {
            std::vector<double> Ke(nd * nd), G(nn * 3), DB(6 * nd), X(nn * 3);
            std::vector<i64> slot(nn * nn);
#pragma omp for schedule(static)
            for (i64 t = 0; t < m; ++t) {
                const i64 e = group[t];
                const i64* en = conn + e * nn;
                for (int a = 0; a < nn; ++a)
                    for (int j = 0; j < 3; ++j) X[a * 3 + j] = Xn[en[a] * 3 + j];
                if (!element_K(nn, NQ, X.data(), dNp, wp, Dp, Ke.data(), G.data(), DB.data())) {
                    bad.store(e);
                    continue;
                }
                for (int a = 0; a < nn; ++a) {
                    const i32* first = graph.adj.data() + graph.ptr[en[a]];
                    const i32* last = graph.adj.data() + graph.ptr[en[a] + 1];
                    for (int b = 0; b < nn; ++b)
                        slot[a * nn + b] = std::lower_bound(first, last, static_cast<i32>(en[b])) - first;
                }
                for (int a = 0; a < nn; ++a)
                    for (int i = 0; i < 3; ++i) {
                        double* row = data.data() + indptr[3 * en[a] + i];
                        const double* Krow = Ke.data() + (3 * a + i) * nd;
                        for (int b = 0; b < nn; ++b) {
                            double* blk = row + 3 * slot[a * nn + b];
                            blk[0] += Krow[3 * b + 0];
                            blk[1] += Krow[3 * b + 1];
                            blk[2] += Krow[3 * b + 2];
                        }
                    }
            }
        }
    }
    py::gil_scoped_acquire acquire;
    if (bad.load() >= 0)
        throw py::value_error("element(s) inverted or degenerate (det J <= 0), e.g. " + std::to_string(bad.load()));
    py::array_t<i64> p(indptr.size());
    std::copy(indptr.begin(), indptr.end(), p.mutable_data());
    py::array_t<i32> ix(indices.size());
    std::copy(indices.begin(), indices.end(), ix.mutable_data());
    py::array_t<double> dv(data.size());
    std::copy(data.begin(), data.end(), dv.mutable_data());
    return py::make_tuple(p, ix, dv, static_cast<int>(colours.size()));
}

// ---------------------------------------------------------------------------------------------
// CSR SpMV and deterministic reductions
// ---------------------------------------------------------------------------------------------
// Below this many rows (or entries) a parallel region costs more than it saves.
static constexpr i64 PAR_MIN = 20000;

template <class R>
static void spmv_raw(i64 n_rows, const i64* ptr, const i32* idx, const R* val, const R* x, R* y) {
#pragma omp parallel for schedule(static) if (n_rows > PAR_MIN / 8)
    for (i64 r = 0; r < n_rows; ++r) {
        R s = 0;
        for (i64 k = ptr[r]; k < ptr[r + 1]; ++k) s += val[k] * x[idx[k]];
        y[r] = s;
    }
}

template <class R>
static py::array_t<R> spmv(py::array_t<i64, py::array::c_style> indptr, py::array_t<i32, py::array::c_style> indices,
                           py::array_t<R, py::array::c_style> data, py::array_t<R, py::array::c_style> x) {
    const i64 n_rows = indptr.shape(0) - 1;
    py::array_t<R> y(n_rows);
    const i64* p = indptr.data();
    const i32* ix = indices.data();
    const R *v = data.data(), *xp = x.data();
    R* yp = y.mutable_data();
    py::gil_scoped_release release;
    spmv_raw<R>(n_rows, p, ix, v, xp, yp);
    return y;
}

static constexpr i64 DOT_BLOCK = 4096;

static double ddot(const double* a, const double* b, i64 n) {
    const i64 nb = (n + DOT_BLOCK - 1) / DOT_BLOCK;
    std::vector<double> part(nb);
#pragma omp parallel for schedule(static) if (n > PAR_MIN)
    for (i64 k = 0; k < nb; ++k) {
        const i64 lo = k * DOT_BLOCK, hi = std::min(n, lo + DOT_BLOCK);
        double s = 0.0;
        for (i64 i = lo; i < hi; ++i) s += a[i] * b[i];
        part[k] = s;
    }
    double s = 0.0;
    for (i64 k = 0; k < nb; ++k) s += part[k];
    return s;
}

// Jacobi-PCG: the M1 loop (gpufem.solver.pcg with x0 = 0), operation for operation.
// Returns (x, iterations, converged, residual history ||r|| / ||b||).
static py::tuple pcg_jacobi(py::array_t<i64, py::array::c_style> indptr, py::array_t<i32, py::array::c_style> indices,
                            py::array_t<double, py::array::c_style> data, carr<double> b_in, double tol, i64 maxiter) {
    const i64 n = indptr.shape(0) - 1;
    if (b_in.shape(0) != n) throw py::value_error("b has the wrong length");
    const i64* ptr = indptr.data();
    const i32* idx = indices.data();
    const double* val = data.data();
    const double* b = b_in.data();
    if (maxiter < 0) maxiter = 10 * n;

    py::array_t<double> x_out(n);
    double* x = x_out.mutable_data();
    std::vector<double> r(b, b + n), z(n), p(n), Ap(n), m_inv(n);
    std::vector<double> history;
    i64 iterations = 0;
    bool converged = false;
    {
        py::gil_scoped_release release;
#pragma omp parallel for schedule(static) if (n > PAR_MIN)
        for (i64 i = 0; i < n; ++i) {
            double d = 0.0;
            for (i64 k = ptr[i]; k < ptr[i + 1]; ++k)
                if (idx[k] == i) d += val[k];
            m_inv[i] = 1.0 / d;
            x[i] = 0.0;
        }
        const double b_norm = std::sqrt(ddot(b, b, n));
        if (b_norm == 0.0) {
            history.push_back(0.0);
            converged = true;
        } else {
            history.push_back(std::sqrt(ddot(r.data(), r.data(), n)) / b_norm);
            if (history.back() < tol) converged = true;
        }
        if (!converged) {
#pragma omp parallel for schedule(static) if (n > PAR_MIN)
            for (i64 i = 0; i < n; ++i) {
                z[i] = m_inv[i] * r[i];
                p[i] = z[i];
            }
            double rz = ddot(r.data(), z.data(), n);
            for (i64 k = 1; k <= maxiter; ++k) {
                spmv_raw<double>(n, ptr, idx, val, p.data(), Ap.data());
                const double alpha = rz / ddot(p.data(), Ap.data(), n);
#pragma omp parallel for schedule(static) if (n > PAR_MIN)
                for (i64 i = 0; i < n; ++i) {
                    x[i] += alpha * p[i];
                    r[i] -= alpha * Ap[i];
                }
                history.push_back(std::sqrt(ddot(r.data(), r.data(), n)) / b_norm);
                iterations = k;
                if (history.back() < tol) {
                    converged = true;
                    break;
                }
#pragma omp parallel for schedule(static) if (n > PAR_MIN)
                for (i64 i = 0; i < n; ++i) z[i] = m_inv[i] * r[i];
                const double rz_new = ddot(r.data(), z.data(), n);
                const double beta = rz_new / rz;
#pragma omp parallel for schedule(static) if (n > PAR_MIN)
                for (i64 i = 0; i < n; ++i) p[i] = z[i] + beta * p[i];
                rz = rz_new;
            }
        }
    }
    return py::make_tuple(x_out, iterations, converged, history);
}

// ---------------------------------------------------------------------------------------------
// M4: matrix-free elasticity operator for Q_P hexahedra, sum factorisation
// ---------------------------------------------------------------------------------------------
// Local node a = i + nd*(j + nd*k) (lexicographic, x fastest); quadrature point q = qx + nq*(qy + nq*qz).
// Per quadrature point the operator stores dxi_d/dx_j (9 values) and w*detJ (1 value).
template <int P, class R>
class MatrixFreeQ {
   public:
    static constexpr int nd = P + 1, nq = P + 1, nn = nd * nd * nd, NQ = nq * nq * nq;

    MatrixFreeQ(carr<i64> elements, i64 n_nodes, carr<double> dxi_dx, carr<double> wdetJ, carr<double> D,
                carr<double> B1, carr<double> D1)
        : ne_(elements.shape(0)), n_nodes_(n_nodes) {
        if (elements.ndim() != 2 || elements.shape(1) != nn) throw py::value_error("elements must be (ne, (P+1)^3)");
        if (dxi_dx.size() != ne_ * NQ * 9) throw py::value_error("dxi_dx must be (ne, (P+1)^3, 3, 3)");
        if (wdetJ.size() != ne_ * NQ) throw py::value_error("wdetJ must be (ne, (P+1)^3)");
        if (B1.size() != nq * nd || D1.size() != nq * nd) throw py::value_error("1-D tables must be (P+1, P+1)");
        conn_.assign(elements.data(), elements.data() + ne_ * nn);
        for (i64 k = 0; k < ne_ * nn; ++k)
            if (conn_[k] < 0 || conn_[k] >= n_nodes_) throw py::value_error("element node id out of range");
        geo_.resize(ne_ * NQ * 10);
        const double *g = dxi_dx.data(), *wd = wdetJ.data();
        for (i64 e = 0; e < ne_; ++e)
            for (int q = 0; q < NQ; ++q) {
                R* dst = geo_.data() + (e * NQ + q) * 10;
                for (int t = 0; t < 9; ++t) dst[t] = static_cast<R>(g[(e * NQ + q) * 9 + t]);
                dst[9] = static_cast<R>(wd[e * NQ + q]);
            }
        for (int t = 0; t < 36; ++t) D_[t] = static_cast<R>(D.data()[t]);
        for (int t = 0; t < nq * nd; ++t) {
            B_[t] = static_cast<R>(B1.data()[t]);
            Dr_[t] = static_cast<R>(D1.data()[t]);
        }
        colours_ = colour_elements(conn_.data(), ne_, nn, n_nodes_);
    }

    py::array_t<R> apply(py::array_t<R, py::array::c_style | py::array::forcecast> x) const {
        if (x.size() != 3 * n_nodes_) throw py::value_error("x must have 3 * n_nodes entries");
        py::array_t<R> y(3 * n_nodes_);
        const R* xp = x.data();
        R* yp = y.mutable_data();
        py::gil_scoped_release release;
        apply_raw(xp, yp);
        return y;
    }

    // One parallel region for the whole apply; the implicit barrier of each `omp for` separates
    // the colours (no two elements of a colour touch the same y entry).
    void apply_raw(const R* x, R* y) const {
        const i64 n = 3 * n_nodes_;
#pragma omp parallel if (ne_ > 64)
        {
#pragma omp for schedule(static)
            for (i64 i = 0; i < n; ++i) y[i] = 0;
            for (const auto& group : colours_) {
                const i64 m = static_cast<i64>(group.size());
#pragma omp for schedule(static)
                for (i64 t = 0; t < m; ++t) element(group[t], x, y);
            }
        }
    }

    i64 n_elements() const { return ne_; }
    i64 n_nodes() const { return n_nodes_; }
    int n_colours() const { return static_cast<int>(colours_.size()); }
    i64 nbytes() const {
        return static_cast<i64>(geo_.size() * sizeof(R) + conn_.size() * sizeof(i64));
    }

   private:
    void element(i64 e, const R* x, R* y) const {
        const i64* en = conn_.data() + e * nn;
        R u[3][nn];
        for (int a = 0; a < nn; ++a)
            for (int c = 0; c < 3; ++c) u[c][a] = x[3 * en[a] + c];

        // reference gradients H[c][d][q] by sum factorisation (x, then y, then z)
        R H[3][3][NQ];
        for (int c = 0; c < 3; ++c) {
            R UB[nd][nd][nq], UD[nd][nd][nq];  // [k][j][qx]
            for (int k = 0; k < nd; ++k)
                for (int j = 0; j < nd; ++j)
                    for (int qx = 0; qx < nq; ++qx) {
                        R sb = 0, sd = 0;
                        for (int i = 0; i < nd; ++i) {
                            const R v = u[c][i + nd * (j + nd * k)];
                            sb += B_[qx * nd + i] * v;
                            sd += Dr_[qx * nd + i] * v;
                        }
                        UB[k][j][qx] = sb;
                        UD[k][j][qx] = sd;
                    }
            R UBB[nd][nq][nq], UBD[nd][nq][nq], UDB[nd][nq][nq];  // [k][qy][qx]
            for (int k = 0; k < nd; ++k)
                for (int qy = 0; qy < nq; ++qy)
                    for (int qx = 0; qx < nq; ++qx) {
                        R bb = 0, bd = 0, db = 0;
                        for (int j = 0; j < nd; ++j) {
                            bb += B_[qy * nd + j] * UB[k][j][qx];
                            bd += Dr_[qy * nd + j] * UB[k][j][qx];
                            db += B_[qy * nd + j] * UD[k][j][qx];
                        }
                        UBB[k][qy][qx] = bb;
                        UBD[k][qy][qx] = bd;
                        UDB[k][qy][qx] = db;
                    }
            for (int qz = 0; qz < nq; ++qz)
                for (int qy = 0; qy < nq; ++qy)
                    for (int qx = 0; qx < nq; ++qx) {
                        R d0 = 0, d1 = 0, d2 = 0;
                        for (int k = 0; k < nd; ++k) {
                            d0 += B_[qz * nd + k] * UDB[k][qy][qx];
                            d1 += B_[qz * nd + k] * UBD[k][qy][qx];
                            d2 += Dr_[qz * nd + k] * UBB[k][qy][qx];
                        }
                        const int q = qx + nq * (qy + nq * qz);
                        H[c][0][q] = d0;
                        H[c][1][q] = d1;
                        H[c][2][q] = d2;
                    }
        }

        // quadrature-point physics: strain -> stress -> test-function weights Q[i][d][q]
        R Q[3][3][NQ];
        const R* geo = geo_.data() + e * NQ * 10;
        for (int q = 0; q < NQ; ++q) {
            const R* gq = geo + q * 10;  // gq[d*3 + j] = dxi_d / dx_j, gq[9] = w detJ
            R g[3][3];                   // g[c][j] = du_c / dx_j
            for (int c = 0; c < 3; ++c)
                for (int j = 0; j < 3; ++j)
                    g[c][j] = H[c][0][q] * gq[0 * 3 + j] + H[c][1][q] * gq[1 * 3 + j] + H[c][2][q] * gq[2 * 3 + j];
            const R eps[6] = {g[0][0], g[1][1], g[2][2], g[1][2] + g[2][1], g[0][2] + g[2][0], g[0][1] + g[1][0]};
            R sig[6];
            for (int m = 0; m < 6; ++m) {
                R s = 0;
                for (int k = 0; k < 6; ++k) s += D_[m * 6 + k] * eps[k];
                sig[m] = s * gq[9];
            }
            const R S[3][3] = {{sig[0], sig[5], sig[4]}, {sig[5], sig[1], sig[3]}, {sig[4], sig[3], sig[2]}};
            for (int i = 0; i < 3; ++i)
                for (int d = 0; d < 3; ++d)
                    Q[i][d][q] = S[i][0] * gq[d * 3 + 0] + S[i][1] * gq[d * 3 + 1] + S[i][2] * gq[d * 3 + 2];
        }

        // transposed sum factorisation (z, then y, then x) and scatter
        for (int c = 0; c < 3; ++c) {
            R Z0[nd][nq][nq], Z1[nd][nq][nq], Z2[nd][nq][nq];  // [k][qy][qx]
            for (int k = 0; k < nd; ++k)
                for (int qy = 0; qy < nq; ++qy)
                    for (int qx = 0; qx < nq; ++qx) {
                        R a0 = 0, a1 = 0, a2 = 0;
                        for (int qz = 0; qz < nq; ++qz) {
                            const int q = qx + nq * (qy + nq * qz);
                            a0 += B_[qz * nd + k] * Q[c][0][q];
                            a1 += B_[qz * nd + k] * Q[c][1][q];
                            a2 += Dr_[qz * nd + k] * Q[c][2][q];
                        }
                        Z0[k][qy][qx] = a0;
                        Z1[k][qy][qx] = a1;
                        Z2[k][qy][qx] = a2;
                    }
            R YD[nd][nd][nq], YB[nd][nd][nq];  // [k][j][qx]
            for (int k = 0; k < nd; ++k)
                for (int j = 0; j < nd; ++j)
                    for (int qx = 0; qx < nq; ++qx) {
                        R yd = 0, yb = 0;
                        for (int qy = 0; qy < nq; ++qy) {
                            yd += B_[qy * nd + j] * Z0[k][qy][qx];
                            yb += Dr_[qy * nd + j] * Z1[k][qy][qx] + B_[qy * nd + j] * Z2[k][qy][qx];
                        }
                        YD[k][j][qx] = yd;
                        YB[k][j][qx] = yb;
                    }
            for (int k = 0; k < nd; ++k)
                for (int j = 0; j < nd; ++j)
                    for (int i = 0; i < nd; ++i) {
                        R s = 0;
                        for (int qx = 0; qx < nq; ++qx) s += Dr_[qx * nd + i] * YD[k][j][qx] + B_[qx * nd + i] * YB[k][j][qx];
                        y[3 * en[i + nd * (j + nd * k)] + c] += s;
                    }
        }
    }

    i64 ne_, n_nodes_;
    std::vector<i64> conn_;
    std::vector<R> geo_;
    R D_[36];
    R B_[nq * nd];
    R Dr_[nq * nd];
    std::vector<std::vector<i64>> colours_;
};

template <int P, class R>
static void bind_matrix_free(py::module_& m, const char* name) {
    using Op = MatrixFreeQ<P, R>;
    py::class_<Op>(m, name)
        .def(py::init<carr<i64>, i64, carr<double>, carr<double>, carr<double>, carr<double>, carr<double>>(),
             py::arg("elements"), py::arg("n_nodes"), py::arg("dxi_dx"), py::arg("wdetJ"), py::arg("D"),
             py::arg("B1"), py::arg("D1"))
        .def("apply", &Op::apply, py::arg("x"))
        .def_property_readonly("n_elements", &Op::n_elements)
        .def_property_readonly("n_nodes", &Op::n_nodes)
        .def_property_readonly("n_colours", &Op::n_colours)
        .def_property_readonly("nbytes", &Op::nbytes);
}

// ---------------------------------------------------------------------------------------------
PYBIND11_MODULE(_core, m) {
    m.doc() = "gpufem C++ core: Hex8/Q2 stiffness, CSR assembly, SpMV, Jacobi-PCG (M2), matrix-free Q1/Q2 (M4)";
#ifdef _OPENMP
    m.attr("openmp") = true;
#else
    m.attr("openmp") = false;
#endif
    m.def("get_num_threads", &get_num_threads);
    m.def("set_num_threads", &set_num_threads, py::arg("n"));
    m.def("element_stiffness", &element_stiffness, py::arg("X"), py::arg("D"), py::arg("dN_ref"), py::arg("weights"));
    m.def("assemble_csr", &assemble_csr, py::arg("nodes"), py::arg("elements"), py::arg("D"), py::arg("dN_ref"),
          py::arg("weights"));
    m.def("spmv", &spmv<double>, py::arg("indptr"), py::arg("indices"), py::arg("data"), py::arg("x"));
    m.def("spmv", &spmv<float>, py::arg("indptr"), py::arg("indices"), py::arg("data"), py::arg("x"));
    m.def("pcg_jacobi", &pcg_jacobi, py::arg("indptr"), py::arg("indices"), py::arg("data"), py::arg("b"),
          py::arg("tol"), py::arg("maxiter"));
    m.def("colour_elements", [](carr<i64> elements, i64 n_nodes) {
        auto groups = colour_elements(elements.data(), elements.shape(0), static_cast<int>(elements.shape(1)), n_nodes);
        py::array_t<i32> c(elements.shape(0));
        for (std::size_t k = 0; k < groups.size(); ++k)
            for (i64 e : groups[k]) c.mutable_data()[e] = static_cast<i32>(k);
        return c;
    }, py::arg("elements"), py::arg("n_nodes"));
    bind_matrix_free<1, double>(m, "MatrixFreeQ1_f64");
    bind_matrix_free<1, float>(m, "MatrixFreeQ1_f32");
    bind_matrix_free<2, double>(m, "MatrixFreeQ2_f64");
    bind_matrix_free<2, float>(m, "MatrixFreeQ2_f32");
}
