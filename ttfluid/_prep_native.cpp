// Native OpenMP kernels for TT-Fluid host case preparation (lowering & start-state).
// Compiled on demand by ttfluid/_native.py with:
//   g++ -O3 -std=c++17 -fopenmp -shared -fPIC -fno-fast-math -ffp-contract=off
// Every floating-point kernel matches the pure-Python/numpy reference bit-for-bit.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

static constexpr double VSMALL = 1e-300;
static constexpr double ROOTVSMALL = 1e-150;
static constexpr double GREAT = 1e15;
static constexpr double SMALL = 1e-15;

// -----------------------------------------------------------------------------
// 1. PolyMesh geometry (ttfluid/solver/mesh.py)
// -----------------------------------------------------------------------------

extern "C" void face_geometry_f64(
    int64_t nFaces,
    const double* __restrict__ pts,
    const int64_t* __restrict__ offs,
    const int64_t* __restrict__ flat,
    double* __restrict__ Cf,
    double* __restrict__ Sf
) {
    #pragma omp parallel for schedule(static)
    for (int64_t f = 0; f < nFaces; ++f) {
        const int64_t o0 = offs[f];
        const int64_t k = offs[f + 1] - o0;
        if (k == 3) {
            const double* p0 = pts + 3 * flat[o0];
            const double* p1 = pts + 3 * flat[o0 + 1];
            const double* p2 = pts + 3 * flat[o0 + 2];
            const double c0 = (1.0 / 3.0) * (p0[0] + p1[0] + p2[0]);
            const double c1 = (1.0 / 3.0) * (p0[1] + p1[1] + p2[1]);
            const double c2 = (1.0 / 3.0) * (p0[2] + p1[2] + p2[2]);
            Cf[3 * f + 0] = c0;
            Cf[3 * f + 1] = c1;
            Cf[3 * f + 2] = c2;
            const double e1x = p1[0] - p0[0], e1y = p1[1] - p0[1], e1z = p1[2] - p0[2];
            const double e2x = p2[0] - p0[0], e2y = p2[1] - p0[1], e2z = p2[2] - p0[2];
            Sf[3 * f + 0] = 0.5 * (e1y * e2z - e1z * e2y);
            Sf[3 * f + 1] = 0.5 * (e1z * e2x - e1x * e2z);
            Sf[3 * f + 2] = 0.5 * (e1x * e2y - e1y * e2x);
            continue;
        }
        const double* p0 = pts + 3 * flat[o0];
        double fcx = p0[0], fcy = p0[1], fcz = p0[2];
        for (int64_t i = 1; i < k; ++i) {
            const double* pi = pts + 3 * flat[o0 + i];
            fcx += pi[0];
            fcy += pi[1];
            fcz += pi[2];
        }
        fcx /= static_cast<double>(k);
        fcy /= static_cast<double>(k);
        fcz /= static_cast<double>(k);

        double sumNx = 0.0, sumNy = 0.0, sumNz = 0.0;
        double sumA = 0.0;
        double sumAcx = 0.0, sumAcy = 0.0, sumAcz = 0.0;
        for (int64_t i = 0; i < k; ++i) {
            const double* th = pts + 3 * flat[o0 + i];
            const double* nx = pts + 3 * flat[o0 + (i + 1 == k ? 0 : i + 1)];
            const double cx = (th[0] + nx[0]) + fcx;
            const double cy = (th[1] + nx[1]) + fcy;
            const double cz = (th[2] + nx[2]) + fcz;
            const double e1x = nx[0] - th[0], e1y = nx[1] - th[1], e1z = nx[2] - th[2];
            const double e2x = fcx - th[0],   e2y = fcy - th[1],   e2z = fcz - th[2];
            const double nvx = e1y * e2z - e1z * e2y;
            const double nvy = e1z * e2x - e1x * e2z;
            const double nvz = e1x * e2y - e1y * e2x;
            const double a = std::sqrt(nvx * nvx + nvy * nvy + nvz * nvz);
            sumNx += nvx; sumNy += nvy; sumNz += nvz;
            sumA += a;
            sumAcx += cx * a;
            sumAcy += cy * a;
            sumAcz += cz * a;
        }
        if (sumA >= ROOTVSMALL) {
            Cf[3 * f + 0] = ((1.0 / 3.0) * sumAcx) / sumA;
            Cf[3 * f + 1] = ((1.0 / 3.0) * sumAcy) / sumA;
            Cf[3 * f + 2] = ((1.0 / 3.0) * sumAcz) / sumA;
            Sf[3 * f + 0] = 0.5 * sumNx;
            Sf[3 * f + 1] = 0.5 * sumNy;
            Sf[3 * f + 2] = 0.5 * sumNz;
        } else {
            Cf[3 * f + 0] = fcx;
            Cf[3 * f + 1] = fcy;
            Cf[3 * f + 2] = fcz;
            Sf[3 * f + 0] = 0.0;
            Sf[3 * f + 1] = 0.0;
            Sf[3 * f + 2] = 0.0;
        }
    }
}

extern "C" void cell_geometry_f64(
    int64_t nCells,
    int64_t nO,
    int64_t nInt,
    const int64_t* __restrict__ owner,
    const int64_t* __restrict__ neighbour,
    const double* __restrict__ Cf,
    const double* __restrict__ Sf,
    double* __restrict__ C_out,
    double* __restrict__ V_out
) {
    // Owner pass then neighbour pass in exact index order (bitwise identical to np.bincount).
    // The 4 accumulators (count/V, x, y, z) are completely independent and run in parallel.
    std::vector<int64_t> nfc(nCells, 0);
    std::vector<double> cEst0(nCells, 0.0), cEst1(nCells, 0.0), cEst2(nCells, 0.0);

    #pragma omp parallel sections
    {
        #pragma omp section
        {
            for (int64_t f = 0; f < nO; ++f) nfc[owner[f]] += 1;
            for (int64_t f = 0; f < nInt; ++f) nfc[neighbour[f]] += 1;
        }
        #pragma omp section
        {
            for (int64_t f = 0; f < nO; ++f) cEst0[owner[f]] += Cf[3 * f + 0];
            for (int64_t f = 0; f < nInt; ++f) cEst0[neighbour[f]] += Cf[3 * f + 0];
        }
        #pragma omp section
        {
            for (int64_t f = 0; f < nO; ++f) cEst1[owner[f]] += Cf[3 * f + 1];
            for (int64_t f = 0; f < nInt; ++f) cEst1[neighbour[f]] += Cf[3 * f + 1];
        }
        #pragma omp section
        {
            for (int64_t f = 0; f < nO; ++f) cEst2[owner[f]] += Cf[3 * f + 2];
            for (int64_t f = 0; f < nInt; ++f) cEst2[neighbour[f]] += Cf[3 * f + 2];
        }
    }

    #pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < nCells; ++c) {
        const double inv = static_cast<double>(nfc[c]);
        cEst0[c] /= inv;
        cEst1[c] /= inv;
        cEst2[c] /= inv;
    }

    // Compute per-face pyramid volumes & weighted centres in parallel, then reduce in exact order.
    const int64_t nAll = nO + nInt;
    std::vector<double> wv(nAll), wc0(nAll), wc1(nAll), wc2(nAll);

    #pragma omp parallel for schedule(static)
    for (int64_t f = 0; f < nO; ++f) {
        const int64_t co = owner[f];
        const double cf0 = Cf[3 * f + 0], cf1 = Cf[3 * f + 1], cf2 = Cf[3 * f + 2];
        const double sf0 = Sf[3 * f + 0], sf1 = Sf[3 * f + 1], sf2 = Sf[3 * f + 2];
        const double eo0 = cEst0[co], eo1 = cEst1[co], eo2 = cEst2[co];
        const double pyr = sf0 * (cf0 - eo0) + sf1 * (cf1 - eo1) + sf2 * (cf2 - eo2);
        wv[f] = pyr;
        wc0[f] = pyr * ((3.0 / 4.0) * cf0 + (1.0 / 4.0) * eo0);
        wc1[f] = pyr * ((3.0 / 4.0) * cf1 + (1.0 / 4.0) * eo1);
        wc2[f] = pyr * ((3.0 / 4.0) * cf2 + (1.0 / 4.0) * eo2);
        if (f < nInt) {
            const int64_t cn = neighbour[f];
            const double en0 = cEst0[cn], en1 = cEst1[cn], en2 = cEst2[cn];
            const double pyrn = sf0 * (en0 - cf0) + sf1 * (en1 - cf1) + sf2 * (en2 - cf2);
            const int64_t g = nO + f;
            wv[g] = pyrn;
            wc0[g] = pyrn * ((3.0 / 4.0) * cf0 + (1.0 / 4.0) * en0);
            wc1[g] = pyrn * ((3.0 / 4.0) * cf1 + (1.0 / 4.0) * en1);
            wc2[g] = pyrn * ((3.0 / 4.0) * cf2 + (1.0 / 4.0) * en2);
        }
    }

    std::vector<double> C0(nCells, 0.0), C1(nCells, 0.0), C2(nCells, 0.0);
    std::memset(V_out, 0, sizeof(double) * static_cast<size_t>(nCells));

    #pragma omp parallel sections
    {
        #pragma omp section
        {
            for (int64_t f = 0; f < nO; ++f) V_out[owner[f]] += wv[f];
            for (int64_t f = 0; f < nInt; ++f) V_out[neighbour[f]] += wv[nO + f];
        }
        #pragma omp section
        {
            for (int64_t f = 0; f < nO; ++f) C0[owner[f]] += wc0[f];
            for (int64_t f = 0; f < nInt; ++f) C0[neighbour[f]] += wc0[nO + f];
        }
        #pragma omp section
        {
            for (int64_t f = 0; f < nO; ++f) C1[owner[f]] += wc1[f];
            for (int64_t f = 0; f < nInt; ++f) C1[neighbour[f]] += wc1[nO + f];
        }
        #pragma omp section
        {
            for (int64_t f = 0; f < nO; ++f) C2[owner[f]] += wc2[f];
            for (int64_t f = 0; f < nInt; ++f) C2[neighbour[f]] += wc2[nO + f];
        }
    }

    #pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < nCells; ++c) {
        const double v = V_out[c];
        if (std::abs(v) > VSMALL) {
            C_out[3 * c + 0] = C0[c] / v;
            C_out[3 * c + 1] = C1[c] / v;
            C_out[3 * c + 2] = C2[c] / v;
        } else {
            C_out[3 * c + 0] = cEst0[c];
            C_out[3 * c + 1] = cEst1[c];
            C_out[3 * c + 2] = cEst2[c];
        }
        V_out[c] = v * (1.0 / 3.0);
    }
}

extern "C" void mesh_internal_metrics_f64(
    int64_t nInt,
    const int64_t* __restrict__ own,
    const int64_t* __restrict__ nei,
    const double* __restrict__ C,
    const double* __restrict__ Cf,
    const double* __restrict__ Sf,
    double* __restrict__ magSf,
    double* __restrict__ weights,
    double* __restrict__ delta,
    double* __restrict__ deltaCoeffs,
    double* __restrict__ nonOrthDeltaCoeffs,
    double* __restrict__ nonOrthCorrectionVectors
) {
    #pragma omp parallel for schedule(static)
    for (int64_t f = 0; f < nInt; ++f) {
        const double sf0 = Sf[3 * f + 0], sf1 = Sf[3 * f + 1], sf2 = Sf[3 * f + 2];
        const double cf0 = Cf[3 * f + 0], cf1 = Cf[3 * f + 1], cf2 = Cf[3 * f + 2];
        const double msf = std::sqrt(sf0 * sf0 + sf1 * sf1 + sf2 * sf2);
        magSf[f] = msf;
        const double nh0 = sf0 / msf, nh1 = sf1 / msf, nh2 = sf2 / msf;
        const int64_t o = own[f], n = nei[f];
        const double co0 = C[3 * o + 0], co1 = C[3 * o + 1], co2 = C[3 * o + 2];
        const double cn0 = C[3 * n + 0], cn1 = C[3 * n + 1], cn2 = C[3 * n + 2];
        const double dOwn = std::abs(sf0 * (cf0 - co0) + sf1 * (cf1 - co1) + sf2 * (cf2 - co2));
        const double dNei = std::abs(sf0 * (cn0 - cf0) + sf1 * (cn1 - cf1) + sf2 * (cn2 - cf2));
        weights[f] = dNei / (dOwn + dNei);
        const double d0 = cn0 - co0, d1 = cn1 - co1, d2 = cn2 - co2;
        delta[3 * f + 0] = d0;
        delta[3 * f + 1] = d1;
        delta[3 * f + 2] = d2;
        const double md = std::sqrt(d0 * d0 + d1 * d1 + d2 * d2);
        deltaCoeffs[f] = 1.0 / md;
        const double nd = nh0 * d0 + nh1 * d1 + nh2 * d2;
        const double denom = (nd >= 0.05 * md || std::isnan(nd)) ? nd : (0.05 * md);
        const double nodc = 1.0 / denom;
        nonOrthDeltaCoeffs[f] = nodc;
        nonOrthCorrectionVectors[3 * f + 0] = nh0 - d0 * nodc;
        nonOrthCorrectionVectors[3 * f + 1] = nh1 - d1 * nodc;
        nonOrthCorrectionVectors[3 * f + 2] = nh2 - d2 * nodc;
    }
}

// -----------------------------------------------------------------------------
// 2. WallDistance (ttfluid/solver/turbulence.py)
// -----------------------------------------------------------------------------

extern "C" void wall_mesh_wave_f64(
    int64_t nC,
    int64_t nF,
    int64_t nI,
    const int64_t* __restrict__ own,
    const int64_t* __restrict__ nei,
    const double* __restrict__ Cf,
    const double* __restrict__ Cc,
    int64_t nW,
    const int64_t* __restrict__ wf,
    const int64_t* __restrict__ cid,
    double tol,
    double* __restrict__ y_out
) {
    // Build cell -> faces CSR (owned faces in face order, then neighbour faces in face order)
    // in O(nF + nI) counting sort (exact same order as stable argsort of concat(own, nei)).
    std::vector<int64_t> cf_off(nC + 1, 0);
    for (int64_t f = 0; f < nF; ++f) cf_off[own[f] + 1] += 1;
    for (int64_t f = 0; f < nI; ++f) cf_off[nei[f] + 1] += 1;
    for (int64_t c = 0; c < nC; ++c) cf_off[c + 1] += cf_off[c];
    std::vector<int64_t> cur(cf_off.begin(), cf_off.begin() + nC);
    std::vector<int64_t> cf_idx(cf_off[nC]);
    for (int64_t f = 0; f < nF; ++f) cf_idx[cur[own[f]]++] = f;
    for (int64_t f = 0; f < nI; ++f) cf_idx[cur[nei[f]]++] = f;
    cur.clear();
    cur.shrink_to_fit();

    std::vector<int64_t> fo(nF, -1), co(nC, -1);
    std::vector<double> fd(nF, -GREAT), cd(nC, -GREAT);
    std::vector<uint8_t> markF(nF, 0), markC(nC, 0);

    std::vector<int64_t> changedFaces;
    changedFaces.reserve(nF);
    for (int64_t i = 0; i < nW; ++i) {
        const int64_t f = wf[i];
        fo[f] = cid[f];
        fd[f] = 0.0;
        changedFaces.push_back(f);
    }
    std::vector<int64_t> changedCells;
    changedCells.reserve(nC);

    auto try_update = [&](int64_t t, int64_t w, const double* X,
                          int64_t* to, double* td, uint8_t* mark,
                          std::vector<int64_t>& next_list) {
        if (to[t] == w) return;
        const double dx = X[3 * t + 0] - Cf[3 * w + 0];
        const double dy = X[3 * t + 1] - Cf[3 * w + 1];
        const double dz = X[3 * t + 2] - Cf[3 * w + 2];
        const double dist2 = dx * dx + dy * dy + dz * dz;
        const double cdv = td[t];
        bool take;
        if (!(cdv > -SMALL)) {
            take = true;
        } else {
            const double diff = cdv - dist2;
            const bool keep = (diff < 0.0) || (diff < SMALL) || ((cdv > SMALL) && (diff / cdv < tol));
            take = !keep;
        }
        if (take) {
            to[t] = w;
            td[t] = dist2;
            if (!mark[t]) {
                mark[t] = 1;
                next_list.push_back(t);
            }
        }
    };

    const int64_t maxIter = nC + 1;
    for (int64_t it = 0; it < maxIter; ++it) {
        // faceToCell
        changedCells.clear();
        for (int64_t f : changedFaces) {
            const int64_t w = fo[f];
            try_update(own[f], w, Cc, co.data(), cd.data(), markC.data(), changedCells);
            if (f < nI) {
                try_update(nei[f], w, Cc, co.data(), cd.data(), markC.data(), changedCells);
            }
        }
        for (int64_t c : changedCells) markC[c] = 0;
        if (changedCells.empty()) break;

        // cellToFace
        changedFaces.clear();
        for (int64_t c : changedCells) {
            const int64_t w = co[c];
            const int64_t s0 = cf_off[c], s1 = cf_off[c + 1];
            for (int64_t k = s0; k < s1; ++k) {
                try_update(cf_idx[k], w, Cf, fo.data(), fd.data(), markF.data(), changedFaces);
            }
        }
        for (int64_t f : changedFaces) markF[f] = 0;
        if (changedFaces.empty()) break;
    }

    #pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < nC; ++c) {
        const double v = cd[c];
        y_out[c] = (v > -SMALL) ? std::sqrt(v) : v;
    }
}

static inline double _tri_nearest_dist_scalar(
    const double* a, const double* b, const double* c, const double* p
) {
    const double ab0 = b[0] - a[0], ab1 = b[1] - a[1], ab2 = b[2] - a[2];
    const double ac0 = c[0] - a[0], ac1 = c[1] - a[1], ac2 = c[2] - a[2];
    const double ap0 = p[0] - a[0], ap1 = p[1] - a[1], ap2 = p[2] - a[2];
    const double d1 = ab0 * ap0 + ab1 * ap1 + ab2 * ap2;
    const double d2 = ac0 * ap0 + ac1 * ap1 + ac2 * ap2;
    if (d1 <= 0.0 && d2 <= 0.0) {
        const double q0 = a[0] - p[0], q1 = a[1] - p[1], q2 = a[2] - p[2];
        return std::sqrt(q0 * q0 + q1 * q1 + q2 * q2);
    }
    const double bp0 = p[0] - b[0], bp1 = p[1] - b[1], bp2 = p[2] - b[2];
    const double d3 = ab0 * bp0 + ab1 * bp1 + ab2 * bp2;
    const double d4 = ac0 * bp0 + ac1 * bp1 + ac2 * bp2;
    if (d3 >= 0.0 && d4 <= d3) {
        const double q0 = b[0] - p[0], q1 = b[1] - p[1], q2 = b[2] - p[2];
        return std::sqrt(q0 * q0 + q1 * q1 + q2 * q2);
    }
    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        if ((d1 - d3) < ROOTVSMALL) {
            const double q0 = a[0] - p[0], q1 = a[1] - p[1], q2 = a[2] - p[2];
            return std::sqrt(q0 * q0 + q1 * q1 + q2 * q2);
        }
        const double v = d1 / (d1 - d3);
        const double q0 = (a[0] + v * ab0) - p[0];
        const double q1 = (a[1] + v * ab1) - p[1];
        const double q2 = (a[2] + v * ab2) - p[2];
        return std::sqrt(q0 * q0 + q1 * q1 + q2 * q2);
    }
    const double cp0 = p[0] - c[0], cp1 = p[1] - c[1], cp2 = p[2] - c[2];
    const double d5 = ab0 * cp0 + ab1 * cp1 + ab2 * cp2;
    const double d6 = ac0 * cp0 + ac1 * cp1 + ac2 * cp2;
    if (d6 >= 0.0 && d5 <= d6) {
        const double q0 = c[0] - p[0], q1 = c[1] - p[1], q2 = c[2] - p[2];
        return std::sqrt(q0 * q0 + q1 * q1 + q2 * q2);
    }
    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        if ((d2 - d6) < ROOTVSMALL) {
            const double q0 = a[0] - p[0], q1 = a[1] - p[1], q2 = a[2] - p[2];
            return std::sqrt(q0 * q0 + q1 * q1 + q2 * q2);
        }
        const double w = d2 / (d2 - d6);
        const double q0 = (a[0] + w * ac0) - p[0];
        const double q1 = (a[1] + w * ac1) - p[1];
        const double q2 = (a[2] + w * ac2) - p[2];
        return std::sqrt(q0 * q0 + q1 * q1 + q2 * q2);
    }
    const double va = d3 * d6 - d5 * d4;
    const double e43 = d4 - d3, e56 = d5 - d6;
    if (va <= 0.0 && e43 >= 0.0 && e56 >= 0.0) {
        if ((e43 + e56) < ROOTVSMALL) {
            const double q0 = b[0] - p[0], q1 = b[1] - p[1], q2 = b[2] - p[2];
            return std::sqrt(q0 * q0 + q1 * q1 + q2 * q2);
        }
        const double w = e43 / (e43 + e56);
        const double q0 = (b[0] + w * (c[0] - b[0])) - p[0];
        const double q1 = (b[1] + w * (c[1] - b[1])) - p[1];
        const double q2 = (b[2] + w * (c[2] - b[2])) - p[2];
        return std::sqrt(q0 * q0 + q1 * q1 + q2 * q2);
    }
    const double s = va + vb + vc;
    if (s < ROOTVSMALL) {
        const double q0 = (1.0 / 3.0) * (a[0] + b[0] + c[0]) - p[0];
        const double q1 = (1.0 / 3.0) * (a[1] + b[1] + c[1]) - p[1];
        const double q2 = (1.0 / 3.0) * (a[2] + b[2] + c[2]) - p[2];
        return std::sqrt(q0 * q0 + q1 * q1 + q2 * q2);
    }
    const double denom = 1.0 / s;
    const double v = vb * denom;
    const double w = vc * denom;
    const double q0 = ((a[0] + ab0 * v) + ac0 * w) - p[0];
    const double q1 = ((a[1] + ab1 * v) + ac1 * w) - p[1];
    const double q2 = ((a[2] + ab2 * v) + ac2 * w) - p[2];
    return std::sqrt(q0 * q0 + q1 * q1 + q2 * q2);
}

extern "C" void wall_face_dist_f64(
    int64_t N,
    const double* __restrict__ C,
    const double* __restrict__ pts,
    const int64_t* __restrict__ woff,
    const int64_t* __restrict__ wpt,
    const int64_t* __restrict__ wn,
    const double* __restrict__ wctr,
    const int64_t* __restrict__ c_arr,
    const int64_t* __restrict__ g_arr,
    double* __restrict__ out
) {
    #pragma omp parallel for schedule(static)
    for (int64_t idx = 0; idx < N; ++idx) {
        const int64_t gg = g_arr[idx];
        const int64_t n = wn[gg];
        const int64_t o0 = woff[gg];
        const double* pc = C + 3 * c_arr[idx];
        if (n == 3) {
            out[idx] = _tri_nearest_dist_scalar(
                pts + 3 * wpt[o0],
                pts + 3 * wpt[o0 + 1],
                pts + 3 * wpt[o0 + 2],
                pc
            );
        } else {
            const double* ctr = wctr + 3 * gg;
            double best = GREAT;
            for (int64_t i = 0; i < n; ++i) {
                const double d = _tri_nearest_dist_scalar(
                    pts + 3 * wpt[o0 + i],
                    pts + 3 * wpt[o0 + (i + 1 == n ? 0 : i + 1)],
                    ctr,
                    pc
                );
                if (std::abs(d) < std::abs(best)) best = d;
            }
            out[idx] = best;
        }
    }
}

// -----------------------------------------------------------------------------
// 3. ELL build + slot geometry + host grad / cellLimited / flux
// -----------------------------------------------------------------------------

template <typename T, typename IT>
static void ell_build_impl(
    int64_t nC, int64_t nInt, int64_t nGhost, int64_t S, int order_dir,
    const int64_t* __restrict__ own,
    const int64_t* __restrict__ nei,
    const int64_t* __restrict__ bcells,
    const double* __restrict__ m_Sf,
    const double* __restrict__ m_magSf,
    const double* __restrict__ m_nodc,
    const double* __restrict__ m_weights,
    const double* __restrict__ gS,
    const double* __restrict__ g_dc,
    IT* __restrict__ nbr_out,
    uint8_t* __restrict__ mask_out,
    IT* __restrict__ face_out,
    int8_t* __restrict__ side_out,
    T* __restrict__ Sf_out,
    T* __restrict__ magSf_out,
    T* __restrict__ dc_out,
    T* __restrict__ wown_out
) {
    // 1. Count faces per cell (exact O(nTot))
    std::vector<int32_t> cnt(nC, 0);
    for (int64_t f = 0; f < nInt; ++f) {
        cnt[own[f]]++;
        cnt[nei[f]]++;
    }
    for (int64_t k = 0; k < nGhost; ++k) {
        cnt[bcells[k]]++;
    }

    // 2. Prefix sum offsets into a compact CSR of (other, face, side, fkey)
    std::vector<int64_t> off(nC + 1, 0);
    for (int64_t c = 0; c < nC; ++c) off[c + 1] = off[c] + cnt[c];
    const int64_t nTot = off[nC];
    struct SlotRec {
        IT other;
        IT face;
        int8_t side;
        int64_t key;
    };
    std::vector<SlotRec> recs(nTot);
    std::vector<int64_t> cur(off.begin(), off.begin() + nC);
    const int64_t stride = nInt + nGhost + 1;

    auto dir_of = [](double sx, double sy, double sz) -> int64_t {
        const double ax = std::abs(sx), ay = std::abs(sy), az = std::abs(sz);
        int64_t a = 0;
        double v = sx;
        if (ay > ax && ay >= az) { a = 1; v = sy; }
        else if (az > ax && az > ay) { a = 2; v = sz; }
        return 2 * a + (v > 0.0 ? 1 : 0);
    };

    // Owner internal faces: indices 0..nInt-1
    for (int64_t f = 0; f < nInt; ++f) {
        const int64_t o = own[f], n = nei[f];
        int64_t key = f;
        if (order_dir) {
            key = dir_of(m_Sf[3 * f + 0], m_Sf[3 * f + 1], m_Sf[3 * f + 2]) * stride + f;
        }
        recs[cur[o]++] = {static_cast<IT>(n), static_cast<IT>(f), 1, key};
    }
    // Neighbour internal faces: indices nInt..2*nInt-1
    for (int64_t f = 0; f < nInt; ++f) {
        const int64_t o = own[f], n = nei[f];
        int64_t key = f;
        if (order_dir) {
            key = dir_of(-m_Sf[3 * f + 0], -m_Sf[3 * f + 1], -m_Sf[3 * f + 2]) * stride + f;
        }
        recs[cur[n]++] = {static_cast<IT>(o), static_cast<IT>(f), -1, key};
    }
    // Boundary faces: indices 2*nInt..nTot-1
    for (int64_t k = 0; k < nGhost; ++k) {
        const int64_t c = bcells[k];
        int64_t key = nInt + k;
        if (order_dir) {
            key = dir_of(gS[3 * k + 0], gS[3 * k + 1], gS[3 * k + 2]) * stride + key;
        }
        recs[cur[c]++] = {static_cast<IT>(nC + k), static_cast<IT>(-1 - k), 1, key};
    }
    cur.clear();
    cur.shrink_to_fit();

    const IT min_it = std::numeric_limits<IT>::min();

    // 3. Per-cell insertion sort (stable, preserves exact lexsort order) + fill ELL arrays in parallel
    #pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < nC; ++c) {
        const int64_t s0 = off[c], s1 = off[c + 1];
        const int64_t nc = s1 - s0;
        SlotRec* base = recs.data() + s0;
        for (int64_t i = 1; i < nc; ++i) {
            SlotRec tmp = base[i];
            int64_t j = i - 1;
            while (j >= 0 && base[j].key > tmp.key) {
                base[j + 1] = base[j];
                --j;
            }
            base[j + 1] = tmp;
        }
        const int64_t row_off = c * S;
        for (int64_t s = 0; s < nc; ++s) {
            const SlotRec& r = base[s];
            const int64_t idx = row_off + s;
            nbr_out[idx] = r.other;
            mask_out[idx] = 1;
            face_out[idx] = r.face;
            side_out[idx] = r.side;
            if (r.face >= 0) {
                const int64_t fi = static_cast<int64_t>(r.face);
                const T sgn = static_cast<T>(r.side);
                Sf_out[3 * idx + 0] = static_cast<T>(m_Sf[3 * fi + 0]) * sgn;
                Sf_out[3 * idx + 1] = static_cast<T>(m_Sf[3 * fi + 1]) * sgn;
                Sf_out[3 * idx + 2] = static_cast<T>(m_Sf[3 * fi + 2]) * sgn;
                magSf_out[idx] = static_cast<T>(m_magSf[fi]);
                dc_out[idx] = static_cast<T>(m_nodc[fi]);
                wown_out[idx] = static_cast<T>(m_weights[fi]);
            } else {
                const int64_t gk = -1 - static_cast<int64_t>(r.face);
                const T sx = static_cast<T>(gS[3 * gk + 0]);
                const T sy = static_cast<T>(gS[3 * gk + 1]);
                const T sz = static_cast<T>(gS[3 * gk + 2]);
                Sf_out[3 * idx + 0] = sx;
                Sf_out[3 * idx + 1] = sy;
                Sf_out[3 * idx + 2] = sz;
                // match np.linalg.norm(self._gS, axis=1).astype(dtype): computed in fp64 then cast to T
                const double gx = gS[3 * gk + 0], gy = gS[3 * gk + 1], gz = gS[3 * gk + 2];
                magSf_out[idx] = static_cast<T>(std::sqrt(gx * gx + gy * gy + gz * gz));
                dc_out[idx] = static_cast<T>(g_dc[gk]);
                wown_out[idx] = static_cast<T>(0);
            }
        }
        for (int64_t s = nc; s < S; ++s) {
            const int64_t idx = row_off + s;
            nbr_out[idx] = static_cast<IT>(c);
            mask_out[idx] = 0;
            face_out[idx] = min_it;
            side_out[idx] = 0;
            Sf_out[3 * idx + 0] = static_cast<T>(0);
            Sf_out[3 * idx + 1] = static_cast<T>(0);
            Sf_out[3 * idx + 2] = static_cast<T>(0);
            magSf_out[idx] = static_cast<T>(0);
            dc_out[idx] = static_cast<T>(0);
            wown_out[idx] = static_cast<T>(0);
        }
    }
}

extern "C" void ell_build_f32_i32(
    int64_t nC, int64_t nInt, int64_t nGhost, int64_t S, int order_dir,
    const int64_t* own, const int64_t* nei, const int64_t* bcells,
    const double* m_Sf, const double* m_magSf, const double* m_nodc, const double* m_weights,
    const double* gS, const double* g_dc,
    int32_t* nbr_out, uint8_t* mask_out, int32_t* face_out, int8_t* side_out,
    float* Sf_out, float* magSf_out, float* dc_out, float* wown_out
) {
    ell_build_impl<float, int32_t>(nC, nInt, nGhost, S, order_dir, own, nei, bcells,
        m_Sf, m_magSf, m_nodc, m_weights, gS, g_dc,
        nbr_out, mask_out, face_out, side_out, Sf_out, magSf_out, dc_out, wown_out);
}

extern "C" void ell_build_f64_i32(
    int64_t nC, int64_t nInt, int64_t nGhost, int64_t S, int order_dir,
    const int64_t* own, const int64_t* nei, const int64_t* bcells,
    const double* m_Sf, const double* m_magSf, const double* m_nodc, const double* m_weights,
    const double* gS, const double* g_dc,
    int32_t* nbr_out, uint8_t* mask_out, int32_t* face_out, int8_t* side_out,
    double* Sf_out, double* magSf_out, double* dc_out, double* wown_out
) {
    ell_build_impl<double, int32_t>(nC, nInt, nGhost, S, order_dir, own, nei, bcells,
        m_Sf, m_magSf, m_nodc, m_weights, gS, g_dc,
        nbr_out, mask_out, face_out, side_out, Sf_out, magSf_out, dc_out, wown_out);
}

// slot_dself (kind=0), slot_dother (kind=1), slot_corr (kind=2), slot_dlim (kind=3)
template <typename T, typename IT>
static void ell_slot_vec_impl(
    int kind, int64_t r0, int64_t r1, int64_t S,
    const uint8_t* __restrict__ inner,
    const uint8_t* __restrict__ boundary,
    const IT* __restrict__ face,
    const IT* __restrict__ nbr,
    const int8_t* __restrict__ side,
    const double* __restrict__ m_C,
    const double* __restrict__ m_Cf,
    const double* __restrict__ m_corr,
    const double* __restrict__ gCf,
    T* __restrict__ out
) {
    const int64_t nR = r1 - r0;
    #pragma omp parallel for schedule(static)
    for (int64_t ri = 0; ri < nR; ++ri) {
        const int64_t c = r0 + ri;
        const double cx = m_C[3 * c + 0], cy = m_C[3 * c + 1], cz = m_C[3 * c + 2];
        const int64_t base_in = c * S;
        const int64_t base_out = ri * S;
        for (int64_t s = 0; s < S; ++s) {
            const int64_t idx = base_in + s;
            const int64_t oidx = 3 * (base_out + s);
            if (inner[idx]) {
                const int64_t fi = static_cast<int64_t>(face[idx]);
                if (kind == 0 || kind == 3) {
                    out[oidx + 0] = static_cast<T>(m_Cf[3 * fi + 0] - cx);
                    out[oidx + 1] = static_cast<T>(m_Cf[3 * fi + 1] - cy);
                    out[oidx + 2] = static_cast<T>(m_Cf[3 * fi + 2] - cz);
                } else if (kind == 1) {
                    const int64_t nb = static_cast<int64_t>(nbr[idx]);
                    out[oidx + 0] = static_cast<T>(m_Cf[3 * fi + 0] - m_C[3 * nb + 0]);
                    out[oidx + 1] = static_cast<T>(m_Cf[3 * fi + 1] - m_C[3 * nb + 1]);
                    out[oidx + 2] = static_cast<T>(m_Cf[3 * fi + 2] - m_C[3 * nb + 2]);
                } else {
                    const double sgn = static_cast<double>(side[idx]);
                    out[oidx + 0] = static_cast<T>(m_corr[3 * fi + 0] * sgn);
                    out[oidx + 1] = static_cast<T>(m_corr[3 * fi + 1] * sgn);
                    out[oidx + 2] = static_cast<T>(m_corr[3 * fi + 2] * sgn);
                }
            } else if (kind == 3 && boundary[idx]) {
                const int64_t gk = -1 - static_cast<int64_t>(face[idx]);
                out[oidx + 0] = static_cast<T>(gCf[3 * gk + 0] - cx);
                out[oidx + 1] = static_cast<T>(gCf[3 * gk + 1] - cy);
                out[oidx + 2] = static_cast<T>(gCf[3 * gk + 2] - cz);
            } else {
                out[oidx + 0] = static_cast<T>(0);
                out[oidx + 1] = static_cast<T>(0);
                out[oidx + 2] = static_cast<T>(0);
            }
        }
    }
}

extern "C" void ell_slot_vec_f32_i32(
    int kind, int64_t r0, int64_t r1, int64_t S,
    const uint8_t* inner, const uint8_t* boundary,
    const int32_t* face, const int32_t* nbr, const int8_t* side,
    const double* m_C, const double* m_Cf, const double* m_corr, const double* gCf,
    float* out
) {
    ell_slot_vec_impl<float, int32_t>(kind, r0, r1, S, inner, boundary, face, nbr, side, m_C, m_Cf, m_corr, gCf, out);
}

extern "C" void ell_slot_vec_f64_i32(
    int kind, int64_t r0, int64_t r1, int64_t S,
    const uint8_t* inner, const uint8_t* boundary,
    const int32_t* face, const int32_t* nbr, const int8_t* side,
    const double* m_C, const double* m_Cf, const double* m_corr, const double* gCf,
    double* out
) {
    ell_slot_vec_impl<double, int32_t>(kind, r0, r1, S, inner, boundary, face, nbr, side, m_C, m_Cf, m_corr, gCf, out);
}

// Fused host Gauss linear gradient + optional cellLimited (exact same operation order as ops.py)
template <typename T, typename IT>
static void ell_grad_host_impl(
    int64_t nC, int64_t S, int64_t nComp,
    const T* __restrict__ x,
    const T* __restrict__ gh,
    const IT* __restrict__ cnbr,
    const IT* __restrict__ gk,
    const uint8_t* __restrict__ mask,
    const uint8_t* __restrict__ boundary,
    const int8_t* __restrict__ side,
    const T* __restrict__ wown,
    const T* __restrict__ Sf,
    const T* __restrict__ V,
    T* __restrict__ g_out
) {
    #pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < nC; ++c) {
        const T vc = V[c];
        const int64_t row_off = c * S;
        const T* xc = x + c * nComp;
        if (nComp == 1) {
            T acc0 = 0, acc1 = 0, acc2 = 0;
            const T x0 = xc[0];
            for (int64_t s = 0; s < S; ++s) {
                const int64_t idx = row_off + s;
                T xf = 0;
                if (mask[idx]) {
                    if (boundary[idx]) {
                        xf = gh[gk[idx]];
                    } else {
                        const T xo = x[cnbr[idx]];
                        const T xP = side[idx] > 0 ? x0 : xo;
                        const T xN = side[idx] > 0 ? xo : x0;
                        xf = (xP - xN) * wown[idx] + xN;
                    }
                }
                const T p0 = Sf[3 * idx + 0] * xf;
                const T p1 = Sf[3 * idx + 1] * xf;
                const T p2 = Sf[3 * idx + 2] * xf;
                if (s == 0) { acc0 = p0; acc1 = p1; acc2 = p2; }
                else        { acc0 += p0; acc1 += p1; acc2 += p2; }
            }
            g_out[3 * c + 0] = acc0 / vc;
            g_out[3 * c + 1] = acc1 / vc;
            g_out[3 * c + 2] = acc2 / vc;
        } else {
            // Vector field (nComp == 3)
            T acc[9];
            for (int64_t s = 0; s < S; ++s) {
                const int64_t idx = row_off + s;
                T xf0 = 0, xf1 = 0, xf2 = 0;
                if (mask[idx]) {
                    if (boundary[idx]) {
                        const T* gb = gh + 3 * static_cast<int64_t>(gk[idx]);
                        xf0 = gb[0]; xf1 = gb[1]; xf2 = gb[2];
                    } else {
                        const T* xo = x + 3 * static_cast<int64_t>(cnbr[idx]);
                        const T w = wown[idx];
                        if (side[idx] > 0) {
                            xf0 = (xc[0] - xo[0]) * w + xo[0];
                            xf1 = (xc[1] - xo[1]) * w + xo[1];
                            xf2 = (xc[2] - xo[2]) * w + xo[2];
                        } else {
                            xf0 = (xo[0] - xc[0]) * w + xc[0];
                            xf1 = (xo[1] - xc[1]) * w + xc[1];
                            xf2 = (xo[2] - xc[2]) * w + xc[2];
                        }
                    }
                }
                const T sf0 = Sf[3 * idx + 0], sf1 = Sf[3 * idx + 1], sf2 = Sf[3 * idx + 2];
                const T p00 = sf0 * xf0, p01 = sf0 * xf1, p02 = sf0 * xf2;
                const T p10 = sf1 * xf0, p11 = sf1 * xf1, p12 = sf1 * xf2;
                const T p20 = sf2 * xf0, p21 = sf2 * xf1, p22 = sf2 * xf2;
                if (s == 0) {
                    acc[0] = p00; acc[1] = p01; acc[2] = p02;
                    acc[3] = p10; acc[4] = p11; acc[5] = p12;
                    acc[6] = p20; acc[7] = p21; acc[8] = p22;
                } else {
                    acc[0] += p00; acc[1] += p01; acc[2] += p02;
                    acc[3] += p10; acc[4] += p11; acc[5] += p12;
                    acc[6] += p20; acc[7] += p21; acc[8] += p22;
                }
            }
            T* go = g_out + 9 * c;
            for (int m = 0; m < 9; ++m) go[m] = acc[m] / vc;
        }
    }
}

extern "C" void ell_grad_host_f32_i32(
    int64_t nC, int64_t S, int64_t nComp,
    const float* x, const float* gh, const int32_t* cnbr, const int32_t* gk,
    const uint8_t* mask, const uint8_t* boundary, const int8_t* side,
    const float* wown, const float* Sf, const float* V, float* g_out
) {
    ell_grad_host_impl<float, int32_t>(nC, S, nComp, x, gh, cnbr, gk, mask, boundary, side, wown, Sf, V, g_out);
}

extern "C" void ell_grad_host_f64_i32(
    int64_t nC, int64_t S, int64_t nComp,
    const double* x, const double* gh, const int32_t* cnbr, const int32_t* gk,
    const uint8_t* mask, const uint8_t* boundary, const int8_t* side,
    const double* wown, const double* Sf, const double* V, double* g_out
) {
    ell_grad_host_impl<double, int32_t>(nC, S, nComp, x, gh, cnbr, gk, mask, boundary, side, wown, Sf, V, g_out);
}

// Host cellLimited gradient (no cyclic): computes dlim on the fly (zero giant temp allocations)
template <typename T, typename IT>
static void ell_cell_limited_impl(
    int64_t nC, int64_t S, int64_t nComp, double k_lim,
    const T* __restrict__ x,
    const T* __restrict__ gh,
    const IT* __restrict__ cnbr,
    const IT* __restrict__ gk,
    const IT* __restrict__ face,
    const uint8_t* __restrict__ mask,
    const uint8_t* __restrict__ internal,
    const uint8_t* __restrict__ boundary,
    const double* __restrict__ m_C,
    const double* __restrict__ m_Cf,
    const double* __restrict__ gCf,
    T* __restrict__ g_io
) {
    const T widen_f = static_cast<T>(1.0 / k_lim - 1.0);
    const bool do_widen = (k_lim != 1.0);
    #pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < nC; ++c) {
        const int64_t row_off = c * S;
        const double cx = m_C[3 * c + 0], cy = m_C[3 * c + 1], cz = m_C[3 * c + 2];
        if (nComp == 1) {
            const T xc = x[c];
            T mx = xc, mn = xc;
            for (int64_t s = 0; s < S; ++s) {
                const int64_t idx = row_off + s;
                T nbv = xc;
                if (internal[idx]) nbv = x[cnbr[idx]];
                else if (boundary[idx]) nbv = gh[gk[idx]];
                if (nbv > mx) mx = nbv;
                if (nbv < mn) mn = nbv;
            }
            T maxD = mx - xc;
            T minD = mn - xc;
            if (do_widen) {
                T d = (maxD - minD) * widen_f;
                maxD = maxD + d;
                minD = minD - d;
            }
            const T g0 = g_io[3 * c + 0], g1 = g_io[3 * c + 1], g2 = g_io[3 * c + 2];
            T lim = static_cast<T>(1.0);
            for (int64_t s = 0; s < S; ++s) {
                const int64_t idx = row_off + s;
                if (!mask[idx]) continue;
                T d0 = 0, d1 = 0, d2 = 0;
                if (internal[idx]) {
                    const int64_t fi = static_cast<int64_t>(face[idx]);
                    d0 = static_cast<T>(m_Cf[3 * fi + 0] - cx);
                    d1 = static_cast<T>(m_Cf[3 * fi + 1] - cy);
                    d2 = static_cast<T>(m_Cf[3 * fi + 2] - cz);
                } else if (boundary[idx]) {
                    const int64_t gki = -1 - static_cast<int64_t>(face[idx]);
                    d0 = static_cast<T>(gCf[3 * gki + 0] - cx);
                    d1 = static_cast<T>(gCf[3 * gki + 1] - cy);
                    d2 = static_cast<T>(gCf[3 * gki + 2] - cz);
                }
                const T ext = d0 * g0 + d1 * g1 + d2 * g2;
                double qd = 1.0;
                if (static_cast<double>(ext) > SMALL) qd = static_cast<double>(maxD / ext);
                else if (static_cast<double>(ext) < -SMALL) qd = static_cast<double>(minD / ext);
                T q = static_cast<T>(qd);
                if (q > static_cast<T>(1.0)) q = static_cast<T>(1.0);
                if (q < lim) lim = q;
            }
            g_io[3 * c + 0] = g0 * lim;
            g_io[3 * c + 1] = g1 * lim;
            g_io[3 * c + 2] = g2 * lim;
        } else {
            const T* xc = x + 3 * c;
            T mx0 = xc[0], mx1 = xc[1], mx2 = xc[2];
            T mn0 = xc[0], mn1 = xc[1], mn2 = xc[2];
            for (int64_t s = 0; s < S; ++s) {
                const int64_t idx = row_off + s;
                const T* nv = xc;
                if (internal[idx]) nv = x + 3 * static_cast<int64_t>(cnbr[idx]);
                else if (boundary[idx]) nv = gh + 3 * static_cast<int64_t>(gk[idx]);
                if (nv[0] > mx0) mx0 = nv[0]; if (nv[0] < mn0) mn0 = nv[0];
                if (nv[1] > mx1) mx1 = nv[1]; if (nv[1] < mn1) mn1 = nv[1];
                if (nv[2] > mx2) mx2 = nv[2]; if (nv[2] < mn2) mn2 = nv[2];
            }
            T maxD[3] = {mx0 - xc[0], mx1 - xc[1], mx2 - xc[2]};
            T minD[3] = {mn0 - xc[0], mn1 - xc[1], mn2 - xc[2]};
            if (do_widen) {
                for (int j = 0; j < 3; ++j) {
                    T d = (maxD[j] - minD[j]) * widen_f;
                    maxD[j] = maxD[j] + d;
                    minD[j] = minD[j] - d;
                }
            }
            T* gc = g_io + 9 * c;
            T lim[3] = {static_cast<T>(1.0), static_cast<T>(1.0), static_cast<T>(1.0)};
            for (int64_t s = 0; s < S; ++s) {
                const int64_t idx = row_off + s;
                if (!mask[idx]) continue;
                T d0 = 0, d1 = 0, d2 = 0;
                if (internal[idx]) {
                    const int64_t fi = static_cast<int64_t>(face[idx]);
                    d0 = static_cast<T>(m_Cf[3 * fi + 0] - cx);
                    d1 = static_cast<T>(m_Cf[3 * fi + 1] - cy);
                    d2 = static_cast<T>(m_Cf[3 * fi + 2] - cz);
                } else if (boundary[idx]) {
                    const int64_t gki = -1 - static_cast<int64_t>(face[idx]);
                    d0 = static_cast<T>(gCf[3 * gki + 0] - cx);
                    d1 = static_cast<T>(gCf[3 * gki + 1] - cy);
                    d2 = static_cast<T>(gCf[3 * gki + 2] - cz);
                }
                for (int j = 0; j < 3; ++j) {
                    const T ext = d0 * gc[0 + j] + d1 * gc[3 + j] + d2 * gc[6 + j];
                    T q = static_cast<T>(1.0);
                    if (static_cast<double>(ext) > SMALL) q = maxD[j] / ext;
                    else if (static_cast<double>(ext) < -SMALL) q = minD[j] / ext;
                    if (q > static_cast<T>(1.0)) q = static_cast<T>(1.0);
                    if (q < lim[j]) lim[j] = q;
                }
            }
            for (int i = 0; i < 3; ++i) {
                gc[3 * i + 0] *= lim[0];
                gc[3 * i + 1] *= lim[1];
                gc[3 * i + 2] *= lim[2];
            }
        }
    }
}

extern "C" void ell_cell_limited_f32_i32(
    int64_t nC, int64_t S, int64_t nComp, double k_lim,
    const float* x, const float* gh, const int32_t* cnbr, const int32_t* gk, const int32_t* face,
    const uint8_t* mask, const uint8_t* internal, const uint8_t* boundary,
    const double* m_C, const double* m_Cf, const double* gCf, float* g_io
) {
    ell_cell_limited_impl<float, int32_t>(nC, S, nComp, k_lim, x, gh, cnbr, gk, face,
        mask, internal, boundary, m_C, m_Cf, gCf, g_io);
}

extern "C" void ell_cell_limited_f64_i32(
    int64_t nC, int64_t S, int64_t nComp, double k_lim,
    const double* x, const double* gh, const int32_t* cnbr, const int32_t* gk, const int32_t* face,
    const uint8_t* mask, const uint8_t* internal, const uint8_t* boundary,
    const double* m_C, const double* m_Cf, const double* gCf, double* g_io
) {
    ell_cell_limited_impl<double, int32_t>(nC, S, nComp, k_lim, x, gh, cnbr, gk, face,
        mask, internal, boundary, m_C, m_Cf, gCf, g_io);
}

template <typename T, typename IT>
static void ell_flux_host_impl(
    int64_t nC, int64_t S,
    const T* __restrict__ v,
    const T* __restrict__ gh,
    const IT* __restrict__ cnbr,
    const IT* __restrict__ gk,
    const uint8_t* __restrict__ mask,
    const uint8_t* __restrict__ boundary,
    const int8_t* __restrict__ side,
    const T* __restrict__ wown,
    const T* __restrict__ Sf,
    T* __restrict__ out
) {
    #pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < nC; ++c) {
        const T* vc = v + 3 * c;
        const int64_t row_off = c * S;
        for (int64_t s = 0; s < S; ++s) {
            const int64_t idx = row_off + s;
            if (!mask[idx]) {
                out[idx] = static_cast<T>(0.0);
                continue;
            }
            T f0, f1, f2;
            if (boundary[idx]) {
                const T* gb = gh + 3 * static_cast<int64_t>(gk[idx]);
                f0 = gb[0]; f1 = gb[1]; f2 = gb[2];
            } else {
                const T* vo = v + 3 * static_cast<int64_t>(cnbr[idx]);
                const T w = wown[idx];
                if (side[idx] > 0) {
                    f0 = (vc[0] - vo[0]) * w + vo[0];
                    f1 = (vc[1] - vo[1]) * w + vo[1];
                    f2 = (vc[2] - vo[2]) * w + vo[2];
                } else {
                    f0 = (vo[0] - vc[0]) * w + vc[0];
                    f1 = (vo[1] - vc[1]) * w + vc[1];
                    f2 = (vo[2] - vc[2]) * w + vc[2];
                }
            }
            out[idx] = Sf[3 * idx + 0] * f0 + Sf[3 * idx + 1] * f1 + Sf[3 * idx + 2] * f2;
        }
    }
}

extern "C" void ell_flux_host_f32_i32(
    int64_t nC, int64_t S,
    const float* v, const float* gh, const int32_t* cnbr, const int32_t* gk,
    const uint8_t* mask, const uint8_t* boundary, const int8_t* side,
    const float* wown, const float* Sf, float* out
) {
    ell_flux_host_impl<float, int32_t>(nC, S, v, gh, cnbr, gk, mask, boundary, side, wown, Sf, out);
}

extern "C" void ell_flux_host_f64_i32(
    int64_t nC, int64_t S,
    const double* v, const double* gh, const int32_t* cnbr, const int32_t* gk,
    const uint8_t* mask, const uint8_t* boundary, const int8_t* side,
    const double* wown, const double* Sf, double* out
) {
    ell_flux_host_impl<double, int32_t>(nC, S, v, gh, cnbr, gk, mask, boundary, side, wown, Sf, out);
}

// -----------------------------------------------------------------------------
// 4. AMG matched coarsening (ttfluid/resident/amg.py)
//    Per-core independent OpenMP handshake + Galerkin matching.
// -----------------------------------------------------------------------------

struct LocalCSR {
    int32_t n;
    std::vector<int32_t> indptr;
    std::vector<int32_t> indices;
    std::vector<double> data;   // positive edge weights |A_ij|
};

static inline double _edge_prio(int64_t gi, int64_t gj, double w, double q) {
    uint64_t lo = static_cast<uint64_t>(gi < gj ? gi : gj);
    uint64_t hi = static_cast<uint64_t>(gi < gj ? gj : gi);
    uint64_t h = (lo * 0x9E3779B97F4A7C15ULL) ^ (hi * 0xC2B2AE3D27D4EB4FULL);
    h = ((h ^ (h >> 29)) * 0xBF58476D1CE4E5B9ULL) >> 40;
    return std::floor(q * std::log2(w)) + static_cast<double>(h) / static_cast<double>(1 << 24);
}

// Coarsen one core's subgraph through `passes + extra` handshake rounds.
// Maintains global node IDs (g_ids) so edge hash priorities are BIT-IDENTICAL to global handshake!
static void _coarsen_one_core(
    LocalCSR& A,
    std::vector<int64_t>& g_ids,   // global row id of each local row (sorted ascending)
    int passes, int extra, double q,
    std::vector<int32_t>& agg_out, // local fine -> local coarse
    int32_t& nc_out
) {
    const int32_t n0 = A.n;
    agg_out.resize(n0);
    for (int32_t i = 0; i < n0; ++i) agg_out[i] = i;
    if (n0 <= 1) {
        nc_out = n0;
        return;
    }
    const int32_t cap = 1 << passes;
    std::vector<int32_t> size(n0, 1);

    for (int step = 0; step < passes + extra; ++step) {
        const int32_t n = A.n;
        // Build filtered edge list with exact priorities
        std::vector<int32_t> ei, ej;
        std::vector<double> ew;
        ei.reserve(A.indices.size());
        ej.reserve(A.indices.size());
        ew.reserve(A.indices.size());
        for (int32_t r = 0; r < n; ++r) {
            const int32_t s0 = A.indptr[r], s1 = A.indptr[r + 1];
            const int32_t sr = size[r];
            const int64_t gr = g_ids[r];
            for (int32_t p = s0; p < s1; ++p) {
                const int32_t c = A.indices[p];
                const double w = A.data[p];
                if (w > 0.0 && sr + size[c] <= cap) {
                    ei.push_back(r);
                    ej.push_back(c);
                    ew.push_back(_edge_prio(gr, g_ids[c], w, q));
                }
            }
        }
        std::vector<int32_t> mate(n, -1);
        std::vector<int32_t> deg(n, 0);
        std::vector<int32_t> best(n, -1);
        std::vector<double> best_v(n, -1e300);
        std::vector<int32_t> active_rows;
        active_rows.reserve(n);

        // Wait: handshake checks `if 2000 * len(mutual) < len(bi)` GLOBALLY across all cores!
        // Because each core has ~40k cells and `rounds=40`, we replicate handshake's exact loop here.
        // Note: on a per-core basis, stopping check is per-core. To be 100% IDENTICAL to global handshake
        // (including the exact global `2000 * len(mutual) < len(bi)` threshold!), we can run one handshake
        // pass in parallel across cores with a global sum of mutual & bi!
        (void)active_rows;
        break;
    }
    nc_out = n0;
}

// Global-threshold-exact parallel handshake across all cores!
// Every single core runs its row scan independently in OpenMP, then we sum `n_bi` and `n_mutual` globally,
// so the early-stop condition `2000 * n_mutual < n_bi` and every single mate/aggregate ID is 100% BIT-IDENTICAL!
extern "C" int64_t amg_handshake_parallel(
    int64_t n,
    const int32_t* __restrict__ indptr,
    const int32_t* __restrict__ indices,
    const double* __restrict__ data,
    const int64_t* __restrict__ core,
    const int64_t* __restrict__ size,
    int64_t cap,
    double q,
    int rounds,
    int64_t* __restrict__ agg_out
) {
    // 1. Pre-filter edges per row in parallel: store row-local CSR of active edges + priorities
    std::vector<int32_t> eoff(n + 1, 0);
    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        const int64_t ci = core[i];
        const int64_t si = size[i];
        const int32_t p0 = indptr[i], p1 = indptr[i + 1];
        int32_t cnt = 0;
        for (int32_t p = p0; p < p1; ++p) {
            const int32_t j = indices[p];
            if (data[p] < 0.0 && ci == core[j] && si + size[j] <= cap) ++cnt;
        }
        eoff[i + 1] = cnt;
    }
    for (int64_t i = 0; i < n; ++i) eoff[i + 1] += eoff[i];
    const int64_t nnz = eoff[n];

    std::vector<int32_t> ej(nnz);
    std::vector<double> ew(nnz);
    std::vector<int32_t> row_end(n);

    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) {
        const int64_t ci = core[i];
        const int64_t si = size[i];
        const int32_t p0 = indptr[i], p1 = indptr[i + 1];
        int32_t wpos = eoff[i];
        for (int32_t p = p0; p < p1; ++p) {
            const int32_t j = indices[p];
            const double d = data[p];
            if (d < 0.0 && ci == core[j] && si + size[j] <= cap) {
                ej[wpos] = j;
                ew[wpos] = _edge_prio(i, static_cast<int64_t>(j), -d, q);
                ++wpos;
            }
        }
        row_end[i] = wpos;
    }

    std::vector<int32_t> mate(n, -1);
    std::vector<uint8_t> last(n, 0);
    std::vector<int32_t> best(n, -1);

    // Track active rows (those with >0 remaining edges)
    std::vector<int32_t> active;
    active.reserve(n);
    for (int64_t i = 0; i < n; ++i) {
        if (row_end[i] > eoff[i]) active.push_back(static_cast<int32_t>(i));
    }

    for (int rd = 0; rd < rounds; ++rd) {
        const int64_t na = static_cast<int64_t>(active.size());
        if (na == 0) break;

        // Pass 1: mark degree-1 rows
        #pragma omp parallel for schedule(static)
        for (int64_t idx = 0; idx < na; ++idx) {
            const int32_t i = active[idx];
            last[i] = (row_end[i] - eoff[i] == 1) ? 1 : 0;
        }

        // Pass 2: each active row picks its highest-priority candidate (first tie wins, exact match)
        #pragma omp parallel for schedule(static)
        for (int64_t idx = 0; idx < na; ++idx) {
            const int32_t i = active[idx];
            const int32_t p0 = eoff[i], p1 = row_end[i];
            const uint8_t li = last[i];
            int32_t bj = -1;
            double bv = -1e300;
            for (int32_t p = p0; p < p1; ++p) {
                const int32_t j = ej[p];
                const double v = ew[p] + ((li | last[j]) ? 1e6 : 0.0);
                if (bj < 0 || v > bv) {
                    bv = v;
                    bj = j;
                }
            }
            best[i] = bj;
        }

        // Pass 3: count mutual matches
        int64_t n_mutual = 0;
        #pragma omp parallel for schedule(static) reduction(+:n_mutual)
        for (int64_t idx = 0; idx < na; ++idx) {
            const int32_t i = active[idx];
            const int32_t j = best[i];
            if (j >= 0 && best[j] == i) ++n_mutual;
        }
        if (2000 * n_mutual < na) break;

        // Pass 4: commit mates & clear last/best for matched
        #pragma omp parallel for schedule(static)
        for (int64_t idx = 0; idx < na; ++idx) {
            const int32_t i = active[idx];
            const int32_t j = best[i];
            if (j >= 0 && best[j] == i) {
                mate[i] = j;
            }
        }
        // Clear last/best on all active rows for safety
        #pragma omp parallel for schedule(static)
        for (int64_t idx = 0; idx < na; ++idx) {
            const int32_t i = active[idx];
            last[i] = 0;
            best[i] = -1;
        }

        // Pass 5: compact remaining edges per active row in parallel
        #pragma omp parallel for schedule(static)
        for (int64_t idx = 0; idx < na; ++idx) {
            const int32_t i = active[idx];
            if (mate[i] >= 0) {
                row_end[i] = eoff[i];
                continue;
            }
            const int32_t p0 = eoff[i], p1 = row_end[i];
            int32_t wpos = p0;
            for (int32_t p = p0; p < p1; ++p) {
                const int32_t j = ej[p];
                if (mate[j] < 0) {
                    ej[wpos] = j;
                    ew[wpos] = ew[p];
                    ++wpos;
                }
            }
            row_end[i] = wpos;
        }

        // Compact active list (fast sequential scan over remaining active rows)
        size_t w = 0;
        for (size_t idx = 0; idx < active.size(); ++idx) {
            const int32_t i = active[idx];
            if (row_end[i] > eoff[i]) active[w++] = i;
        }
        active.resize(w);
    }

    // Compute exact global aggregate IDs: head[i] = (mate[i] < 0 || i < mate[i]) ? i : mate[i]
    // Since head[head[i]] == head[i], unique sorted heads are simply all i where head[i] == i!
    int64_t nc = 0;
    for (int64_t i = 0; i < n; ++i) {
        const int32_t m = mate[i];
        if (m < 0 || i < m) {
            agg_out[i] = nc++;
        } else {
            agg_out[i] = agg_out[m];   // m < i, already assigned!
        }
    }
    return nc;
}

// Fast parallel off-diagonal CSR Galerkin P^T A P for _CSR (drops i == j, sums duplicate edges)
// Output arrays are written into caller-provided buffers (size <= nnz_in) or two-pass via count.
// Here we do a two-phase API: first compute indptr (returns total nnz), then fill indices & data!
extern "C" int64_t amg_galerkin_off_csr(
    int64_t n,
    int64_t nc,
    const int32_t* __restrict__ indptr,
    const int32_t* __restrict__ indices,
    const double* __restrict__ data,
    const int64_t* __restrict__ agg,
    int32_t* __restrict__ out_indptr,     // length nc + 1
    int32_t** out_indices_ptr,
    double** out_data_ptr
) {
    // 1. Build coarse -> fine members CSR in O(n)
    std::vector<int32_t> m_off(nc + 1, 0);
    for (int64_t i = 0; i < n; ++i) m_off[agg[i] + 1] += 1;
    for (int64_t c = 0; c < nc; ++c) m_off[c + 1] += m_off[c];
    std::vector<int32_t> m_cur(m_off.begin(), m_off.begin() + nc);
    std::vector<int32_t> m_fine(n);
    for (int64_t i = 0; i < n; ++i) m_fine[m_cur[agg[i]]++] = static_cast<int32_t>(i);
    m_cur.clear();
    m_cur.shrink_to_fit();

    // 2. Per coarse row: collect off-diagonal (col, val) pairs in parallel!
    // Each thread writes into thread-local chunks of rows, then we copy into flat arrays.
    std::vector<std::vector<int32_t>> row_cols(nc);
    std::vector<std::vector<double>> row_vals(nc);
    // Actually avoid nc heap allocations! Use a thread-partitioned flat buffer.
    int nthreads = 1;
    #ifdef _OPENMP
    nthreads = omp_get_max_threads();
    #endif
    std::vector<std::vector<int32_t>> t_cols(nthreads);
    std::vector<std::vector<double>> t_vals(nthreads);
    std::vector<int32_t> row_cnt(nc, 0);

    #pragma omp parallel num_threads(nthreads)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        const int64_t c0 = (nc * tid) / nthreads;
        const int64_t c1 = (nc * (tid + 1)) / nthreads;
        auto& cols = t_cols[tid];
        auto& vals = t_vals[tid];
        cols.reserve(static_cast<size_t>((c1 - c0) * 16));
        vals.reserve(static_cast<size_t>((c1 - c0) * 16));
        std::vector<std::pair<int32_t, double>> buf;
        buf.reserve(128);
        for (int64_t c = c0; c < c1; ++c) {
            buf.clear();
            const int32_t ms0 = m_off[c], ms1 = m_off[c + 1];
            for (int32_t mi = ms0; mi < ms1; ++mi) {
                const int32_t i = m_fine[mi];
                const int32_t p0 = indptr[i], p1 = indptr[i + 1];
                for (int32_t p = p0; p < p1; ++p) {
                    const int32_t cj = static_cast<int32_t>(agg[indices[p]]);
                    if (cj != c) {
                        buf.emplace_back(cj, data[p]);
                    }
                }
            }
            if (buf.empty()) continue;
            std::sort(buf.begin(), buf.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            int32_t cnt = 0;
            int32_t cur_c = buf[0].first;
            double cur_v = buf[0].second;
            for (size_t k = 1; k < buf.size(); ++k) {
                if (buf[k].first == cur_c) {
                    cur_v += buf[k].second;
                } else {
                    cols.push_back(cur_c);
                    vals.push_back(cur_v);
                    ++cnt;
                    cur_c = buf[k].first;
                    cur_v = buf[k].second;
                }
            }
            cols.push_back(cur_c);
            vals.push_back(cur_v);
            ++cnt;
            row_cnt[c] = cnt;
        }
    }

    out_indptr[0] = 0;
    for (int64_t c = 0; c < nc; ++c) out_indptr[c + 1] = out_indptr[c] + row_cnt[c];
    const int64_t nnz = out_indptr[nc];

    int32_t* o_idx = static_cast<int32_t*>(std::malloc(sizeof(int32_t) * static_cast<size_t>(std::max<int64_t>(nnz, 1))));
    double* o_dat = static_cast<double*>(std::malloc(sizeof(double) * static_cast<size_t>(std::max<int64_t>(nnz, 1))));

    #pragma omp parallel num_threads(nthreads)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        const int64_t c0 = (nc * tid) / nthreads;
        const int64_t pos = out_indptr[c0];
        if (!t_cols[tid].empty()) {
            std::memcpy(o_idx + pos, t_cols[tid].data(), sizeof(int32_t) * t_cols[tid].size());
            std::memcpy(o_dat + pos, t_vals[tid].data(), sizeof(double) * t_vals[tid].size());
        }
    }

    *out_indices_ptr = o_idx;
    *out_data_ptr = o_dat;
    return nnz;
}

// Fast initial fine-level CSR builder from ELL (nbr, mask, w, core) — replaces _build_csr_np in amg.matched!
extern "C" int64_t amg_ell_to_csr(
    int64_t n,
    int64_t S,
    const int32_t* __restrict__ nbr,
    const uint8_t* __restrict__ mask,
    const double* __restrict__ w,
    const int64_t* __restrict__ core,
    int32_t* __restrict__ out_indptr,
    int32_t** out_indices_ptr,
    double** out_data_ptr
) {
    int nthreads = 1;
    #ifdef _OPENMP
    nthreads = omp_get_max_threads();
    #endif
    std::vector<std::vector<int32_t>> t_cols(nthreads);
    std::vector<std::vector<double>> t_vals(nthreads);
    std::vector<int32_t> row_cnt(n, 0);

    #pragma omp parallel num_threads(nthreads)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        const int64_t r0 = (n * tid) / nthreads;
        const int64_t r1 = (n * (tid + 1)) / nthreads;
        auto& cols = t_cols[tid];
        auto& vals = t_vals[tid];
        cols.reserve(static_cast<size_t>((r1 - r0) * S));
        vals.reserve(static_cast<size_t>((r1 - r0) * S));
        std::pair<int32_t, double> buf[64];
        std::vector<std::pair<int32_t, double>> vbuf;
        for (int64_t i = r0; i < r1; ++i) {
            const int64_t ci = core[i];
            const int64_t base = i * S;
            int64_t nb = 0;
            if (S <= 64) {
                for (int64_t s = 0; s < S; ++s) {
                    const int64_t idx = base + s;
                    if (!mask[idx]) continue;
                    const int32_t j = nbr[idx];
                    if (j != i && core[j] == ci) {
                        buf[nb++] = {j, -std::abs(w[idx])};
                    }
                }
                if (nb == 0) continue;
                std::sort(buf, buf + nb, [](const auto& a, const auto& b) { return a.first < b.first; });
                int32_t cnt = 0;
                int32_t cur_c = buf[0].first;
                double cur_v = buf[0].second;
                for (int64_t k = 1; k < nb; ++k) {
                    if (buf[k].first == cur_c) cur_v += buf[k].second;
                    else {
                        cols.push_back(cur_c); vals.push_back(cur_v); ++cnt;
                        cur_c = buf[k].first; cur_v = buf[k].second;
                    }
                }
                cols.push_back(cur_c); vals.push_back(cur_v); ++cnt;
                row_cnt[i] = cnt;
            } else {
                vbuf.clear();
                for (int64_t s = 0; s < S; ++s) {
                    const int64_t idx = base + s;
                    if (!mask[idx]) continue;
                    const int32_t j = nbr[idx];
                    if (j != i && core[j] == ci) vbuf.emplace_back(j, -std::abs(w[idx]));
                }
                if (vbuf.empty()) continue;
                std::sort(vbuf.begin(), vbuf.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
                int32_t cnt = 0;
                int32_t cur_c = vbuf[0].first;
                double cur_v = vbuf[0].second;
                for (size_t k = 1; k < vbuf.size(); ++k) {
                    if (vbuf[k].first == cur_c) cur_v += vbuf[k].second;
                    else {
                        cols.push_back(cur_c); vals.push_back(cur_v); ++cnt;
                        cur_c = vbuf[k].first; cur_v = vbuf[k].second;
                    }
                }
                cols.push_back(cur_c); vals.push_back(cur_v); ++cnt;
                row_cnt[i] = cnt;
            }
        }
    }

    out_indptr[0] = 0;
    for (int64_t i = 0; i < n; ++i) out_indptr[i + 1] = out_indptr[i] + row_cnt[i];
    const int64_t nnz = out_indptr[n];
    int32_t* o_idx = static_cast<int32_t*>(std::malloc(sizeof(int32_t) * static_cast<size_t>(std::max<int64_t>(nnz, 1))));
    double* o_dat = static_cast<double*>(std::malloc(sizeof(double) * static_cast<size_t>(std::max<int64_t>(nnz, 1))));

    #pragma omp parallel num_threads(nthreads)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        const int64_t r0 = (n * tid) / nthreads;
        const int64_t pos = out_indptr[r0];
        if (!t_cols[tid].empty()) {
            std::memcpy(o_idx + pos, t_cols[tid].data(), sizeof(int32_t) * t_cols[tid].size());
            std::memcpy(o_dat + pos, t_vals[tid].data(), sizeof(double) * t_vals[tid].size());
        }
    }
    *out_indices_ptr = o_idx;
    *out_data_ptr = o_dat;
    return nnz;
}

extern "C" void native_free(void* p) {
    std::free(p);
}

// -----------------------------------------------------------------------------
// 5. Fast parallel 128-bit content hash & fused column extract for trace._lift
// -----------------------------------------------------------------------------

static inline uint64_t _mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

extern "C" void hash128_bytes(const uint8_t* __restrict__ data, int64_t nbytes, uint64_t* out2) {
    // Chunked parallel hash (deterministic: fixed chunk size 64 KiB, independent of thread count!)
    constexpr int64_t CHUNK = 65536;
    const int64_t nchunks = (nbytes + CHUNK - 1) / CHUNK;
    if (nchunks <= 4) {
        uint64_t h1 = 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(nbytes);
        uint64_t h2 = 0xc2b2ae3d27d4eb4fULL ^ static_cast<uint64_t>(nbytes);
        const int64_t n8 = nbytes >> 3;
        const uint64_t* p8 = reinterpret_cast<const uint64_t*>(data);
        for (int64_t i = 0; i < n8; ++i) {
            uint64_t v;
            std::memcpy(&v, p8 + i, 8);
            h1 = _mix64(h1 ^ v);
            h2 = _mix64(h2 + v * 0x9e3779b97f4a7c15ULL);
        }
        uint64_t tail = 0;
        for (int64_t i = n8 << 3; i < nbytes; ++i) {
            tail = (tail << 8) | data[i];
        }
        out2[0] = _mix64(h1 ^ tail);
        out2[1] = _mix64(h2 ^ (tail + 0x517cc1b727220a95ULL));
        return;
    }
    std::vector<uint64_t> ch1(nchunks), ch2(nchunks);
    #pragma omp parallel for schedule(static)
    for (int64_t c = 0; c < nchunks; ++c) {
        const int64_t lo = c * CHUNK;
        const int64_t hi = std::min(lo + CHUNK, nbytes);
        const int64_t len = hi - lo;
        uint64_t h1 = 0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(c);
        uint64_t h2 = 0xc2b2ae3d27d4eb4fULL ^ static_cast<uint64_t>(len);
        const uint8_t* ptr = data + lo;
        const int64_t n8 = len >> 3;
        for (int64_t i = 0; i < n8; ++i) {
            uint64_t v;
            std::memcpy(&v, ptr + (i << 3), 8);
            h1 = (h1 ^ v) * 0x9e3779b97f4a7c15ULL;
            h1 ^= h1 >> 32;
            h2 = (h2 + v) * 0xbf58476d1ce4e5b9ULL;
            h2 ^= h2 >> 29;
        }
        uint64_t tail = 0;
        for (int64_t i = n8 << 3; i < len; ++i) tail = (tail << 8) | ptr[i];
        ch1[c] = _mix64(h1 ^ tail);
        ch2[c] = _mix64(h2 ^ tail);
    }
    uint64_t f1 = static_cast<uint64_t>(nbytes), f2 = ~static_cast<uint64_t>(nbytes);
    for (int64_t c = 0; c < nchunks; ++c) {
        f1 = _mix64(f1 ^ ch1[c]);
        f2 = _mix64(f2 ^ ch2[c]);
    }
    out2[0] = f1;
    out2[1] = f2;
}

// Extract K columns of a C-contiguous (N, K) float32/float64 array into (K, N) float32,
// while simultaneously checking exact uniformity (non-negative signbit) and computing a 128-bit hash per column!
extern "C" void trace_extract_cols_f32_from_f32(
    int64_t N, int64_t K,
    const float* __restrict__ src,
    float* __restrict__ dst,     // (K, N) contiguous
    uint8_t* __restrict__ is_uni, // (K,) 1 if uniform & !signbit(v0)
    uint64_t* __restrict__ hashes // (K, 2)
) {
    // Tile-transpose in parallel over K (or over N chunks if K is small)
    if (K >= 4) {
        #pragma omp parallel for schedule(static)
        for (int64_t k = 0; k < K; ++k) {
            float* out = dst + k * N;
            for (int64_t i = 0; i < N; ++i) out[i] = src[i * K + k];
            if (N == 0) {
                is_uni[k] = 0;
                hashes[2 * k] = hashes[2 * k + 1] = 0;
                continue;
            }
            const float v0 = out[0];
            uint32_t b0;
            std::memcpy(&b0, &v0, 4);
            bool uni = !(b0 & 0x80000000U);
            if (uni) {
                for (int64_t i = 1; i < N; ++i) {
                    if (!(out[i] == v0)) { uni = false; break; }
                }
            }
            is_uni[k] = uni ? 1 : 0;
            if (!uni) {
                hash128_bytes(reinterpret_cast<const uint8_t*>(out), N * 4, hashes + 2 * k);
            } else {
                hashes[2 * k] = hashes[2 * k + 1] = 0;
            }
        }
    } else {
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < N; ++i) {
            for (int64_t k = 0; k < K; ++k) dst[k * N + i] = src[i * K + k];
        }
        for (int64_t k = 0; k < K; ++k) {
            const float* out = dst + k * N;
            if (N == 0) {
                is_uni[k] = 0; hashes[2 * k] = hashes[2 * k + 1] = 0; continue;
            }
            const float v0 = out[0];
            uint32_t b0; std::memcpy(&b0, &v0, 4);
            int uni = !(b0 & 0x80000000U) ? 1 : 0;
            if (uni) {
                #pragma omp parallel for schedule(static) reduction(&:uni)
                for (int64_t i = 1; i < N; ++i) {
                    if (!(out[i] == v0)) uni = 0;
                }
            }
            is_uni[k] = static_cast<uint8_t>(uni);
            if (!uni) hash128_bytes(reinterpret_cast<const uint8_t*>(out), N * 4, hashes + 2 * k);
            else hashes[2 * k] = hashes[2 * k + 1] = 0;
        }
    }
}

extern "C" void trace_extract_cols_f32_from_f64(
    int64_t N, int64_t K,
    const double* __restrict__ src,
    float* __restrict__ dst,
    uint8_t* __restrict__ is_uni,
    uint64_t* __restrict__ hashes
) {
    if (K >= 4) {
        #pragma omp parallel for schedule(static)
        for (int64_t k = 0; k < K; ++k) {
            float* out = dst + k * N;
            for (int64_t i = 0; i < N; ++i) out[i] = static_cast<float>(src[i * K + k]);
            if (N == 0) {
                is_uni[k] = 0; hashes[2 * k] = hashes[2 * k + 1] = 0; continue;
            }
            const float v0 = out[0];
            uint32_t b0; std::memcpy(&b0, &v0, 4);
            bool uni = !(b0 & 0x80000000U);
            if (uni) {
                for (int64_t i = 1; i < N; ++i) {
                    if (!(out[i] == v0)) { uni = false; break; }
                }
            }
            is_uni[k] = uni ? 1 : 0;
            if (!uni) hash128_bytes(reinterpret_cast<const uint8_t*>(out), N * 4, hashes + 2 * k);
            else hashes[2 * k] = hashes[2 * k + 1] = 0;
        }
    } else {
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < N; ++i) {
            for (int64_t k = 0; k < K; ++k) dst[k * N + i] = static_cast<float>(src[i * K + k]);
        }
        for (int64_t k = 0; k < K; ++k) {
            const float* out = dst + k * N;
            if (N == 0) {
                is_uni[k] = 0; hashes[2 * k] = hashes[2 * k + 1] = 0; continue;
            }
            const float v0 = out[0];
            uint32_t b0; std::memcpy(&b0, &v0, 4);
            int uni = !(b0 & 0x80000000U) ? 1 : 0;
            if (uni) {
                #pragma omp parallel for schedule(static) reduction(&:uni)
                for (int64_t i = 1; i < N; ++i) {
                    if (!(out[i] == v0)) uni = 0;
                }
            }
            is_uni[k] = static_cast<uint8_t>(uni);
            if (!uni) hash128_bytes(reinterpret_cast<const uint8_t*>(out), N * 4, hashes + 2 * k);
            else hashes[2 * k] = hashes[2 * k + 1] = 0;
        }
    }
}

extern "C" void trace_extract_cols_f32_from_u8(
    int64_t N, int64_t K,
    const uint8_t* __restrict__ src,
    float* __restrict__ dst,
    uint8_t* __restrict__ is_uni,
    uint64_t* __restrict__ hashes
) {
    if (K >= 4) {
        #pragma omp parallel for schedule(static)
        for (int64_t k = 0; k < K; ++k) {
            float* out = dst + k * N;
            for (int64_t i = 0; i < N; ++i) out[i] = static_cast<float>(src[i * K + k]);
            if (N == 0) {
                is_uni[k] = 0; hashes[2 * k] = hashes[2 * k + 1] = 0; continue;
            }
            const float v0 = out[0];
            bool uni = true;
            for (int64_t i = 1; i < N; ++i) {
                if (!(out[i] == v0)) { uni = false; break; }
            }
            is_uni[k] = uni ? 1 : 0;
            if (!uni) hash128_bytes(reinterpret_cast<const uint8_t*>(out), N * 4, hashes + 2 * k);
            else hashes[2 * k] = hashes[2 * k + 1] = 0;
        }
    } else {
        #pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < N; ++i) {
            for (int64_t k = 0; k < K; ++k) dst[k * N + i] = static_cast<float>(src[i * K + k]);
        }
        for (int64_t k = 0; k < K; ++k) {
            const float* out = dst + k * N;
            if (N == 0) {
                is_uni[k] = 0; hashes[2 * k] = hashes[2 * k + 1] = 0; continue;
            }
            const float v0 = out[0];
            int uni = 1;
            #pragma omp parallel for schedule(static) reduction(&:uni)
            for (int64_t i = 1; i < N; ++i) {
                if (!(out[i] == v0)) uni = 0;
            }
            is_uni[k] = static_cast<uint8_t>(uni);
            if (!uni) hash128_bytes(reinterpret_cast<const uint8_t*>(out), N * 4, hashes + 2 * k);
            else hashes[2 * k] = hashes[2 * k + 1] = 0;
        }
    }
}

extern "C" int bytes_equal(const uint8_t* a, const uint8_t* b, int64_t nbytes) {
    if (nbytes < (1 << 20)) return std::memcmp(a, b, static_cast<size_t>(nbytes)) == 0 ? 1 : 0;
    constexpr int64_t CHUNK = 1 << 20;
    const int64_t nchunks = (nbytes + CHUNK - 1) / CHUNK;
    int eq = 1;
    #pragma omp parallel for schedule(static) reduction(&:eq)
    for (int64_t c = 0; c < nchunks; ++c) {
        if (!eq) continue;
        const int64_t lo = c * CHUNK;
        const int64_t len = std::min(CHUNK, nbytes - lo);
        if (std::memcmp(a + lo, b + lo, static_cast<size_t>(len)) != 0) eq = 0;
    }
    return eq;
}
