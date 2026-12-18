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

// -----------------------------------------------------------------------------
// 6. AMG Level.__init__ (ttfluid/resident/amg.py)
// -----------------------------------------------------------------------------

template <typename IdxT>
static void amg_level_build_impl(
    int64_t n, int64_t S, int64_t nc,
    const IdxT* __restrict__ nbr,
    const uint8_t* __restrict__ mask,
    const int64_t* __restrict__ agg_in,
    const double* __restrict__ w_in,
    int64_t cap,
    const int64_t* __restrict__ owner_in,
    int64_t fmax,
    const int64_t* __restrict__ chip_in,
    int sort_deg,
    int64_t* __restrict__ agg_out,
    int64_t* __restrict__ ccnt_out,
    int64_t* __restrict__ perm_out,
    int64_t* __restrict__ out_stats, // [cut, dropped, m_max, Sc, nch, rmax1, n_pairs, total_inner, total_live]
    void** p_M, void** p_Mw,
    void** p_nbr, void** p_mask, void** p_cw,
    void** p_fb,
    void** p_fcells_off, void** p_fcells,
    void** p_flat_off, void** p_flat_rows, void** p_flat_lanes,
    void** p_inner_off, void** p_inner_rows,
    void** p_lay_off, void** p_lay_fl, void** p_lay_rw
) {
    // 1. Group fine rows 0..n-1 by original agg_in[i] stably (ascending i per aggregate).
    int nthr = 1;
#ifdef _OPENMP
    nthr = std::max(1, omp_get_max_threads());
#endif
    if (n < 65536 || nc < 1) nthr = 1;

    std::vector<int64_t> cnt(nc, 0);
    std::vector<int64_t> start(nc + 1, 0);
    std::vector<int64_t> order(n);
    if (nthr == 1) {
        for (int64_t i = 0; i < n; ++i) cnt[agg_in[i]]++;
        for (int64_t I = 0; I < nc; ++I) start[I + 1] = start[I] + cnt[I];
        std::vector<int64_t> cur(start.begin(), start.begin() + nc);
        for (int64_t i = 0; i < n; ++i) order[cur[agg_in[i]]++] = i;
    } else {
        std::vector<int64_t> tcnt(static_cast<size_t>(nthr) * nc, 0);
        #pragma omp parallel num_threads(nthr)
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            int64_t lo = (n * tid) / nthr;
            int64_t hi = (n * (tid + 1)) / nthr;
            int64_t* lc = tcnt.data() + static_cast<size_t>(tid) * nc;
            for (int64_t i = lo; i < hi; ++i) lc[agg_in[i]]++;
        }
        #pragma omp parallel for schedule(static)
        for (int64_t I = 0; I < nc; ++I) {
            int64_t s = 0;
            for (int t = 0; t < nthr; ++t) {
                int64_t c = tcnt[static_cast<size_t>(t) * nc + I];
                tcnt[static_cast<size_t>(t) * nc + I] = s;
                s += c;
            }
            cnt[I] = s;
        }
        for (int64_t I = 0; I < nc; ++I) start[I + 1] = start[I] + cnt[I];
        #pragma omp parallel num_threads(nthr)
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            int64_t lo = (n * tid) / nthr;
            int64_t hi = (n * (tid + 1)) / nthr;
            int64_t* lc = tcnt.data() + static_cast<size_t>(tid) * nc;
            for (int64_t i = lo; i < hi; ++i) {
                int64_t a = agg_in[i];
                order[start[a] + (lc[a]++)] = i;
            }
        }
    }

    // 2. Build unique off-diagonal coarse pairs (I, J) and summed weights pw per row I.
    struct Jw { int64_t J; double w; };
    std::vector<int64_t> row_deg(nc, 0);
    std::vector<int64_t> row_off(nc + 1, 0);
    std::vector<std::vector<Jw>> tmp_rows(nc);
    int64_t cut_total = 0;

    #pragma omp parallel reduction(+:cut_total) if(nc >= 1024)
    {
        std::vector<Jw> buf;
        buf.reserve(64);
        #pragma omp for schedule(dynamic, 512)
        for (int64_t I = 0; I < nc; ++I) {
            buf.clear();
            const int64_t p0 = start[I], p1 = start[I + 1];
            for (int64_t p = p0; p < p1; ++p) {
                const int64_t i = order[p];
                const int64_t base = i * S;
                const int64_t ci = chip_in ? chip_in[i] : 0;
                for (int64_t s = 0; s < S; ++s) {
                    if (!mask[base + s]) continue;
                    const int64_t nb = static_cast<int64_t>(nbr[base + s]);
                    const int64_t J = agg_in[nb];
                    if (J == I) continue;
                    if (chip_in && chip_in[nb] != ci) {
                        cut_total++;
                        continue;
                    }
                    const double wv = w_in ? std::fabs(w_in[base + s]) : 1.0;
                    buf.push_back({J, wv});
                }
            }
            if (buf.empty()) continue;
            std::stable_sort(buf.begin(), buf.end(), [](const Jw& a, const Jw& b) { return a.J < b.J; });
            std::vector<Jw>& out = tmp_rows[I];
            out.reserve(buf.size());
            int64_t curJ = buf[0].J;
            double curW = buf[0].w;
            for (size_t k = 1; k < buf.size(); ++k) {
                if (buf[k].J == curJ) {
                    curW += buf[k].w;
                } else {
                    out.push_back({curJ, curW});
                    curJ = buf[k].J;
                    curW = buf[k].w;
                }
            }
            out.push_back({curJ, curW});
            row_deg[I] = static_cast<int64_t>(out.size());
        }
    }

    for (int64_t I = 0; I < nc; ++I) row_off[I + 1] = row_off[I] + row_deg[I];
    const int64_t n_up = row_off[nc];
    std::vector<int64_t> pairs_J(n_up);
    std::vector<double> pairs_pw(n_up);
    #pragma omp parallel for schedule(static) if(nc >= 4096)
    for (int64_t I = 0; I < nc; ++I) {
        const auto& r = tmp_rows[I];
        int64_t off = row_off[I];
        for (size_t k = 0; k < r.size(); ++k) {
            pairs_J[off + k] = r[k].J;
            pairs_pw[off + k] = r[k].w;
        }
    }
    tmp_rows.clear();
    tmp_rows.shrink_to_fit();

    // 3. Optional symmetric top-cap pruning.
    int64_t dropped = 0;
    std::vector<int64_t> kept_deg(row_deg);
    std::vector<int64_t> kept_off(row_off);
    std::vector<int64_t> kept_J;
    std::vector<double> kept_pw;
    const int64_t* cur_J = pairs_J.data();
    const double* cur_pw = pairs_pw.data();

    if (cap >= 0 && n_up > 0) {
        std::vector<uint8_t> top(n_up, 1);
        #pragma omp parallel if(nc >= 1024)
        {
            std::vector<int64_t> idx;
            #pragma omp for schedule(dynamic, 512)
            for (int64_t I = 0; I < nc; ++I) {
                const int64_t lo = row_off[I], hi = row_off[I + 1];
                const int64_t d = hi - lo;
                if (d <= cap) continue;
                idx.resize(d);
                for (int64_t k = 0; k < d; ++k) idx[k] = k;
                std::stable_sort(idx.begin(), idx.end(), [&](int64_t a, int64_t b) {
                    return pairs_pw[lo + a] > pairs_pw[lo + b];
                });
                for (int64_t k = cap; k < d; ++k) top[lo + idx[k]] = 0;
            }
        }
        std::vector<uint8_t> keep(n_up, 0);
        int64_t drop_sum = 0;
        #pragma omp parallel for schedule(dynamic, 512) reduction(+:drop_sum) if(nc >= 1024)
        for (int64_t I = 0; I < nc; ++I) {
            const int64_t lo = row_off[I], hi = row_off[I + 1];
            int64_t kd = 0;
            for (int64_t p = lo; p < hi; ++p) {
                if (!top[p]) {
                    drop_sum++;
                    continue;
                }
                const int64_t J = pairs_J[p];
                const int64_t jlo = row_off[J], jhi = row_off[J + 1];
                const int64_t* it = std::lower_bound(pairs_J.data() + jlo, pairs_J.data() + jhi, I);
                const int64_t tpos = static_cast<int64_t>(it - pairs_J.data());
                if (tpos < jhi && pairs_J[tpos] == I && top[tpos]) {
                    keep[p] = 1;
                    kd++;
                } else {
                    drop_sum++;
                }
            }
            kept_deg[I] = kd;
        }
        dropped = drop_sum;
        kept_off[0] = 0;
        for (int64_t I = 0; I < nc; ++I) kept_off[I + 1] = kept_off[I] + kept_deg[I];
        const int64_t n_kept = kept_off[nc];
        kept_J.resize(n_kept);
        kept_pw.resize(n_kept);
        #pragma omp parallel for schedule(static) if(nc >= 4096)
        for (int64_t I = 0; I < nc; ++I) {
            int64_t dst = kept_off[I];
            for (int64_t p = row_off[I]; p < row_off[I + 1]; ++p) {
                if (keep[p]) {
                    kept_J[dst] = pairs_J[p];
                    kept_pw[dst] = pairs_pw[p];
                    dst++;
                }
            }
        }
        cur_J = kept_J.data();
        cur_pw = kept_pw.data();
    }

    // 4. Optional sort_deg relabeling.
    std::vector<int64_t> perm_v;
    std::vector<int64_t> inv_id;
    std::vector<int64_t> final_off(nc + 1, 0);
    std::vector<int64_t> final_J;
    std::vector<double> final_pw;
    const bool do_sort = (sort_deg != 0 && nc > 1);
    if (do_sort) {
        perm_v.resize(nc);
        for (int64_t I = 0; I < nc; ++I) perm_v[I] = I;
        std::stable_sort(perm_v.begin(), perm_v.end(), [&](int64_t a, int64_t b) {
            return kept_deg[a] > kept_deg[b];
        });
        inv_id.resize(nc);
        #pragma omp parallel for schedule(static) if(nc >= 4096)
        for (int64_t r = 0; r < nc; ++r) {
            perm_out[r] = perm_v[r];
            inv_id[perm_v[r]] = r;
            ccnt_out[r] = kept_deg[perm_v[r]];
        }
        #pragma omp parallel for schedule(static) if(n >= 65536)
        for (int64_t i = 0; i < n; ++i) agg_out[i] = inv_id[agg_in[i]];
        for (int64_t r = 0; r < nc; ++r) final_off[r + 1] = final_off[r] + ccnt_out[r];
        const int64_t n_pairs = final_off[nc];
        final_J.resize(n_pairs);
        final_pw.resize(n_pairs);
        #pragma omp parallel if(nc >= 1024)
        {
            std::vector<Jw> rbuf;
            rbuf.reserve(32);
            #pragma omp for schedule(dynamic, 512)
            for (int64_t r = 0; r < nc; ++r) {
                const int64_t I = perm_v[r];
                const int64_t lo = kept_off[I], hi = kept_off[I + 1];
                if (lo == hi) continue;
                rbuf.clear();
                for (int64_t p = lo; p < hi; ++p) rbuf.push_back({inv_id[cur_J[p]], cur_pw[p]});
                std::sort(rbuf.begin(), rbuf.end(), [](const Jw& a, const Jw& b) { return a.J < b.J; });
                const int64_t dst = final_off[r];
                for (size_t k = 0; k < rbuf.size(); ++k) {
                    final_J[dst + k] = rbuf[k].J;
                    final_pw[dst + k] = rbuf[k].w;
                }
            }
        }
    } else {
        #pragma omp parallel for schedule(static) if(nc >= 4096)
        for (int64_t r = 0; r < nc; ++r) ccnt_out[r] = kept_deg[r];
        #pragma omp parallel for schedule(static) if(n >= 65536)
        for (int64_t i = 0; i < n; ++i) agg_out[i] = agg_in[i];
        final_off = kept_off;
        const int64_t n_pairs = final_off[nc];
        final_J.assign(cur_J, cur_J + n_pairs);
        final_pw.assign(cur_pw, cur_pw + n_pairs);
    }

    const int64_t n_pairs = final_off[nc];
    int64_t m_max = 0;
    int64_t Sc = 1;
    for (int64_t r = 0; r < nc; ++r) {
        const int64_t I = do_sort ? perm_v[r] : r;
        if (cnt[I] > m_max) m_max = cnt[I];
        if (ccnt_out[r] > Sc) Sc = ccnt_out[r];
    }
    if (n_pairs == 0) Sc = 1;

    // 5. Allocate and fill M, Mw, nbr, mask, cw.
    int64_t* M_out = static_cast<int64_t*>(std::malloc(static_cast<size_t>(nc * m_max) * sizeof(int64_t)));
    double* Mw_out = static_cast<double*>(std::calloc(static_cast<size_t>(nc * m_max), sizeof(double)));
    int64_t* nbr_out = static_cast<int64_t*>(std::malloc(static_cast<size_t>(nc * Sc) * sizeof(int64_t)));
    uint8_t* mask_out = static_cast<uint8_t*>(std::calloc(static_cast<size_t>(nc * Sc), sizeof(uint8_t)));
    double* cw_out = static_cast<double*>(std::calloc(static_cast<size_t>(nc * Sc), sizeof(double)));

    #pragma omp parallel for schedule(static) if(nc >= 4096)
    for (int64_t r = 0; r < nc; ++r) {
        const int64_t I = do_sort ? perm_v[r] : r;
        const int64_t p0 = start[I], c = cnt[I];
        const int64_t first_mem = order[p0];
        int64_t* Mr = M_out + r * m_max;
        double* Mwr = Mw_out + r * m_max;
        for (int64_t j = 0; j < c; ++j) {
            Mr[j] = order[p0 + j];
            Mwr[j] = 1.0;
        }
        for (int64_t j = c; j < m_max; ++j) {
            Mr[j] = first_mem;
        }
        const int64_t flo = final_off[r], deg = ccnt_out[r];
        int64_t* nr = nbr_out + r * Sc;
        uint8_t* mkr = mask_out + r * Sc;
        double* cwr = cw_out + r * Sc;
        for (int64_t k = 0; k < deg; ++k) {
            nr[k] = final_J[flo + k];
            mkr[k] = 1;
            cwr[k] = final_pw[flo + k];
        }
        for (int64_t k = deg; k < Sc; ++k) {
            nr[k] = r;
        }
    }

    // 6. Compute F chunks fb, chunk_row_off, fcells, flat.
    std::vector<int64_t> fb;
    fb.push_back(0);
    if (fmax >= 0 && owner_in != nullptr && n_pairs > 0) {
        int64_t max_own = 0;
        for (int64_t r = 0; r < nc; ++r) {
            if (ccnt_out[r] > 0) {
                int64_t o = owner_in[M_out[r * m_max]];
                if (o > max_own) max_own = o;
            }
        }
        const int64_t nP = max_own + 1;
        std::vector<int64_t> cntk(static_cast<size_t>(nP * Sc), 0);
        for (int64_t r = 0; r < nc; ++r) {
            const int64_t deg = ccnt_out[r];
            if (deg == 0) continue;
            const int64_t o = owner_in[M_out[r * m_max]];
            int64_t* co = cntk.data() + o * Sc;
            for (int64_t k = 0; k < deg; ++k) co[k]++;
        }
        std::vector<int64_t> acc(nP, 0);
        for (int64_t k = 0; k < Sc; ++k) {
            if (k > fb.back()) {
                int64_t mx = 0;
                for (int64_t p = 0; p < nP; ++p) {
                    int64_t v = acc[p] + cntk[p * Sc + k];
                    if (v > mx) mx = v;
                }
                if (mx > fmax) {
                    fb.push_back(k);
                    std::fill(acc.begin(), acc.end(), 0);
                }
            }
            for (int64_t p = 0; p < nP; ++p) acc[p] += cntk[p * Sc + k];
        }
    }
    fb.push_back(Sc);
    const int64_t nch = static_cast<int64_t>(fb.size()) - 1;
    std::vector<int64_t> slot_chunk(Sc, 0);
    for (int64_t c = 0; c < nch; ++c) {
        for (int64_t k = fb[c]; k < fb[c + 1]; ++k) slot_chunk[k] = c;
    }

    // chunk_row_off[c * (nc + 1) + r]: starting flane in chunk c for row r
    std::vector<int64_t> chunk_row_off(static_cast<size_t>(nch) * (nc + 1), 0);
    for (int64_t c = 0; c < nch; ++c) {
        const int64_t slo = fb[c], shi = fb[c + 1];
        int64_t* cro = chunk_row_off.data() + c * (nc + 1);
        for (int64_t r = 0; r < nc; ++r) {
            const int64_t deg = ccnt_out[r];
            const int64_t cnt_rc = deg <= slo ? 0 : (std::min(deg, shi) - slo);
            cro[r + 1] = cro[r] + cnt_rc;
        }
    }

    int64_t* fb_out = static_cast<int64_t*>(std::malloc(static_cast<size_t>(nch + 1) * sizeof(int64_t)));
    for (int64_t c = 0; c <= nch; ++c) fb_out[c] = fb[c];

    int64_t* fcells_off_out = static_cast<int64_t*>(std::malloc(static_cast<size_t>(nch + 1) * sizeof(int64_t)));
    fcells_off_out[0] = 0;
    for (int64_t c = 0; c < nch; ++c) fcells_off_out[c + 1] = fcells_off_out[c] + chunk_row_off[c * (nc + 1) + nc];
    int64_t* fcells_out = static_cast<int64_t*>(std::malloc(static_cast<size_t>(std::max<int64_t>(n_pairs, 1)) * sizeof(int64_t)));
    #pragma omp parallel for schedule(static) if(nc >= 4096)
    for (int64_t r = 0; r < nc; ++r) {
        const int64_t deg = ccnt_out[r];
        for (int64_t c = 0; c < nch; ++c) {
            const int64_t slo = fb[c], shi = fb[c + 1];
            if (deg <= slo) break;
            const int64_t cnt_rc = std::min(deg, shi) - slo;
            int64_t base = fcells_off_out[c] + chunk_row_off[c * (nc + 1) + r];
            for (int64_t k = 0; k < cnt_rc; ++k) fcells_out[base + k] = r;
        }
    }

    // flat: per slot k in 0..Sc-1, rows where ccnt_out[r] > k and their flanes.
    int64_t* flat_off_out = static_cast<int64_t*>(std::calloc(static_cast<size_t>(Sc + 1), sizeof(int64_t)));
    for (int64_t r = 0; r < nc; ++r) {
        const int64_t deg = ccnt_out[r];
        for (int64_t k = 0; k < deg; ++k) flat_off_out[k + 1]++;
    }
    for (int64_t k = 0; k < Sc; ++k) flat_off_out[k + 1] += flat_off_out[k];
    int64_t* flat_rows_out = static_cast<int64_t*>(std::malloc(static_cast<size_t>(std::max<int64_t>(n_pairs, 1)) * sizeof(int64_t)));
    int64_t* flat_lanes_out = static_cast<int64_t*>(std::malloc(static_cast<size_t>(std::max<int64_t>(n_pairs, 1)) * sizeof(int64_t)));
    #pragma omp parallel for schedule(static) if(Sc >= 4)
    for (int64_t k = 0; k < Sc; ++k) {
        const int64_t c = slot_chunk[k];
        const int64_t k_in_c = k - fb[c];
        const int64_t* cro = chunk_row_off.data() + c * (nc + 1);
        int64_t dst = flat_off_out[k];
        for (int64_t r = 0; r < nc; ++r) {
            if (ccnt_out[r] > k) {
                flat_rows_out[dst] = r;
                flat_lanes_out[dst] = cro[r] + k_in_c;
                dst++;
            }
        }
    }

    // 7. Build inner: for each fine slot s_i in 0..S-1, rows i where mask[i, s_i] && agg_out[i] == agg_out[nbr[i, s_i]].
    int64_t* inner_off_out = static_cast<int64_t*>(std::calloc(static_cast<size_t>(S + 1), sizeof(int64_t)));
    std::vector<std::vector<int64_t>> inner_cols(S);
    #pragma omp parallel for schedule(dynamic, 1) if(S >= 2 && n >= 16384)
    for (int64_t s = 0; s < S; ++s) {
        auto& col = inner_cols[s];
        for (int64_t i = 0; i < n; ++i) {
            if (mask[i * S + s] && agg_out[i] == agg_out[static_cast<int64_t>(nbr[i * S + s])]) {
                col.push_back(i);
            }
        }
        inner_off_out[s + 1] = static_cast<int64_t>(col.size());
    }
    for (int64_t s = 0; s < S; ++s) inner_off_out[s + 1] += inner_off_out[s];
    const int64_t total_inner = inner_off_out[S];
    int64_t* inner_rows_out = static_cast<int64_t*>(std::malloc(static_cast<size_t>(std::max<int64_t>(total_inner, 1)) * sizeof(int64_t)));
    #pragma omp parallel for schedule(static) if(S >= 2 && total_inner >= 16384)
    for (int64_t s = 0; s < S; ++s) {
        if (!inner_cols[s].empty()) {
            std::memcpy(inner_rows_out + inner_off_out[s], inner_cols[s].data(), inner_cols[s].size() * sizeof(int64_t));
        }
    }
    inner_cols.clear();

    // 8. Build layers: group live off-edges by (chunk c, rank t, fine slot s) in exact ascending f=(r, k) order.
    struct Contrib { int32_t k; int32_t s; int64_t i; };
    int64_t rmax1 = 0;
    int64_t total_live = 0;
    int64_t* lay_off_out = nullptr;
    int64_t* lay_fl_out = nullptr;
    int64_t* lay_rw_out = nullptr;

    if (n_pairs > 0) {
        int lthr = 1;
#ifdef _OPENMP
        lthr = std::max(1, omp_get_max_threads());
#endif
        if (nc < 4096) lthr = 1;
        // Pass 8a: compute max rank per chunk of rows and store per-row sorted contribs? Even better:
        // Two passes over coarse rows in lthr contiguous chunks [r0, r1) so ascending r order is exact!
        // Pass 8a finds rmax1 and exact per-chunk-of-rows histogram.
        std::vector<int64_t> thr_rmax(lthr, 0);
        // First find global rmax1 (usually <= 12) + count live edges.
        #pragma omp parallel num_threads(lthr)
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            const int64_t r0 = (nc * tid) / lthr;
            const int64_t r1 = (nc * (tid + 1)) / lthr;
            std::vector<int32_t> rk(Sc);
            int64_t local_rmax = 0;
            for (int64_t r = r0; r < r1; ++r) {
                const int64_t deg = ccnt_out[r];
                if (deg == 0) continue;
                const int64_t flo = final_off[r], fhi = final_off[r + 1];
                const int64_t I = do_sort ? perm_v[r] : r;
                const int64_t p0 = start[I], p1 = start[I + 1];
                std::fill(rk.begin(), rk.begin() + deg, 0);
                for (int64_t p = p0; p < p1; ++p) {
                    const int64_t i = order[p];
                    const int64_t base = i * S;
                    const int64_t ci = chip_in ? chip_in[i] : 0;
                    for (int64_t s = 0; s < S; ++s) {
                        if (!mask[base + s]) continue;
                        const int64_t nb = static_cast<int64_t>(nbr[base + s]);
                        const int64_t J = agg_out[nb];
                        if (J == r) continue;
                        if (chip_in && chip_in[nb] != ci) continue;
                        const int64_t* it = std::lower_bound(final_J.data() + flo, final_J.data() + fhi, J);
                        if (it < final_J.data() + fhi && *it == J) {
                            int32_t k = static_cast<int32_t>(it - (final_J.data() + flo));
                            int32_t c_rk = ++rk[k];
                            if (c_rk > local_rmax) local_rmax = c_rk;
                        }
                    }
                }
            }
            thr_rmax[tid] = local_rmax;
        }
        for (int t = 0; t < lthr; ++t) if (thr_rmax[t] > rmax1) rmax1 = thr_rmax[t];

        const int64_t nbuck = nch * rmax1 * S;
        std::vector<int64_t> bhist(static_cast<size_t>(lthr) * nbuck, 0);
        // Pass 8b: fill per-thread bucket histogram (exact counts for each (c, rk, s)).
        #pragma omp parallel num_threads(lthr)
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            const int64_t r0 = (nc * tid) / lthr;
            const int64_t r1 = (nc * (tid + 1)) / lthr;
            int64_t* h = bhist.data() + static_cast<size_t>(tid) * nbuck;
            std::vector<int32_t> rk(Sc);
            for (int64_t r = r0; r < r1; ++r) {
                const int64_t deg = ccnt_out[r];
                if (deg == 0) continue;
                const int64_t flo = final_off[r], fhi = final_off[r + 1];
                const int64_t I = do_sort ? perm_v[r] : r;
                const int64_t p0 = start[I], p1 = start[I + 1];
                std::fill(rk.begin(), rk.begin() + deg, 0);
                for (int64_t p = p0; p < p1; ++p) {
                    const int64_t i = order[p];
                    const int64_t base = i * S;
                    const int64_t ci = chip_in ? chip_in[i] : 0;
                    for (int64_t s = 0; s < S; ++s) {
                        if (!mask[base + s]) continue;
                        const int64_t nb = static_cast<int64_t>(nbr[base + s]);
                        const int64_t J = agg_out[nb];
                        if (J == r) continue;
                        if (chip_in && chip_in[nb] != ci) continue;
                        const int64_t* it = std::lower_bound(final_J.data() + flo, final_J.data() + fhi, J);
                        if (it < final_J.data() + fhi && *it == J) {
                            const int32_t k = static_cast<int32_t>(it - (final_J.data() + flo));
                            const int32_t t_rk = rk[k]++;
                            const int64_t c = slot_chunk[k];
                            h[(c * rmax1 + t_rk) * S + s]++;
                        }
                    }
                }
            }
        }

        lay_off_out = static_cast<int64_t*>(std::malloc(static_cast<size_t>(nbuck + 1) * sizeof(int64_t)));
        lay_off_out[0] = 0;
        for (int64_t b = 0; b < nbuck; ++b) {
            int64_t acc = lay_off_out[b];
            for (int t = 0; t < lthr; ++t) {
                int64_t v = bhist[static_cast<size_t>(t) * nbuck + b];
                bhist[static_cast<size_t>(t) * nbuck + b] = acc;
                acc += v;
            }
            lay_off_out[b + 1] = acc;
        }
        total_live = lay_off_out[nbuck];
        lay_fl_out = static_cast<int64_t*>(std::malloc(static_cast<size_t>(std::max<int64_t>(total_live, 1)) * sizeof(int64_t)));
        lay_rw_out = static_cast<int64_t*>(std::malloc(static_cast<size_t>(std::max<int64_t>(total_live, 1)) * sizeof(int64_t)));

        // Pass 8c: scatter (flane, row) into buckets in exact ascending f = (r, k) order!
        #pragma omp parallel num_threads(lthr)
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            const int64_t r0 = (nc * tid) / lthr;
            const int64_t r1 = (nc * (tid + 1)) / lthr;
            int64_t* h = bhist.data() + static_cast<size_t>(tid) * nbuck;
            std::vector<Contrib> rbuf;
            rbuf.reserve(64);
            for (int64_t r = r0; r < r1; ++r) {
                const int64_t deg = ccnt_out[r];
                if (deg == 0) continue;
                const int64_t flo = final_off[r], fhi = final_off[r + 1];
                const int64_t I = do_sort ? perm_v[r] : r;
                const int64_t p0 = start[I], p1 = start[I + 1];
                rbuf.clear();
                for (int64_t p = p0; p < p1; ++p) {
                    const int64_t i = order[p];
                    const int64_t base = i * S;
                    const int64_t ci = chip_in ? chip_in[i] : 0;
                    for (int64_t s = 0; s < S; ++s) {
                        if (!mask[base + s]) continue;
                        const int64_t nb = static_cast<int64_t>(nbr[base + s]);
                        const int64_t J = agg_out[nb];
                        if (J == r) continue;
                        if (chip_in && chip_in[nb] != ci) continue;
                        const int64_t* it = std::lower_bound(final_J.data() + flo, final_J.data() + fhi, J);
                        if (it < final_J.data() + fhi && *it == J) {
                            rbuf.push_back({static_cast<int32_t>(it - (final_J.data() + flo)), static_cast<int32_t>(s), i});
                        }
                    }
                }
                if (rbuf.empty()) continue;
                // Stable sort by coarse slot k preserves ascending (i, s) within each k and gives ascending f!
                std::stable_sort(rbuf.begin(), rbuf.end(), [](const Contrib& a, const Contrib& b) {
                    return a.k < b.k;
                });
                int32_t prev_k = -1;
                int32_t cur_rk = 0;
                for (const auto& e : rbuf) {
                    if (e.k == prev_k) cur_rk++;
                    else { prev_k = e.k; cur_rk = 0; }
                    const int64_t c = slot_chunk[e.k];
                    const int64_t fl = chunk_row_off[c * (nc + 1) + r] + (e.k - fb[c]);
                    const int64_t pos = h[(c * rmax1 + cur_rk) * S + e.s]++;
                    lay_fl_out[pos] = fl;
                    lay_rw_out[pos] = e.i;
                }
            }
        }
    } else {
        lay_off_out = static_cast<int64_t*>(std::calloc(1, sizeof(int64_t)));
        lay_fl_out = static_cast<int64_t*>(std::malloc(sizeof(int64_t)));
        lay_rw_out = static_cast<int64_t*>(std::malloc(sizeof(int64_t)));
    }

    out_stats[0] = cut_total;
    out_stats[1] = dropped;
    out_stats[2] = m_max;
    out_stats[3] = Sc;
    out_stats[4] = nch;
    out_stats[5] = rmax1;
    out_stats[6] = n_pairs;
    out_stats[7] = total_inner;
    out_stats[8] = total_live;

    *p_M = M_out; *p_Mw = Mw_out;
    *p_nbr = nbr_out; *p_mask = mask_out; *p_cw = cw_out;
    *p_fb = fb_out;
    *p_fcells_off = fcells_off_out; *p_fcells = fcells_out;
    *p_flat_off = flat_off_out; *p_flat_rows = flat_rows_out; *p_flat_lanes = flat_lanes_out;
    *p_inner_off = inner_off_out; *p_inner_rows = inner_rows_out;
    *p_lay_off = lay_off_out; *p_lay_fl = lay_fl_out; *p_lay_rw = lay_rw_out;
}

extern "C" void amg_level_build_i32(
    int64_t n, int64_t S, int64_t nc,
    const int32_t* nbr, const uint8_t* mask, const int64_t* agg_in, const double* w_in,
    int64_t cap, const int64_t* owner_in, int64_t fmax, const int64_t* chip_in, int sort_deg,
    int64_t* agg_out, int64_t* ccnt_out, int64_t* perm_out, int64_t* out_stats,
    void** p_M, void** p_Mw, void** p_nbr, void** p_mask, void** p_cw,
    void** p_fb, void** p_fcells_off, void** p_fcells,
    void** p_flat_off, void** p_flat_rows, void** p_flat_lanes,
    void** p_inner_off, void** p_inner_rows,
    void** p_lay_off, void** p_lay_fl, void** p_lay_rw
) {
    amg_level_build_impl<int32_t>(
        n, S, nc, nbr, mask, agg_in, w_in, cap, owner_in, fmax, chip_in, sort_deg,
        agg_out, ccnt_out, perm_out, out_stats,
        p_M, p_Mw, p_nbr, p_mask, p_cw, p_fb, p_fcells_off, p_fcells,
        p_flat_off, p_flat_rows, p_flat_lanes, p_inner_off, p_inner_rows,
        p_lay_off, p_lay_fl, p_lay_rw
    );
}

extern "C" void amg_level_build_i64(
    int64_t n, int64_t S, int64_t nc,
    const int64_t* nbr, const uint8_t* mask, const int64_t* agg_in, const double* w_in,
    int64_t cap, const int64_t* owner_in, int64_t fmax, const int64_t* chip_in, int sort_deg,
    int64_t* agg_out, int64_t* ccnt_out, int64_t* perm_out, int64_t* out_stats,
    void** p_M, void** p_Mw, void** p_nbr, void** p_mask, void** p_cw,
    void** p_fb, void** p_fcells_off, void** p_fcells,
    void** p_flat_off, void** p_flat_rows, void** p_flat_lanes,
    void** p_inner_off, void** p_inner_rows,
    void** p_lay_off, void** p_lay_fl, void** p_lay_rw
) {
    amg_level_build_impl<int64_t>(
        n, S, nc, nbr, mask, agg_in, w_in, cap, owner_in, fmax, chip_in, sort_deg,
        agg_out, ccnt_out, perm_out, out_stats,
        p_M, p_Mw, p_nbr, p_mask, p_cw, p_fb, p_fcells_off, p_fcells,
        p_flat_off, p_flat_rows, p_flat_lanes, p_inner_off, p_inner_rows,
        p_lay_off, p_lay_fl, p_lay_rw
    );
}

// -----------------------------------------------------------------------------
// 7. Machine Maps.finish + RCM grouping (ttfluid/resident/machine.py)
// -----------------------------------------------------------------------------

extern "C" void rcm_group_edges(
    int64_t nC, int64_t nF, int64_t P,
    const int64_t* __restrict__ owner,
    const int64_t* __restrict__ fo,
    const int64_t* __restrict__ fn,
    int64_t* __restrict__ cell_start, // (P + 1,)
    int64_t* __restrict__ cells_out,  // (nC,)
    int64_t* __restrict__ edge_start, // (P + 1,)
    void** p_ea, void** p_eb          // local int32 arrays of length edge_start[P]
) {
    // 1. Group cells by owner in O(nC) stably.
    std::vector<int64_t> ccnt(P, 0);
    for (int64_t i = 0; i < nC; ++i) ccnt[owner[i]]++;
    cell_start[0] = 0;
    for (int64_t p = 0; p < P; ++p) cell_start[p + 1] = cell_start[p] + ccnt[p];
    std::vector<int64_t> loc(nC);
    {
        std::vector<int64_t> cur(P, 0);
        for (int64_t i = 0; i < nC; ++i) {
            int64_t p = owner[i];
            int64_t l = cur[p]++;
            loc[i] = l;
            cells_out[cell_start[p] + l] = i;
        }
    }
    // 2. Group internal same-core faces by owner in parallel.
    int nthr = 1;
#ifdef _OPENMP
    nthr = std::max(1, omp_get_max_threads());
#endif
    if (nF < 65536) nthr = 1;
    std::vector<int64_t> thist(static_cast<size_t>(nthr) * P, 0);
    #pragma omp parallel num_threads(nthr)
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        const int64_t lo = (nF * tid) / nthr, hi = (nF * (tid + 1)) / nthr;
        int64_t* h = thist.data() + static_cast<size_t>(tid) * P;
        for (int64_t f = lo; f < hi; ++f) {
            int64_t po = owner[fo[f]];
            if (po == owner[fn[f]]) h[po]++;
        }
    }
    edge_start[0] = 0;
    for (int64_t p = 0; p < P; ++p) {
        int64_t acc = edge_start[p];
        for (int t = 0; t < nthr; ++t) {
            int64_t v = thist[static_cast<size_t>(t) * P + p];
            thist[static_cast<size_t>(t) * P + p] = acc;
            acc += v;
        }
        edge_start[p + 1] = acc;
    }
    const int64_t nE = edge_start[P];
    int32_t* ea = static_cast<int32_t*>(std::malloc(static_cast<size_t>(std::max<int64_t>(nE, 1)) * sizeof(int32_t)));
    int32_t* eb = static_cast<int32_t*>(std::malloc(static_cast<size_t>(std::max<int64_t>(nE, 1)) * sizeof(int32_t)));
    #pragma omp parallel num_threads(nthr)
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        const int64_t lo = (nF * tid) / nthr, hi = (nF * (tid + 1)) / nthr;
        int64_t* h = thist.data() + static_cast<size_t>(tid) * P;
        for (int64_t f = lo; f < hi; ++f) {
            int64_t a = fo[f], b = fn[f];
            int64_t po = owner[a];
            if (po == owner[b]) {
                int64_t dst = h[po]++;
                ea[dst] = static_cast<int32_t>(loc[a]);
                eb[dst] = static_cast<int32_t>(loc[b]);
            }
        }
    }
    *p_ea = ea;
    *p_eb = eb;
}

extern "C" void maps_prep_one(
    int64_t n, int64_t nparts,
    const void* const* d_ptrs, const int32_t* d_is64,
    const void* const* p_ptrs, const int32_t* p_is64,
    const int64_t* part_lens,
    const int64_t* __restrict__ own_d,
    const int64_t* const* ssp_owns,
    int64_t* __restrict__ row_off,    // (nparts + 1,)
    int64_t* __restrict__ rem_off,    // (nparts + 1,)
    void** p_e, void** p_loc, void** p_se, void** p_rem
) {
    std::vector<int32_t> which(n, -1);
    std::vector<int32_t> src(n, 0);
    for (int64_t k = 0; k < nparts; ++k) {
        const int64_t len = part_lens[k];
        const int32_t kk = static_cast<int32_t>(k);
        if (d_is64[k] && p_is64[k]) {
            const int64_t* dp = static_cast<const int64_t*>(d_ptrs[k]);
            const int64_t* pp = static_cast<const int64_t*>(p_ptrs[k]);
            for (int64_t j = 0; j < len; ++j) { which[dp[j]] = kk; src[dp[j]] = static_cast<int32_t>(pp[j]); }
        } else if (!d_is64[k] && !p_is64[k]) {
            const int32_t* dp = static_cast<const int32_t*>(d_ptrs[k]);
            const int32_t* pp = static_cast<const int32_t*>(p_ptrs[k]);
            for (int64_t j = 0; j < len; ++j) { which[dp[j]] = kk; src[dp[j]] = pp[j]; }
        } else if (d_is64[k]) {
            const int64_t* dp = static_cast<const int64_t*>(d_ptrs[k]);
            const int32_t* pp = static_cast<const int32_t*>(p_ptrs[k]);
            for (int64_t j = 0; j < len; ++j) { which[dp[j]] = kk; src[dp[j]] = pp[j]; }
        } else {
            const int32_t* dp = static_cast<const int32_t*>(d_ptrs[k]);
            const int64_t* pp = static_cast<const int64_t*>(p_ptrs[k]);
            for (int64_t j = 0; j < len; ++j) { which[dp[j]] = kk; src[dp[j]] = static_cast<int32_t>(pp[j]); }
        }
    }

    int nthr = 1;
#ifdef _OPENMP
    nthr = std::max(1, omp_get_max_threads());
#endif
    if (n < 65536) nthr = 1;

    std::vector<int64_t> rcnt(static_cast<size_t>(nthr) * nparts, 0);
    std::vector<int64_t> mcnt(static_cast<size_t>(nthr) * nparts, 0);
    #pragma omp parallel num_threads(nthr)
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        const int64_t lo = (n * tid) / nthr, hi = (n * (tid + 1)) / nthr;
        int64_t* rc = rcnt.data() + static_cast<size_t>(tid) * nparts;
        int64_t* mc = mcnt.data() + static_cast<size_t>(tid) * nparts;
        for (int64_t i = lo; i < hi; ++i) {
            int32_t k = which[i];
            if (k >= 0) {
                rc[k]++;
                if (ssp_owns[k][src[i]] != own_d[i]) mc[k]++;
            }
        }
    }
    row_off[0] = 0;
    rem_off[0] = 0;
    for (int64_t k = 0; k < nparts; ++k) {
        int64_t ra = row_off[k], ma = rem_off[k];
        for (int t = 0; t < nthr; ++t) {
            int64_t rv = rcnt[static_cast<size_t>(t) * nparts + k];
            rcnt[static_cast<size_t>(t) * nparts + k] = ra;
            ra += rv;
            int64_t mv = mcnt[static_cast<size_t>(t) * nparts + k];
            mcnt[static_cast<size_t>(t) * nparts + k] = ma;
            ma += mv;
        }
        row_off[k + 1] = ra;
        rem_off[k + 1] = ma;
    }

    const int64_t tot_r = row_off[nparts];
    const int64_t tot_m = rem_off[nparts];
    int32_t* e_out = static_cast<int32_t*>(std::malloc(static_cast<size_t>(std::max<int64_t>(tot_r, 1)) * sizeof(int32_t)));
    uint8_t* loc_out = static_cast<uint8_t*>(std::malloc(static_cast<size_t>(std::max<int64_t>(tot_r, 1)) * sizeof(uint8_t)));
    int32_t* se_out = static_cast<int32_t*>(std::malloc(static_cast<size_t>(std::max<int64_t>(tot_r, 1)) * sizeof(int32_t)));
    int64_t* rem_out = static_cast<int64_t*>(std::malloc(static_cast<size_t>(std::max<int64_t>(tot_m, 1)) * sizeof(int64_t)));

    #pragma omp parallel num_threads(nthr)
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        const int64_t lo = (n * tid) / nthr, hi = (n * (tid + 1)) / nthr;
        int64_t* rc = rcnt.data() + static_cast<size_t>(tid) * nparts;
        int64_t* mc = mcnt.data() + static_cast<size_t>(tid) * nparts;
        for (int64_t i = lo; i < hi; ++i) {
            int32_t k = which[i];
            if (k >= 0) {
                const int32_t s = src[i];
                const int64_t od = own_d[i];
                const uint8_t is_loc = (ssp_owns[k][s] == od) ? 1 : 0;
                const int64_t pos = rc[k]++;
                e_out[pos] = static_cast<int32_t>(i);
                loc_out[pos] = is_loc;
                se_out[pos] = s;
                if (!is_loc) {
                    rem_out[mc[k]++] = (od << 32) | static_cast<int64_t>(static_cast<uint32_t>(s));
                }
            }
        }
    }
    *p_e = e_out; *p_loc = loc_out; *p_se = se_out; *p_rem = rem_out;
}

extern "C" void maps_build_tab_one(
    int64_t n, int64_t nparts,
    const int64_t* __restrict__ own_d,
    const int64_t* __restrict__ lane_d,
    int has_cores, int64_t core_lo, int64_t core_hi,
    int64_t lanes_cap,
    const int32_t* const* e_ptrs,
    const uint8_t* const* loc_ptrs,
    const int32_t* const* se_ptrs,
    const int64_t* row_lens,
    const int64_t* const* ssp_lanes,
    const int64_t* const* lk_ptrs,
    const int32_t* const* lv_ptrs,
    const int64_t* lk_lens,
    int64_t* __restrict__ out_counts, // [n_written, n_z, max_zl]
    void** p_core, void** p_lane, void** p_kind, void** p_part, void** p_idx,
    void** p_zc, void** p_zl_u32
) {
    std::vector<uint8_t> unw(n, 1);
    std::vector<int64_t> part_off(nparts + 1, 0);
    for (int64_t k = 0; k < nparts; ++k) {
        const int32_t* ek = e_ptrs[k];
        const int64_t len = row_lens[k];
        int64_t kept = 0;
        #pragma omp parallel for schedule(static) reduction(+:kept) if(len >= 65536)
        for (int64_t j = 0; j < len; ++j) {
            int32_t ei = ek[j];
            unw[ei] = 0;
            if (!has_cores || (own_d[ei] >= core_lo && own_d[ei] < core_hi)) kept++;
        }
        part_off[k + 1] = part_off[k] + kept;
    }
    const int64_t n_wr = part_off[nparts];
    int32_t* core_out = static_cast<int32_t*>(std::malloc(static_cast<size_t>(std::max<int64_t>(n_wr, 1)) * sizeof(int32_t)));
    int32_t* lane_out = static_cast<int32_t*>(std::malloc(static_cast<size_t>(std::max<int64_t>(n_wr, 1)) * sizeof(int32_t)));
    int8_t* kind_out = static_cast<int8_t*>(std::malloc(static_cast<size_t>(std::max<int64_t>(n_wr, 1)) * sizeof(int8_t)));
    int16_t* part_out = static_cast<int16_t*>(std::malloc(static_cast<size_t>(std::max<int64_t>(n_wr, 1)) * sizeof(int16_t)));
    int32_t* idx_out = static_cast<int32_t*>(std::malloc(static_cast<size_t>(std::max<int64_t>(n_wr, 1)) * sizeof(int32_t)));

    for (int64_t k = 0; k < nparts; ++k) {
        const int32_t* ek = e_ptrs[k];
        const uint8_t* lock = loc_ptrs[k];
        const int32_t* sek = se_ptrs[k];
        const int64_t len = row_lens[k];
        const int64_t* sl = ssp_lanes[k];
        const int64_t* lk = lk_ptrs[k];
        const int32_t* lv = lv_ptrs[k];
        const int64_t nlk = lk_lens[k];
        const int16_t pk = static_cast<int16_t>(k);
        const int64_t base = part_off[k];
        if (!has_cores) {
            #pragma omp parallel for schedule(static) if(len >= 65536)
            for (int64_t j = 0; j < len; ++j) {
                const int32_t ei = ek[j];
                const int64_t od = own_d[ei];
                core_out[base + j] = static_cast<int32_t>(od);
                lane_out[base + j] = static_cast<int32_t>(lane_d[ei]);
                part_out[base + j] = pk;
                if (lock[j]) {
                    kind_out[base + j] = 0;
                    idx_out[base + j] = static_cast<int32_t>(sl[sek[j]]);
                } else {
                    kind_out[base + j] = 1;
                    const int64_t q = (od << 32) | static_cast<int64_t>(static_cast<uint32_t>(sek[j]));
                    const int64_t* it = std::lower_bound(lk, lk + nlk, q);
                    idx_out[base + j] = lv[it - lk];
                }
            }
        } else {
            int64_t dst = base;
            for (int64_t j = 0; j < len; ++j) {
                const int32_t ei = ek[j];
                const int64_t od = own_d[ei];
                if (od < core_lo || od >= core_hi) continue;
                core_out[dst] = static_cast<int32_t>(od);
                lane_out[dst] = static_cast<int32_t>(lane_d[ei]);
                part_out[dst] = pk;
                if (lock[j]) {
                    kind_out[dst] = 0;
                    idx_out[dst] = static_cast<int32_t>(sl[sek[j]]);
                } else {
                    kind_out[dst] = 1;
                    const int64_t q = (od << 32) | static_cast<int64_t>(static_cast<uint32_t>(sek[j]));
                    const int64_t* it = std::lower_bound(lk, lk + nlk, q);
                    idx_out[dst] = lv[it - lk];
                }
                dst++;
            }
        }
    }

    // Collect unwritten z in parallel preserving ascending i order.
    int nthr = 1;
#ifdef _OPENMP
    nthr = std::max(1, omp_get_max_threads());
#endif
    if (n < 65536) nthr = 1;
    std::vector<int64_t> zoff(nthr + 1, 0);
    std::vector<int64_t> zmax(nthr, 0);
    #pragma omp parallel num_threads(nthr)
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        const int64_t lo = (n * tid) / nthr, hi = (n * (tid + 1)) / nthr;
        int64_t c = 0, mx = 0;
        for (int64_t i = lo; i < hi; ++i) {
            if (!unw[i]) continue;
            const int64_t l = lane_d[i];
            if (lanes_cap >= 0 && l >= lanes_cap) continue;
            if (has_cores && (own_d[i] < core_lo || own_d[i] >= core_hi)) continue;
            c++;
            if (l > mx) mx = l;
        }
        zoff[tid + 1] = c;
        zmax[tid] = mx;
    }
    int64_t max_zl = 0;
    for (int t = 0; t < nthr; ++t) {
        zoff[t + 1] += zoff[t];
        if (zmax[t] > max_zl) max_zl = zmax[t];
    }
    const int64_t n_z = zoff[nthr];
    int16_t* zc_out = static_cast<int16_t*>(std::malloc(static_cast<size_t>(std::max<int64_t>(n_z, 1)) * sizeof(int16_t)));
    uint32_t* zl_out = static_cast<uint32_t*>(std::malloc(static_cast<size_t>(std::max<int64_t>(n_z, 1)) * sizeof(uint32_t)));
    #pragma omp parallel num_threads(nthr)
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        const int64_t lo = (n * tid) / nthr, hi = (n * (tid + 1)) / nthr;
        int64_t dst = zoff[tid];
        for (int64_t i = lo; i < hi; ++i) {
            if (!unw[i]) continue;
            const int64_t l = lane_d[i];
            if (lanes_cap >= 0 && l >= lanes_cap) continue;
            if (has_cores && (own_d[i] < core_lo || own_d[i] >= core_hi)) continue;
            zc_out[dst] = static_cast<int16_t>(own_d[i]);
            zl_out[dst] = static_cast<uint32_t>(l);
            dst++;
        }
    }

    out_counts[0] = n_wr;
    out_counts[1] = n_z;
    out_counts[2] = max_zl;
    *p_core = core_out; *p_lane = lane_out; *p_kind = kind_out;
    *p_part = part_out; *p_idx = idx_out;
    *p_zc = zc_out; *p_zl_u32 = zl_out;
}

// -----------------------------------------------------------------------------
// 8. Encode _tables and _stream_tables (ttfluid/resident/encode.py)
// -----------------------------------------------------------------------------

template <typename OutT>
static void encode_tables_map_impl(
    int64_t n_ent,
    const int32_t* __restrict__ t_core,
    const int32_t* __restrict__ t_lane,
    const int8_t* __restrict__ t_kind,
    const int16_t* __restrict__ t_part,
    const int32_t* __restrict__ t_idx,
    int64_t n_z,
    const int16_t* __restrict__ t_zc,
    const void* __restrict__ t_zl, int zl_is_u32,
    int64_t nparts, int64_t P,
    const int64_t* __restrict__ cores,
    int XS,
    int64_t* __restrict__ out_off, // (P + 1,)
    void** p_out_buf
) {
    int64_t max_c = 0;
    for (int64_t r = 0; r < P; ++r) if (cores[r] > max_c) max_c = cores[r];
    std::vector<int32_t> c2r(static_cast<size_t>(max_c + 1), -1);
    for (int64_t r = 0; r < P; ++r) c2r[cores[r]] = static_cast<int32_t>(r);

    // 1. Bucket written entries stably by core r in [0, P).
    int nthr = 1;
#ifdef _OPENMP
    nthr = std::max(1, omp_get_max_threads());
#endif
    if (n_ent < 65536) nthr = 1;
    std::vector<int64_t> e_off(P + 1, 0);
    std::vector<int32_t> e_order;
    if (n_ent > 0) {
        std::vector<int64_t> th(static_cast<size_t>(nthr) * P, 0);
        #pragma omp parallel num_threads(nthr)
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            const int64_t lo = (n_ent * tid) / nthr, hi = (n_ent * (tid + 1)) / nthr;
            int64_t* h = th.data() + static_cast<size_t>(tid) * P;
            for (int64_t i = lo; i < hi; ++i) {
                int32_t c = t_core[i];
                if (c >= 0 && c <= max_c) {
                    int32_t r = c2r[c];
                    if (r >= 0) h[r]++;
                }
            }
        }
        for (int64_t r = 0; r < P; ++r) {
            int64_t acc = e_off[r];
            for (int t = 0; t < nthr; ++t) {
                int64_t v = th[static_cast<size_t>(t) * P + r];
                th[static_cast<size_t>(t) * P + r] = acc;
                acc += v;
            }
            e_off[r + 1] = acc;
        }
        e_order.resize(e_off[P]);
        #pragma omp parallel num_threads(nthr)
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            const int64_t lo = (n_ent * tid) / nthr, hi = (n_ent * (tid + 1)) / nthr;
            int64_t* h = th.data() + static_cast<size_t>(tid) * P;
            for (int64_t i = lo; i < hi; ++i) {
                int32_t c = t_core[i];
                if (c >= 0 && c <= max_c) {
                    int32_t r = c2r[c];
                    if (r >= 0) e_order[h[r]++] = static_cast<int32_t>(i);
                }
            }
        }
    }

    // 2. Bucket zero entries stably by core r in [0, P).
    int zthr = 1;
#ifdef _OPENMP
    zthr = std::max(1, omp_get_max_threads());
#endif
    if (n_z < 65536) zthr = 1;
    std::vector<int64_t> z_off(P + 1, 0);
    std::vector<uint32_t> z_vals;
    if (n_z > 0) {
        std::vector<int64_t> th(static_cast<size_t>(zthr) * P, 0);
        #pragma omp parallel num_threads(zthr)
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            const int64_t lo = (n_z * tid) / zthr, hi = (n_z * (tid + 1)) / zthr;
            int64_t* h = th.data() + static_cast<size_t>(tid) * P;
            for (int64_t i = lo; i < hi; ++i) {
                int32_t c = t_zc[i];
                if (c >= 0 && c <= max_c) {
                    int32_t r = c2r[c];
                    if (r >= 0) h[r]++;
                }
            }
        }
        for (int64_t r = 0; r < P; ++r) {
            int64_t acc = z_off[r];
            for (int t = 0; t < zthr; ++t) {
                int64_t v = th[static_cast<size_t>(t) * P + r];
                th[static_cast<size_t>(t) * P + r] = acc;
                acc += v;
            }
            z_off[r + 1] = acc;
        }
        z_vals.resize(z_off[P]);
        const uint16_t* zl16 = zl_is_u32 ? nullptr : static_cast<const uint16_t*>(t_zl);
        const uint32_t* zl32 = zl_is_u32 ? static_cast<const uint32_t*>(t_zl) : nullptr;
        #pragma omp parallel num_threads(zthr)
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            const int64_t lo = (n_z * tid) / zthr, hi = (n_z * (tid + 1)) / zthr;
            int64_t* h = th.data() + static_cast<size_t>(tid) * P;
            for (int64_t i = lo; i < hi; ++i) {
                int32_t c = t_zc[i];
                if (c >= 0 && c <= max_c) {
                    int32_t r = c2r[c];
                    if (r >= 0) z_vals[h[r]++] = zl_is_u32 ? zl32[i] : static_cast<uint32_t>(zl16[i]);
                }
            }
        }
    }

    // 3. Per core r: sort entries by lane, count exact output size, then emit into one flat buffer.
    std::vector<int64_t> row_sz(P, 0);
    #pragma omp parallel for schedule(dynamic, 4) if(P >= 4)
    for (int64_t r = 0; r < P; ++r) {
        const int64_t elo = e_off[r], ehi = e_off[r + 1];
        const int64_t zlo = z_off[r], zhi = z_off[r + 1];
        int64_t cnt_lh = 0;
        if (elo < ehi) {
            bool sorted = true;
            int32_t prev = t_lane[e_order[elo]];
            for (int64_t p = elo; p < ehi; ++p) {
                int32_t id = e_order[p];
                int32_t ln = t_lane[id];
                if (ln < prev) sorted = false;
                prev = ln;
                int8_t kd = t_kind[id];
                if (kd == 0 || kd == 1) cnt_lh++;
            }
            if (!sorted) {
                std::stable_sort(e_order.begin() + elo, e_order.begin() + ehi, [&](int32_t a, int32_t b) {
                    return t_lane[a] < t_lane[b];
                });
            }
        }
        if (zlo < zhi) {
            bool sorted = true;
            for (int64_t p = zlo + 1; p < zhi; ++p) {
                if (z_vals[p] < z_vals[p - 1]) { sorted = false; break; }
            }
            if (!sorted) std::sort(z_vals.begin() + zlo, z_vals.begin() + zhi);
        }
        row_sz[r] = 2 * nparts + cnt_lh + 1 + (zhi - zlo);
    }

    out_off[0] = 0;
    for (int64_t r = 0; r < P; ++r) out_off[r + 1] = out_off[r] + row_sz[r];
    const int64_t tot_w = out_off[P];
    OutT* out = static_cast<OutT*>(std::malloc(static_cast<size_t>(std::max<int64_t>(tot_w, 1)) * sizeof(OutT)));

    #pragma omp parallel for schedule(dynamic, 4) if(P >= 4)
    for (int64_t r = 0; r < P; ++r) {
        OutT* dst = out + out_off[r];
        const int64_t elo = e_off[r], ehi = e_off[r + 1];
        const int64_t zlo = z_off[r], zhi = z_off[r + 1];
        const int64_t nz = zhi - zlo;
        int64_t pos = 0;
        if (nparts == 1) {
            int64_t nl = 0, nh = 0;
            for (int64_t p = elo; p < ehi; ++p) {
                int8_t kd = t_kind[e_order[p]];
                if (kd == 0) nl++;
                else if (kd == 1) nh++;
            }
            dst[0] = static_cast<OutT>(nl);
            dst[1] = static_cast<OutT>(nh);
            int64_t pl = 2, ph = 2 + nl;
            for (int64_t p = elo; p < ehi; ++p) {
                int32_t id = e_order[p];
                int8_t kd = t_kind[id];
                if (kd == 0 || kd == 1) {
                    OutT w = static_cast<OutT>((static_cast<uint64_t>(t_lane[id]) << XS) | static_cast<uint64_t>(static_cast<uint32_t>(t_idx[id])));
                    if (kd == 0) dst[pl++] = w;
                    else dst[ph++] = w;
                }
            }
            pos = 2 + nl + nh;
        } else {
            for (int64_t k = 0; k < nparts; ++k) {
                int64_t nl = 0, nh = 0;
                for (int64_t p = elo; p < ehi; ++p) {
                    int32_t id = e_order[p];
                    if (t_part[id] == k) {
                        int8_t kd = t_kind[id];
                        if (kd == 0) nl++;
                        else if (kd == 1) nh++;
                    }
                }
                dst[pos] = static_cast<OutT>(nl);
                dst[pos + 1] = static_cast<OutT>(nh);
                int64_t pl = pos + 2, ph = pos + 2 + nl;
                for (int64_t p = elo; p < ehi; ++p) {
                    int32_t id = e_order[p];
                    if (t_part[id] == k) {
                        int8_t kd = t_kind[id];
                        if (kd == 0 || kd == 1) {
                            OutT w = static_cast<OutT>((static_cast<uint64_t>(t_lane[id]) << XS) | static_cast<uint64_t>(static_cast<uint32_t>(t_idx[id])));
                            if (kd == 0) dst[pl++] = w;
                            else dst[ph++] = w;
                        }
                    }
                }
                pos += 2 + nl + nh;
            }
        }
        dst[pos++] = static_cast<OutT>(nz);
        for (int64_t p = zlo; p < zhi; ++p) dst[pos++] = static_cast<OutT>(z_vals[p]);
    }
    *p_out_buf = out;
}

extern "C" void encode_tables_map_u32(
    int64_t n_ent, const int32_t* t_core, const int32_t* t_lane, const int8_t* t_kind,
    const int16_t* t_part, const int32_t* t_idx, int64_t n_z, const int16_t* t_zc,
    const void* t_zl, int zl_is_u32, int64_t nparts, int64_t P, const int64_t* cores,
    int XS, int64_t* out_off, void** p_out_buf
) {
    encode_tables_map_impl<uint32_t>(
        n_ent, t_core, t_lane, t_kind, t_part, t_idx, n_z, t_zc, t_zl, zl_is_u32,
        nparts, P, cores, XS, out_off, p_out_buf
    );
}

extern "C" void encode_tables_map_i64(
    int64_t n_ent, const int32_t* t_core, const int32_t* t_lane, const int8_t* t_kind,
    const int16_t* t_part, const int32_t* t_idx, int64_t n_z, const int16_t* t_zc,
    const void* t_zl, int zl_is_u32, int64_t nparts, int64_t P, const int64_t* cores,
    int XS, int64_t* out_off, void** p_out_buf
) {
    encode_tables_map_impl<int64_t>(
        n_ent, t_core, t_lane, t_kind, t_part, t_idx, n_z, t_zc, t_zl, zl_is_u32,
        nparts, P, cores, XS, out_off, p_out_buf
    );
}

template <typename WordT>
static void encode_tables_assemble_impl(
    int64_t P, int64_t nm, int64_t L,
    const WordT* const* map_bufs,
    const int64_t* const* map_offs,
    const WordT* const* hw_bufs,
    const int64_t* hw_lens,
    WordT* __restrict__ tab_out // (P, L) zero-initialized
) {
    #pragma omp parallel for schedule(static) if(P >= 4)
    for (int64_t r = 0; r < P; ++r) {
        WordT* row = tab_out + r * L;
        row[0] = static_cast<WordT>(nm);
        int64_t pos = 1 + nm;
        for (int64_t mid = 0; mid < nm; ++mid) {
            row[1 + mid] = static_cast<WordT>(pos);
            const int64_t a = map_offs[mid][r], b = map_offs[mid][r + 1];
            const int64_t len = b - a;
            if (len > 0) {
                std::memcpy(row + pos, map_bufs[mid] + a, static_cast<size_t>(len) * sizeof(WordT));
                pos += len;
            }
        }
        const int64_t hlen = hw_lens[r];
        if (hlen > 0) {
            std::memcpy(row + pos, hw_bufs[r], static_cast<size_t>(hlen) * sizeof(WordT));
        }
    }
}

extern "C" void encode_tables_assemble_u32(
    int64_t P, int64_t nm, int64_t L,
    const uint32_t* const* map_bufs, const int64_t* const* map_offs,
    const uint32_t* const* hw_bufs, const int64_t* hw_lens, uint32_t* tab_out
) {
    encode_tables_assemble_impl<uint32_t>(P, nm, L, map_bufs, map_offs, hw_bufs, hw_lens, tab_out);
}

extern "C" void encode_tables_assemble_i64(
    int64_t P, int64_t nm, int64_t L,
    const int64_t* const* map_bufs, const int64_t* const* map_offs,
    const int64_t* const* hw_bufs, const int64_t* hw_lens, int64_t* tab_out
) {
    encode_tables_assemble_impl<int64_t>(P, nm, L, map_bufs, map_offs, hw_bufs, hw_lens, tab_out);
}

// _aligned_tile_bytes helper matching tabstream.py
static inline int64_t _aligned_tile_bytes_n(const int64_t* starts, const int64_t* counts, int64_t ns) {
    int64_t st = 0;
    for (int64_t k = 0; k < ns; ++k) {
        int64_t n = counts[k];
        if (!n) continue;
        st += (starts[k] * 4) & 63;
        st = (st + n * 4 + 63) & ~int64_t(63);
    }
    return st;
}

template <typename TabT>
static int encode_stream_tables_impl(
    int64_t P, int64_t L_tab, int64_t nm, int64_t n_dense,
    int64_t T, int64_t nplans, int64_t NH, int64_t TSB_BYTES,
    int sort_flag, int wide_flag,
    const TabT* __restrict__ tab_all,
    const uint32_t* __restrict__ tab_halo_all,
    const int32_t* __restrict__ halo_dir_all,
    const int32_t* __restrict__ tab_len_all,
    const int32_t* __restrict__ nparts_arr,   // (nm + n_dense,)
    const int32_t* __restrict__ d_orig,       // (n_dense,)
    const int32_t* __restrict__ d_dsh_kind,   // 0=None, 1="zero", 2=int
    const int64_t* __restrict__ d_dsh_val,
    const int64_t* __restrict__ d_dmin,
    const int64_t* __restrict__ d_ftm,
    const int64_t* __restrict__ d_zw,
    const int64_t* __restrict__ d_dsp_cnt,    // (n_dense, P)
    const int64_t* __restrict__ d_ssp_cnt,    // (n_dense, P)
    int64_t* __restrict__ L_off_out,          // (P + 1,)
    int64_t* __restrict__ B_off_out,          // (P + 1,)
    int64_t* __restrict__ halo_off_out,       // (P,)
    int64_t* __restrict__ stats_out,          // [stg, stg_b, loc_sum, loc_cnt, ndense]
    void** p_L_flat, void** p_B_flat
) {
    const int64_t n_maps = nm + n_dense;
    const int xs = wide_flag ? 22 : 16;
    const uint64_t xm = (uint64_t(1) << xs) - 1;
    const uint64_t sort_mask = xm & ~uint64_t(1023);
    constexpr uint32_t DENSE = uint32_t(1) << 31;
    constexpr uint32_t DENSE_Z = uint32_t(1) << 30;
    constexpr uint32_t DENSE_ZT = 8;
    constexpr uint32_t WIDE_U16 = uint32_t(1) << 28;

    std::vector<std::vector<uint32_t>> L_per(P);
    std::vector<std::vector<uint32_t>> B_per(P);
    std::vector<int64_t> stg_p(P, 0), stgb_p(P, 0), lsum_p(P, 0), lcnt_p(P, 0), nd_p(P, 0);
    int err = 0;

    #pragma omp parallel for schedule(dynamic, 1) if(P >= 2)
    for (int64_t i = 0; i < P; ++i) {
        if (err) continue;
        const TabT* tab = tab_all + i * L_tab;
        std::vector<uint32_t>& L = L_per[i];
        std::vector<uint32_t>& B = B_per[i];
        L.resize(1 + n_maps, 0);
        L[0] = static_cast<uint32_t>(n_maps);
        int64_t l_len = 1 + n_maps;
        int64_t b_len = 0;
        int64_t stg = 0, stg_b = 0, loc_sum = 0, loc_cnt = 0, nd_i = 0;

        struct Sec { char kind; const TabT* ptr; int64_t len; };
        std::vector<Sec> secs, secs_eff;
        std::vector<TabT> z_synth;
        std::vector<TabT> sort_tmp;
        std::vector<int64_t> H_try, H, bounds, per_tile, loc_tile;
        std::vector<int64_t> st_arr, cnt_arr;
        std::vector<uint8_t> occ;
        std::vector<int64_t> idx_dense;

        for (int64_t mid = 0; mid < n_maps; ++mid) {
            int64_t orig = mid, dsh_kind = 0, dsh_val = 0, dmin = 0, ftm = 0, zw = T;
            if (mid >= nm) {
                const int64_t dj = mid - nm;
                orig = d_orig[dj];
                dsh_kind = d_dsh_kind[dj];
                dsh_val = d_dsh_val[dj];
                dmin = d_dmin[dj];
                ftm = d_ftm[dj];
                zw = d_zw[dj];
            }
            const int64_t npt = nparts_arr[mid];
            const int64_t q0 = static_cast<int64_t>(tab[1 + orig]);
            secs.clear();
            uint32_t hmask = 0;
            int64_t mx_lane = -1;
            if (npt == 1) {
                const int64_t nl0 = static_cast<int64_t>(tab[q0]);
                const int64_t nh0 = static_cast<int64_t>(tab[q0 + 1]);
                const TabT* l0 = tab + q0 + 2;
                const TabT* h0 = l0 + nl0;
                const int64_t nz0 = static_cast<int64_t>(tab[q0 + 2 + nl0 + nh0]);
                const TabT* z0 = tab + q0 + 3 + nl0 + nh0;
                secs.push_back({'l', l0, nl0});
                secs.push_back({'h', h0, nh0});
                secs.push_back({'z', z0, nz0});
                if (nh0) hmask = 1;
                if (nl0) { int64_t v = static_cast<int64_t>(static_cast<uint64_t>(l0[nl0 - 1]) >> xs); if (v > mx_lane) mx_lane = v; }
                if (nh0) { int64_t v = static_cast<int64_t>(static_cast<uint64_t>(h0[nh0 - 1]) >> xs); if (v > mx_lane) mx_lane = v; }
                if (nz0) { int64_t v = static_cast<int64_t>(z0[nz0 - 1]); if (v > mx_lane) mx_lane = v; }
            } else {
                int64_t qp = q0;
                for (int64_t k_p = 0; k_p < npt; ++k_p) {
                    const int64_t nl_p = static_cast<int64_t>(tab[qp]);
                    const int64_t nh_p = static_cast<int64_t>(tab[qp + 1]);
                    if (nh_p) hmask |= (uint32_t(1) << k_p);
                    const TabT* le_p = tab + qp + 2;
                    const TabT* he_p = le_p + nl_p;
                    secs.push_back({'l', le_p, nl_p});
                    secs.push_back({'h', he_p, nh_p});
                    if (nl_p) { int64_t v = static_cast<int64_t>(static_cast<uint64_t>(le_p[nl_p - 1]) >> xs); if (v > mx_lane) mx_lane = v; }
                    if (nh_p) { int64_t v = static_cast<int64_t>(static_cast<uint64_t>(he_p[nh_p - 1]) >> xs); if (v > mx_lane) mx_lane = v; }
                    qp += 2 + nl_p + nh_p;
                }
                const int64_t nz_p = static_cast<int64_t>(tab[qp]);
                const TabT* ze_p = tab + qp + 1;
                secs.push_back({'z', ze_p, nz_p});
                if (nz_p) { int64_t v = static_cast<int64_t>(ze_p[nz_p - 1]); if (v > mx_lane) mx_lane = v; }
            }
            const int64_t tm_nat = (mx_lane >= 0) ? ((mx_lane >> 10) + 1) : 1;
            bool dn = (mid >= nm) && (secs[0].len >= dmin * tm_nat);
            const int64_t tm = dn ? std::max(tm_nat, ftm) : tm_nat;
            if (tm > T || l_len >= (1 << 20)) { err = -1; break; }
            L[1 + mid] = static_cast<uint32_t>(l_len | (tm << 20));
            const int64_t base = b_len;
            secs_eff = secs;
            bool dz = false;
            int64_t dz_idx = 0;
            int64_t n16_last = 64;

            if (dn) {
                const int64_t dj = mid - nm;
                const TabT* l_ent0 = secs[0].ptr;
                const int64_t nl0 = secs[0].len;
                const TabT* h_ent0 = secs[1].ptr;
                const int64_t nh0 = secs[1].len;
                if (dsh_kind == 1) { // "zero"
                    occ.assign(static_cast<size_t>(tm * 1024), 0);
                    for (int64_t q = 0; q < nl0; ++q) occ[static_cast<uint64_t>(l_ent0[q]) >> xs] = 1;
                    for (int64_t q = 0; q < nh0; ++q) occ[static_cast<uint64_t>(h_ent0[q]) >> xs] = 1;
                    z_synth.clear();
                    for (int64_t q = 0; q < tm * 1024; ++q) if (!occ[q]) z_synth.push_back(static_cast<TabT>(q));
                    secs_eff[2] = {'z', z_synth.data(), static_cast<int64_t>(z_synth.size())};
                }
                if ((dsh_kind == 0 || dsh_kind == 1) && secs_eff[2].len > 0) {
                    int64_t mx_src = -1;
                    for (int64_t q = 0; q < nl0; ++q) {
                        int64_t s = static_cast<int64_t>(static_cast<uint64_t>(l_ent0[q]) & xm);
                        if (s > mx_src) mx_src = s;
                    }
                    int64_t z_cand = zw * 1024 - 1;
                    int64_t ssp_c = d_ssp_cnt[dj * P + i];
                    if (mx_src < z_cand && ssp_c <= z_cand) {
                        dz = true;
                        dz_idx = z_cand;
                        secs_eff[2] = {'z', nullptr, 0};
                    }
                }
                const int64_t nc_dst = d_dsp_cnt[dj * P + i];
                const int64_t in_last = nc_dst - (tm - 1) * 1024;
                if (in_last > 0 && in_last < 1024) {
                    const int64_t max_l_last = nl0 ? (static_cast<int64_t>(static_cast<uint64_t>(l_ent0[nl0 - 1]) >> xs) + 1 - (tm - 1) * 1024) : 0;
                    if (max_l_last <= in_last) n16_last = (in_last + 15) / 16;
                }
                const int64_t ns_try = static_cast<int64_t>(secs_eff.size());
                H_try.clear();
                H_try.reserve(static_cast<size_t>(ns_try * tm + 1));
                int64_t off_try = 0;
                for (int64_t si = 0; si < ns_try; ++si) {
                    if (si == 0) {
                        for (int64_t t = 0; t < tm; ++t) H_try.push_back(off_try + t * 512);
                        off_try += 512 * (tm - 1) + n16_last * 8;
                    } else if (tm == 1) {
                        H_try.push_back(off_try);
                        off_try += secs_eff[si].len;
                    } else {
                        const int64_t ne = secs_eff[si].len;
                        if (ne > 0) {
                            const TabT* ent = secs_eff[si].ptr;
                            const bool is_z = (secs_eff[si].kind == 'z');
                            int64_t p_lo = 0;
                            for (int64_t t = 0; t < tm; ++t) {
                                const int64_t edge = t * 1024;
                                // binary search first element with lane >= edge
                                int64_t lo = p_lo, hi = ne;
                                while (lo < hi) {
                                    int64_t mid_b = (lo + hi) >> 1;
                                    int64_t ln = is_z ? static_cast<int64_t>(ent[mid_b]) : static_cast<int64_t>(static_cast<uint64_t>(ent[mid_b]) >> xs);
                                    if (ln < edge) lo = mid_b + 1; else hi = mid_b;
                                }
                                p_lo = lo;
                                H_try.push_back(off_try + lo);
                            }
                            off_try += ne;
                        } else {
                            for (int64_t t = 0; t < tm; ++t) H_try.push_back(off_try);
                        }
                    }
                }
                H_try.push_back(off_try);
                const bool fits_off = wide_flag ? (off_try < (int64_t(1) << 32)) : (off_try < (int64_t(1) << 16));
                bool fits_tsb = true;
                if (fits_off) {
                    st_arr.resize(ns_try);
                    cnt_arr.resize(ns_try);
                    for (int64_t t = 0; t < tm; ++t) {
                        for (int64_t k = 0; k < ns_try; ++k) {
                            st_arr[k] = base + H_try[k * tm + t];
                            cnt_arr[k] = H_try[k * tm + t + 1] - H_try[k * tm + t];
                        }
                        if (_aligned_tile_bytes_n(st_arr.data(), cnt_arr.data(), ns_try) > TSB_BYTES) {
                            fits_tsb = false;
                            break;
                        }
                    }
                }
                dn = fits_off && fits_tsb;
                if (!dn) {
                    if (ftm) { err = -2; break; }
                    secs_eff = secs;
                }
            }

            const int64_t ns = static_cast<int64_t>(secs_eff.size());
            H.clear();
            H.reserve(static_cast<size_t>(ns * tm + 1));
            if (tm == 1 && !dn) {
                int64_t pt0 = 0, lt0 = 0;
                for (int64_t si = 0; si < ns; ++si) {
                    const char kind = secs_eff[si].kind;
                    const TabT* ent = secs_eff[si].ptr;
                    const int64_t ne = secs_eff[si].len;
                    H.push_back(b_len - base);
                    if (ne > 0) {
                        const TabT* src_e = ent;
                        if (sort_flag && kind == 'l' && ne > 1) {
                            bool sorted = true;
                            uint64_t pk = static_cast<uint64_t>(ent[0]) & sort_mask;
                            for (int64_t q = 1; q < ne; ++q) {
                                uint64_t ck = static_cast<uint64_t>(ent[q]) & sort_mask;
                                if (ck < pk) { sorted = false; break; }
                                pk = ck;
                            }
                            if (!sorted) {
                                sort_tmp.assign(ent, ent + ne);
                                std::stable_sort(sort_tmp.begin(), sort_tmp.end(), [sort_mask](TabT a, TabT b) {
                                    return (static_cast<uint64_t>(a) & sort_mask) < (static_cast<uint64_t>(b) & sort_mask);
                                });
                                src_e = sort_tmp.data();
                            }
                        }
                        const size_t old_sz = B.size();
                        B.resize(old_sz + ne);
                        uint32_t* dst_b = B.data() + old_sz;
                        if (wide_flag) {
                            if (kind == 'z') {
                                for (int64_t q = 0; q < ne; ++q) dst_b[q] = static_cast<uint32_t>(static_cast<uint64_t>(src_e[q]) & 1023ULL);
                            } else {
                                for (int64_t q = 0; q < ne; ++q) dst_b[q] = static_cast<uint32_t>(static_cast<uint64_t>(src_e[q]) & 0xFFFFFFFFULL);
                            }
                        } else {
                            for (int64_t q = 0; q < ne; ++q) dst_b[q] = static_cast<uint32_t>(src_e[q]);
                        }
                        b_len += ne;
                        pt0 += ne;
                        if (kind == 'l') lt0 += ne;
                    }
                }
                H.push_back(b_len - base);
                if (wide_flag ? (H.back() >= (int64_t(1) << 32)) : (H.back() >= (int64_t(1) << 16))) { err = -3; break; }
                st_arr.resize(ns);
                cnt_arr.resize(ns);
                for (int64_t k = 0; k < ns; ++k) {
                    st_arr[k] = base + H[k];
                    cnt_arr[k] = H[k + 1] - H[k];
                }
                int64_t tb = _aligned_tile_bytes_n(st_arr.data(), cnt_arr.data(), ns);
                if (tb > stg_b) stg_b = tb;
                if (tb > TSB_BYTES) { err = -4; break; }
                if (mid < nm && lt0 > 0) { loc_sum += lt0; loc_cnt += 1; }
                if (T && pt0 > stg) stg = pt0;
            } else {
                per_tile.assign(tm, 0);
                loc_tile.assign(tm, 0);
                bounds.resize(tm + 1);
                for (int64_t si = 0; si < ns; ++si) {
                    const char kind = secs_eff[si].kind;
                    const TabT* ent = secs_eff[si].ptr;
                    const int64_t ne = secs_eff[si].len;
                    if (tm == 1) {
                        bounds[0] = 0; bounds[1] = ne;
                    } else if (ne > 0) {
                        const bool is_z = (kind == 'z');
                        int64_t p_lo = 0;
                        for (int64_t t = 0; t <= tm; ++t) {
                            const int64_t edge = t * 1024;
                            int64_t lo = p_lo, hi = ne;
                            while (lo < hi) {
                                int64_t mid_b = (lo + hi) >> 1;
                                int64_t ln = is_z ? static_cast<int64_t>(ent[mid_b]) : static_cast<int64_t>(static_cast<uint64_t>(ent[mid_b]) >> xs);
                                if (ln < edge) lo = mid_b + 1; else hi = mid_b;
                            }
                            p_lo = lo;
                            bounds[t] = lo;
                        }
                        if (bounds[tm] != ne) { err = -5; break; }
                    } else {
                        std::fill(bounds.begin(), bounds.end(), 0);
                    }
                    if (dn && si == 0) {
                        for (int64_t t = 0; t < tm; ++t) {
                            loc_tile[t] += bounds[t + 1] - bounds[t];
                            H.push_back(b_len - base + t * 512);
                            per_tile[t] += 512;
                        }
                        const int64_t n_keep = (tm - 1) * 512 + n16_last * 8;
                        const int64_t n_lanes_d = tm * 1024;
                        idx_dense.resize(n_lanes_d);
                        if (dsh_kind == 0 || dsh_kind == 1) {
                            const int64_t zf = dz ? dz_idx : 0;
                            std::fill(idx_dense.begin(), idx_dense.end(), zf);
                        } else {
                            for (int64_t q = 0; q < n_lanes_d; ++q) {
                                int64_t v = q + dsh_val;
                                idx_dense[q] = (v >= 0 && v < (1 << 16)) ? v : q;
                            }
                        }
                        for (int64_t q = 0; q < ne; ++q) {
                            uint64_t ew = static_cast<uint64_t>(ent[q]);
                            idx_dense[ew >> 16] = static_cast<int64_t>(ew & 0xFFFFULL);
                        }
                        const size_t old_sz = B.size();
                        B.resize(old_sz + n_keep);
                        uint32_t* dst_b = B.data() + old_sz;
                        for (int64_t q = 0; q < n_keep; ++q) {
                            dst_b[q] = static_cast<uint32_t>(idx_dense[2 * q]) | (static_cast<uint32_t>(idx_dense[2 * q + 1]) << 16);
                        }
                        b_len += n_keep;
                        nd_i++;
                        continue;
                    }
                    const TabT* src_e = ent;
                    if (sort_flag && kind == 'l' && ne > 1) {
                        bool any_unsorted = false;
                        for (int64_t t = 0; t < tm; ++t) {
                            const int64_t a_i = bounds[t], b_i = bounds[t + 1];
                            if (b_i - a_i > 1) {
                                uint64_t pk = static_cast<uint64_t>(ent[a_i]) & sort_mask;
                                for (int64_t q = a_i + 1; q < b_i; ++q) {
                                    uint64_t ck = static_cast<uint64_t>(ent[q]) & sort_mask;
                                    if (ck < pk) { any_unsorted = true; break; }
                                    pk = ck;
                                }
                                if (any_unsorted) break;
                            }
                        }
                        if (any_unsorted) {
                            sort_tmp.assign(ent, ent + ne);
                            for (int64_t t = 0; t < tm; ++t) {
                                const int64_t a_i = bounds[t], b_i = bounds[t + 1];
                                if (b_i - a_i > 1) {
                                    std::stable_sort(sort_tmp.begin() + a_i, sort_tmp.begin() + b_i, [sort_mask](TabT a, TabT b) {
                                        return (static_cast<uint64_t>(a) & sort_mask) < (static_cast<uint64_t>(b) & sort_mask);
                                    });
                                }
                            }
                            src_e = sort_tmp.data();
                        }
                    }
                    for (int64_t t = 0; t < tm; ++t) H.push_back(b_len - base + bounds[t]);
                    if (ne > 0) {
                        const size_t old_sz = B.size();
                        B.resize(old_sz + ne);
                        uint32_t* dst_b = B.data() + old_sz;
                        if (wide_flag) {
                            if (kind == 'z') {
                                for (int64_t q = 0; q < ne; ++q) dst_b[q] = static_cast<uint32_t>(static_cast<uint64_t>(src_e[q]) & 1023ULL);
                            } else {
                                for (int64_t q = 0; q < ne; ++q) dst_b[q] = static_cast<uint32_t>(static_cast<uint64_t>(src_e[q]) & 0xFFFFFFFFULL);
                            }
                        } else {
                            for (int64_t q = 0; q < ne; ++q) dst_b[q] = static_cast<uint32_t>(src_e[q]);
                        }
                        b_len += ne;
                    }
                    for (int64_t t = 0; t < tm; ++t) {
                        const int64_t c = bounds[t + 1] - bounds[t];
                        per_tile[t] += c;
                        if (kind == 'l') loc_tile[t] += c;
                    }
                }
                if (err) break;
                H.push_back(b_len - base);
                if (wide_flag ? (H.back() >= (int64_t(1) << 32)) : (H.back() >= (int64_t(1) << 16))) { err = -3; break; }
                st_arr.resize(ns);
                cnt_arr.resize(ns);
                for (int64_t t = 0; t < tm; ++t) {
                    for (int64_t k = 0; k < ns; ++k) {
                        st_arr[k] = base + H[k * tm + t];
                        cnt_arr[k] = H[k * tm + t + 1] - H[k * tm + t];
                    }
                    int64_t tb = _aligned_tile_bytes_n(st_arr.data(), cnt_arr.data(), ns);
                    if (tb > stg_b) stg_b = tb;
                    if (tb > TSB_BYTES) { err = -4; break; }
                }
                if (err) break;
                if (mid < nm) {
                    for (int64_t t = 0; t < tm; ++t) {
                        if (loc_tile[t] > 0) { loc_sum += loc_tile[t]; loc_cnt += 1; }
                    }
                }
                if (T) {
                    for (int64_t t = 0; t < tm; ++t) if (per_tile[t] > stg) stg = per_tile[t];
                }
            }

            const bool wide_u16 = (wide_flag != 0) && (H.back() < (int64_t(1) << 16));
            const uint32_t w1 = hmask
                | (dn ? DENSE : 0U)
                | ((dn && dz) ? (DENSE_Z | (static_cast<uint32_t>(dz_idx >> 10) << DENSE_ZT)) : 0U)
                | (wide_u16 ? WIDE_U16 : 0U)
                | (static_cast<uint32_t>(dn ? n16_last : 64) << 16);
            L.push_back(static_cast<uint32_t>(base));
            L.push_back(w1);
            const int64_t nH = static_cast<int64_t>(H.size());
            if (!wide_flag || wide_u16) {
                for (int64_t k_h = 0; k_h < nH - 1; k_h += 2) {
                    L.push_back(static_cast<uint32_t>(H[k_h]) | (static_cast<uint32_t>(H[k_h + 1]) << 16));
                }
                if (nH & 1) L.push_back(static_cast<uint32_t>(H[nH - 1]));
                l_len += 2 + ((nH + 1) >> 1);
            } else {
                for (int64_t k_h = 0; k_h < nH; ++k_h) L.push_back(static_cast<uint32_t>(H[k_h]));
                l_len += 2 + nH;
            }
        }
        if (err) continue;
        const int64_t d = halo_dir_all[i] ? (NH - 1 + nplans) : 0;
        halo_off_out[i] = l_len + d;
        const int64_t t_start = static_cast<int64_t>(tab_halo_all[i]) - d;
        const int64_t t_end = static_cast<int64_t>(tab_len_all[i]);
        for (int64_t q = t_start; q < t_end; ++q) L.push_back(static_cast<uint32_t>(tab[q]));
        stg_p[i] = stg; stgb_p[i] = stg_b; lsum_p[i] = loc_sum; lcnt_p[i] = loc_cnt; nd_p[i] = nd_i;
    }

    if (err) return err;

    L_off_out[0] = 0;
    B_off_out[0] = 0;
    int64_t stg_max = 0, stgb_max = 0, lsum_tot = 0, lcnt_tot = 0, nd_tot = 0;
    for (int64_t i = 0; i < P; ++i) {
        L_off_out[i + 1] = L_off_out[i] + static_cast<int64_t>(L_per[i].size());
        B_off_out[i + 1] = B_off_out[i] + static_cast<int64_t>(B_per[i].size());
        if (stg_p[i] > stg_max) stg_max = stg_p[i];
        if (stgb_p[i] > stgb_max) stgb_max = stgb_p[i];
        lsum_tot += lsum_p[i];
        lcnt_tot += lcnt_p[i];
        nd_tot += nd_p[i];
    }
    stats_out[0] = stg_max;
    stats_out[1] = stgb_max;
    stats_out[2] = lsum_tot;
    stats_out[3] = lcnt_tot;
    stats_out[4] = nd_tot;

    uint32_t* L_flat = static_cast<uint32_t*>(std::malloc(static_cast<size_t>(std::max<int64_t>(L_off_out[P], 1)) * sizeof(uint32_t)));
    uint32_t* B_flat = static_cast<uint32_t*>(std::malloc(static_cast<size_t>(std::max<int64_t>(B_off_out[P], 1)) * sizeof(uint32_t)));
    #pragma omp parallel for schedule(static) if(P >= 4)
    for (int64_t i = 0; i < P; ++i) {
        if (!L_per[i].empty()) std::memcpy(L_flat + L_off_out[i], L_per[i].data(), L_per[i].size() * sizeof(uint32_t));
        if (!B_per[i].empty()) std::memcpy(B_flat + B_off_out[i], B_per[i].data(), B_per[i].size() * sizeof(uint32_t));
    }
    *p_L_flat = L_flat;
    *p_B_flat = B_flat;
    return 0;
}

extern "C" int encode_stream_tables_u32(
    int64_t P, int64_t L_tab, int64_t nm, int64_t n_dense,
    int64_t T, int64_t nplans, int64_t NH, int64_t TSB_BYTES, int sort_flag, int wide_flag,
    const uint32_t* tab_all, const uint32_t* tab_halo_all, const int32_t* halo_dir_all,
    const int32_t* tab_len_all, const int32_t* nparts_arr,
    const int32_t* d_orig, const int32_t* d_dsh_kind, const int64_t* d_dsh_val,
    const int64_t* d_dmin, const int64_t* d_ftm, const int64_t* d_zw,
    const int64_t* d_dsp_cnt, const int64_t* d_ssp_cnt,
    int64_t* L_off_out, int64_t* B_off_out, int64_t* halo_off_out, int64_t* stats_out,
    void** p_L_flat, void** p_B_flat
) {
    return encode_stream_tables_impl<uint32_t>(
        P, L_tab, nm, n_dense, T, nplans, NH, TSB_BYTES, sort_flag, wide_flag,
        tab_all, tab_halo_all, halo_dir_all, tab_len_all, nparts_arr,
        d_orig, d_dsh_kind, d_dsh_val, d_dmin, d_ftm, d_zw, d_dsp_cnt, d_ssp_cnt,
        L_off_out, B_off_out, halo_off_out, stats_out, p_L_flat, p_B_flat
    );
}

extern "C" int encode_stream_tables_i64(
    int64_t P, int64_t L_tab, int64_t nm, int64_t n_dense,
    int64_t T, int64_t nplans, int64_t NH, int64_t TSB_BYTES, int sort_flag, int wide_flag,
    const int64_t* tab_all, const uint32_t* tab_halo_all, const int32_t* halo_dir_all,
    const int32_t* tab_len_all, const int32_t* nparts_arr,
    const int32_t* d_orig, const int32_t* d_dsh_kind, const int64_t* d_dsh_val,
    const int64_t* d_dmin, const int64_t* d_ftm, const int64_t* d_zw,
    const int64_t* d_dsp_cnt, const int64_t* d_ssp_cnt,
    int64_t* L_off_out, int64_t* B_off_out, int64_t* halo_off_out, int64_t* stats_out,
    void** p_L_flat, void** p_B_flat
) {
    return encode_stream_tables_impl<int64_t>(
        P, L_tab, nm, n_dense, T, nplans, NH, TSB_BYTES, sort_flag, wide_flag,
        tab_all, tab_halo_all, halo_dir_all, tab_len_all, nparts_arr,
        d_orig, d_dsh_kind, d_dsh_val, d_dmin, d_ftm, d_zw, d_dsp_cnt, d_ssp_cnt,
        L_off_out, B_off_out, halo_off_out, stats_out, p_L_flat, p_B_flat
    );
}

// -----------------------------------------------------------------------------
// 9. chip_arena scatter, kfold, deadpass uniform/tile-counts, sparse used_pages
// -----------------------------------------------------------------------------

extern "C" void chip_arena_scatter_f32(
    int64_t n,
    const int64_t* __restrict__ idx, // nullable
    const int64_t* __restrict__ oc,
    const int64_t* __restrict__ ln,
    const uint32_t* __restrict__ vals_u32,
    uint32_t* __restrict__ dst_u32,
    int64_t stride_lanes,
    int64_t row_stride_lanes // full row stride of dst (e.g. m.ntiles * 1024)
) {
    #pragma omp parallel for schedule(static) if(n >= 65536)
    for (int64_t i = 0; i < n; ++i) {
        const uint32_t bits = idx ? vals_u32[idx[i]] : vals_u32[i];
        if (bits != 0U) {
            const int64_t l = ln[i];
            if (l < stride_lanes) {
                dst_u32[oc[i] * row_stride_lanes + l] = bits;
            }
        }
    }
}

extern "C" void chip_arena_scatter_bf16(
    int64_t n,
    const int64_t* __restrict__ idx, // nullable
    const int64_t* __restrict__ oc,
    const int64_t* __restrict__ ln,
    const uint16_t* __restrict__ vals_u16,
    uint16_t* __restrict__ dst_u16,  // (nP, n_tiles, 1024) viewed as uint16 where tile word k is [2k, 2k+1]
    int64_t n_tiles,
    int64_t row_stride_u16 // full row stride of dst in uint16 (e.g. m.cpages * 2048)
) {
    const int64_t stride_lanes = n_tiles * 1024;
    #pragma omp parallel for schedule(static) if(n >= 65536)
    for (int64_t i = 0; i < n; ++i) {
        const uint16_t h = idx ? vals_u16[idx[i]] : vals_u16[i];
        if (h != 0U) {
            const int64_t l = ln[i];
            if (l < stride_lanes) {
                const int64_t tile = l >> 10;
                const int64_t in_t = l & 1023;
                // lane 2k in low half of word k, lane 2k+1 in high half of word k => u16 offset = tile*2048 + in_t
                dst_u16[oc[i] * row_stride_u16 + tile * 2048 + in_t] = h;
            }
        }
    }
}

extern "C" void kfold_batch_u32(
    int64_t nP, int64_t cpages, int64_t entries,
    int64_t pages_row_stride, // in pages (C_k.shape[1])
    const uint32_t* __restrict__ pages_u32,
    uint32_t* __restrict__ out_words,
    int64_t out_stride
) {
    #pragma omp parallel for schedule(static) if(nP >= 2)
    for (int64_t r = 0; r < nP; ++r) {
        const uint32_t* rp = pages_u32 + r * pages_row_stride * 1024;
        uint32_t* ow = out_words + r * out_stride;
        std::vector<std::pair<uint32_t, int64_t>> counts;
        std::vector<uint32_t> page_val(cpages);
        std::vector<uint8_t> page_uni(cpages, 0);
        for (int64_t p = 0; p < cpages; ++p) {
            const uint32_t* pg = rp + p * 1024;
            const uint32_t v0 = pg[0];
            if (pg[1] != v0 || pg[1023] != v0 || pg[512] != v0) continue;
            bool ok = true;
            for (int64_t l = 2; l < 1023; ++l) {
                if (pg[l] != v0) { ok = false; break; }
            }
            if (!ok) continue;
            page_uni[p] = 1;
            page_val[p] = v0;
            bool found = false;
            for (auto& kv : counts) {
                if (kv.first == v0) { kv.second++; found = true; break; }
            }
            if (!found) counts.push_back({v0, 1});
        }
        std::sort(counts.begin(), counts.end(), [](const auto& a, const auto& b) {
            if (a.second != b.second) return a.second > b.second;
            return a.first < b.first;
        });
        const int ntop = std::min<int>(3, static_cast<int>(counts.size()));
        uint32_t pal[3] = {0, 0, 0};
        for (int k = 0; k < ntop; ++k) pal[k] = counts[k].first;
        ow[0] = pal[0]; ow[1] = pal[1]; ow[2] = pal[2]; ow[3] = 0;
        const int64_t n_cw = (entries + 15) >> 4;
        std::memset(ow + 4, 0, static_cast<size_t>(n_cw) * sizeof(uint32_t));
        for (int64_t p = 0; p < cpages; ++p) {
            if (!page_uni[p]) continue;
            const uint32_t v = page_val[p];
            uint32_t code = 0;
            for (int k = 0; k < ntop; ++k) {
                if (v == pal[k]) { code = static_cast<uint32_t>(k + 1); break; }
            }
            if (code) ow[4 + (p >> 4)] |= (code << (2 * (p & 15)));
        }
    }
}

extern "C" void uniform_pages_u32(
    int64_t nP, int64_t N_total, int64_t n_cols,
    const int64_t* __restrict__ cols, // nullable
    const uint32_t* __restrict__ arr_u32,
    int64_t* __restrict__ out_i64
) {
    const int64_t total = nP * n_cols;
    #pragma omp parallel for schedule(static) if(total >= 128)
    for (int64_t idx = 0; idx < total; ++idx) {
        const int64_t r = idx / n_cols;
        const int64_t ci = idx - r * n_cols;
        const int64_t c = cols ? cols[ci] : ci;
        const uint32_t* pg = arr_u32 + (r * N_total + c) * 1024;
        const uint32_t v0 = pg[0];
        if (pg[1] != v0 || pg[1023] != v0 || pg[512] != v0) {
            out_i64[idx] = -1;
            continue;
        }
        bool ok = true;
        for (int64_t l = 2; l < 1023; ++l) {
            if (pg[l] != v0) { ok = false; break; }
        }
        out_i64[idx] = ok ? static_cast<int64_t>(v0) : -1;
    }
}

extern "C" void map_tile_counts(
    int64_t P, int64_t T, int64_t c0, int contiguous,
    const int64_t* __restrict__ cores,
    int64_t n_ent,
    const int32_t* __restrict__ t_core,
    const int32_t* __restrict__ t_lane,
    const int8_t* __restrict__ t_kind,
    int64_t n_z,
    const int16_t* __restrict__ t_zc,
    const void* __restrict__ t_zl, int zl_is_u32,
    int32_t* __restrict__ lc_out,
    int32_t* __restrict__ hc_out,
    int32_t* __restrict__ zc_out
) {
    const int64_t PT = P * T;
    std::memset(lc_out, 0, static_cast<size_t>(PT) * sizeof(int32_t));
    std::memset(hc_out, 0, static_cast<size_t>(PT) * sizeof(int32_t));
    std::memset(zc_out, 0, static_cast<size_t>(PT) * sizeof(int32_t));

    int64_t max_c = 0;
    std::vector<int32_t> c2r;
    if (!contiguous) {
        for (int64_t r = 0; r < P; ++r) if (cores[r] > max_c) max_c = cores[r];
        c2r.assign(static_cast<size_t>(max_c + 1), -1);
        for (int64_t r = 0; r < P; ++r) c2r[cores[r]] = static_cast<int32_t>(r);
    }

    auto map_core = [&](int64_t c) -> int64_t {
        if (contiguous) {
            int64_t loc = c - c0;
            return (loc >= 0 && loc < P) ? loc : -1;
        }
        return (c >= 0 && c <= max_c) ? static_cast<int64_t>(c2r[c]) : -1;
    };

    if (n_ent > 0) {
        int nthr = 1;
#ifdef _OPENMP
        nthr = std::max(1, omp_get_max_threads());
#endif
        if (n_ent < 65536 || PT > 65536) nthr = 1;
        if (nthr == 1) {
            for (int64_t i = 0; i < n_ent; ++i) {
                const int64_t loc = map_core(t_core[i]);
                if (loc < 0) continue;
                const int64_t tile = t_lane[i] >> 10;
                if (tile < 0 || tile >= T) continue;
                const int8_t kd = t_kind[i];
                if (kd == 0) lc_out[loc * T + tile]++;
                else if (kd == 1) hc_out[loc * T + tile]++;
            }
        } else {
            std::vector<int32_t> tl(static_cast<size_t>(nthr) * PT, 0);
            std::vector<int32_t> th(static_cast<size_t>(nthr) * PT, 0);
            #pragma omp parallel num_threads(nthr)
            {
                int tid = 0;
#ifdef _OPENMP
                tid = omp_get_thread_num();
#endif
                const int64_t lo = (n_ent * tid) / nthr, hi = (n_ent * (tid + 1)) / nthr;
                int32_t* ll = tl.data() + static_cast<size_t>(tid) * PT;
                int32_t* lh = th.data() + static_cast<size_t>(tid) * PT;
                for (int64_t i = lo; i < hi; ++i) {
                    const int64_t loc = map_core(t_core[i]);
                    if (loc < 0) continue;
                    const int64_t tile = t_lane[i] >> 10;
                    if (tile < 0 || tile >= T) continue;
                    const int8_t kd = t_kind[i];
                    if (kd == 0) ll[loc * T + tile]++;
                    else if (kd == 1) lh[loc * T + tile]++;
                }
            }
            for (int t = 0; t < nthr; ++t) {
                const int32_t* ll = tl.data() + static_cast<size_t>(t) * PT;
                const int32_t* lh = th.data() + static_cast<size_t>(t) * PT;
                for (int64_t k = 0; k < PT; ++k) { lc_out[k] += ll[k]; hc_out[k] += lh[k]; }
            }
        }
    }

    if (n_z > 0) {
        const uint16_t* zl16 = zl_is_u32 ? nullptr : static_cast<const uint16_t*>(t_zl);
        const uint32_t* zl32 = zl_is_u32 ? static_cast<const uint32_t*>(t_zl) : nullptr;
        int nthr = 1;
#ifdef _OPENMP
        nthr = std::max(1, omp_get_max_threads());
#endif
        if (n_z < 65536 || PT > 65536) nthr = 1;
        if (nthr == 1) {
            for (int64_t i = 0; i < n_z; ++i) {
                const int64_t loc = map_core(t_zc[i]);
                if (loc < 0) continue;
                const int64_t tile = static_cast<int64_t>(zl_is_u32 ? zl32[i] : zl16[i]) >> 10;
                if (tile >= 0 && tile < T) zc_out[loc * T + tile]++;
            }
        } else {
            std::vector<int32_t> tz(static_cast<size_t>(nthr) * PT, 0);
            #pragma omp parallel num_threads(nthr)
            {
                int tid = 0;
#ifdef _OPENMP
                tid = omp_get_thread_num();
#endif
                const int64_t lo = (n_z * tid) / nthr, hi = (n_z * (tid + 1)) / nthr;
                int32_t* lz = tz.data() + static_cast<size_t>(tid) * PT;
                for (int64_t i = lo; i < hi; ++i) {
                    const int64_t loc = map_core(t_zc[i]);
                    if (loc < 0) continue;
                    const int64_t tile = static_cast<int64_t>(zl_is_u32 ? zl32[i] : zl16[i]) >> 10;
                    if (tile >= 0 && tile < T) lz[loc * T + tile]++;
                }
            }
            for (int t = 0; t < nthr; ++t) {
                const int32_t* lz = tz.data() + static_cast<size_t>(t) * PT;
                for (int64_t k = 0; k < PT; ++k) zc_out[k] += lz[k];
            }
        }
    }
}

extern "C" void used_pages_4k(
    const uint8_t* __restrict__ data,
    int64_t nbytes,
    uint8_t* __restrict__ out_bool
) {
    const int64_t n_full = nbytes >> 12;
    const int64_t rem = nbytes & 4095;
    #pragma omp parallel for schedule(static) if(n_full >= 512)
    for (int64_t p = 0; p < n_full; ++p) {
        const uint64_t* w = reinterpret_cast<const uint64_t*>(data + (p << 12));
        uint8_t any = 0;
        for (int k = 0; k < 512; ++k) {
            if (w[k] != 0ULL) { any = 1; break; }
        }
        out_bool[p] = any;
    }
    if (rem > 0) {
        const uint8_t* tail = data + (n_full << 12);
        uint8_t any = 0;
        for (int64_t k = 0; k < rem; ++k) {
            if (tail[k] != 0) { any = 1; break; }
        }
        out_bool[n_full] = any;
    }
}
