// 2D cavity MMS order-of-accuracy harness — OCCA host driver.
//
// Mirrors cavity/cavity_mms.cpp but runs the same SIMPLE + Rhie-Chow + defect-
// correction pipeline through the OCCA kernels in okl/.  For each N in N_list
// we rebuild the field kernels with the new compile-time N, warm-start from
// the exact Taylor-Green solution, run SIMPLE to iterate stagnation, then
// compute the L2 error vs. the exact field on host.
//
// Convergence gate: max|u^{n+1} - u^n| (iterate stagnation).  Both u_res and
// mass_res floor at O(h^2) on cell-centred Rhie-Chow grids — using either of
// them as the gate is a "did-not-converge" trap for verification work.
//
// Usage: ./cavity_mms --cpu|--openmp|--gpu [input_file]

#include <occa.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define IDX(i, j) ((i) + (j) * N)

// ----------------------------------------------------------------------------
// Taylor-Green MMS (steady NS on the unit square).
//   u_e =  sin(pi x) cos(pi y)
//   v_e = -cos(pi x) sin(pi y)
//   p_e =  (cos(2 pi x) + cos(2 pi y)) / 4
// convection + grad p cancels analytically; lap(u_e) = -2 pi^2 u_e
//   => S = (2 pi^2 / Re) u_e
// ----------------------------------------------------------------------------
static inline void mmsExact(double x, double y,
                            double &u, double &v, double &p)
{
    double sx = std::sin(M_PI * x), cx = std::cos(M_PI * x);
    double sy = std::sin(M_PI * y), cy = std::cos(M_PI * y);
    u =  sx * cy;
    v = -cx * sy;
    p =  0.25 * (std::cos(2.0 * M_PI * x) + std::cos(2.0 * M_PI * y));
}

// ----------------------------------------------------------------------------
// Input parameters (matches cavity/cavity_mms.input format)
// ----------------------------------------------------------------------------
struct Params {
    double Re           = 100.0;
    int    maxiter      = 30000;
    double tol          = 1.0e-8;
    double alpha_u      = 0.7;
    double alpha_p      = 0.3;
    double omega_mom    = 1.2;
    double omega_press  = 1.0;
    int    mom_sweeps   = 5;
    int    press_sweeps = 30;
    double efac         = 0.5;
    double dc_blend     = 1.0;
    int    rhs_scheme   = 0;
    int    print_freq   = 500;
    std::vector<int> N_list = {16, 32, 64, 128};
};

static void parseInput(const char *path, Params &P)
{
    FILE *fp = fopen(path, "r");
    if (!fp) {
        printf("No input file '%s', using defaults\n", path);
        return;
    }
    char line[512];
    while (fgets(line, sizeof(line), fp)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        if (std::strncmp(line, "N_list", 6) == 0) {
            P.N_list.clear();
            char *ptr = line + 6;
            while (*ptr == ' ' || *ptr == '\t') ptr++;
            char *tok = std::strtok(ptr, ", \t\n");
            while (tok) {
                int nv = std::atoi(tok);
                if (nv > 2) P.N_list.push_back(nv);
                tok = std::strtok(NULL, ", \t\n");
            }
            continue;
        }
        sscanf(line, "Re %lf",          &P.Re);
        sscanf(line, "maxiter %d",      &P.maxiter);
        sscanf(line, "tol %lf",         &P.tol);
        sscanf(line, "alpha_u %lf",     &P.alpha_u);
        sscanf(line, "alpha_p %lf",     &P.alpha_p);
        sscanf(line, "omega_mom %lf",   &P.omega_mom);
        sscanf(line, "omega_press %lf", &P.omega_press);
        sscanf(line, "mom_sweeps %d",   &P.mom_sweeps);
        sscanf(line, "press_sweeps %d", &P.press_sweeps);
        sscanf(line, "efac %lf",        &P.efac);
        sscanf(line, "dc_blend %lf",    &P.dc_blend);
        sscanf(line, "rhs_scheme %d",   &P.rhs_scheme);
        sscanf(line, "print_freq %d",   &P.print_freq);
    }
    fclose(fp);
}

// ----------------------------------------------------------------------------
// L2 error over interior cells.  For pressure, shift the numerical mean to
// match the exact mean (the SIMPLE pressure datum is arbitrary).
// ----------------------------------------------------------------------------
static double l2Error(const std::vector<double> &field, int N, double h,
                      char which, bool subtract_mean)
{
    double shift = 0.0;
    if (subtract_mean) {
        double sum_num = 0.0, sum_exc = 0.0;
        int cnt = 0;
        for (int j = 1; j < N - 1; j++) {
            for (int i = 1; i < N - 1; i++) {
                double xc = (i + 0.5) * h, yc = (j + 0.5) * h;
                double ue, ve, pe; mmsExact(xc, yc, ue, ve, pe);
                double exact = (which == 'u') ? ue : (which == 'v') ? ve : pe;
                sum_num += field[IDX(i, j)];
                sum_exc += exact;
                cnt++;
            }
        }
        shift = (sum_num - sum_exc) / std::max(cnt, 1);
    }
    double err = 0.0;
    int n = 0;
    for (int j = 1; j < N - 1; j++) {
        for (int i = 1; i < N - 1; i++) {
            double xc = (i + 0.5) * h, yc = (j + 0.5) * h;
            double ue, ve, pe; mmsExact(xc, yc, ue, ve, pe);
            double exact = (which == 'u') ? ue : (which == 'v') ? ve : pe;
            double e = (field[IDX(i, j)] - shift) - exact;
            err += e * e;
            n++;
        }
    }
    return std::sqrt(err / std::max(n, 1));
}

// ----------------------------------------------------------------------------
// Run one grid; return L2 errors and iter count.
// ----------------------------------------------------------------------------
struct Errors { double l2_u, l2_v, l2_p; int iters; double mass_res; };

static Errors runOne(occa::device &device, int N, const Params &P)
{
    const double h     = 1.0 / N;
    const int    npts  = N * N;

    const int TPB        = 256;
    const int BLOCK_SIZE = 256;
    const int NUM_BLOCKS = 64;

    occa::properties kprops;
    kprops["defines/N"]   = N;
    kprops["defines/TPB"] = TPB;
    kprops["compiler_flags"] = "-O3";
    // MMS kernels use sin/cos — Serial backend injects <cmath> when this is set.
    kprops["serial/include_std"] = true;

    occa::properties rprops;
    rprops["defines/BLOCK_SIZE"] = BLOCK_SIZE;
    rprops["compiler_flags"] = "-O3";
    rprops["serial/include_std"] = true;

    const std::string kpath  = std::string(CAVITY_OKL_DIR) + "/cavity_kernels.okl";
    const std::string rpath  = std::string(CAVITY_OKL_DIR) + "/cavity_reduce.okl";
    const std::string mpath  = std::string(CAVITY_OKL_DIR) + "/cavity_mms_kernels.okl";
    const std::string mrpath = std::string(CAVITY_OKL_DIR) + "/cavity_mms_reduce.okl";

    // Reusable field kernels (same as cavity_occa.cpp)
    occa::kernel kFaceVel = device.buildKernel(kpath, "compute_face_velocities", kprops);
    occa::kernel kUpwind  = device.buildKernel(kpath, "compute_upwind_coeffs",   kprops);
    occa::kernel kMomRHS  = device.buildKernel(kpath, "build_momentum_rhs",      kprops);
    occa::kernel kPC      = device.buildKernel(kpath, "build_pressure_correction",kprops);
    occa::kernel kCorr    = device.buildKernel(kpath, "correct_velocity_pressure",kprops);
    occa::kernel kSOR     = device.buildKernel(kpath, "sor_sweep",               kprops);
    occa::kernel kSORRes  = device.buildKernel(kpath, "compute_sor_residual_sq", kprops);
    occa::kernel kMassRes = device.buildKernel(kpath, "compute_mass_divergence_sq",kprops);
    occa::kernel kZero    = device.buildKernel(kpath, "zero_array",              kprops);
    occa::kernel kFill    = device.buildKernel(kpath, "fill_array",              kprops);
    occa::kernel kReduceSum = device.buildKernel(rpath, "reduce_sum",            rprops);

    // MMS-specific kernels
    occa::kernel kBCs       = device.buildKernel(mpath,  "apply_mms_bcs",            kprops);
    occa::kernel kSrc       = device.buildKernel(mpath,  "add_mms_source",           kprops);
    occa::kernel kIterDiff  = device.buildKernel(mpath,  "compute_iterate_diff_abs", kprops);
    occa::kernel kReduceMax = device.buildKernel(mrpath, "reduce_max",               rprops);

    auto alloc = [&](size_t n) { return device.malloc<double>(n); };
    occa::memory d_u = alloc(npts), d_v = alloc(npts), d_p = alloc(npts);
    occa::memory d_uf = alloc(npts), d_vf = alloc(npts);
    occa::memory d_uf_star = alloc(npts), d_vf_star = alloc(npts);
    occa::memory d_aE = alloc(npts), d_aW = alloc(npts), d_aN = alloc(npts), d_aS = alloc(npts);
    occa::memory d_aP = alloc(npts), d_aP0 = alloc(npts);
    occa::memory d_bu = alloc(npts), d_bv = alloc(npts);
    occa::memory d_aEp = alloc(npts), d_aWp = alloc(npts), d_aNp = alloc(npts), d_aSp = alloc(npts);
    occa::memory d_aPp = alloc(npts), d_bp = alloc(npts), d_pp = alloc(npts);
    occa::memory d_res = alloc(npts);
    occa::memory d_u_prev = alloc(npts), d_v_prev = alloc(npts);
    occa::memory d_diff = alloc(npts);
    occa::memory d_partials = device.malloc<double>(NUM_BLOCKS);

    // ---- Warm-start from exact (computed on host, copied to device) ----
    std::vector<double> hu(npts), hv(npts), hp(npts);
    for (int j = 0; j < N; j++) {
        for (int i = 0; i < N; i++) {
            double xc = (i + 0.5) * h, yc = (j + 0.5) * h;
            double ue, ve, pe; mmsExact(xc, yc, ue, ve, pe);
            hu[IDX(i, j)] = ue;
            hv[IDX(i, j)] = ve;
            hp[IDX(i, j)] = pe;
        }
    }
    d_u.copyFrom(hu.data());
    d_v.copyFrom(hv.data());
    d_p.copyFrom(hp.data());
    d_u_prev.copyFrom(hu.data());
    d_v_prev.copyFrom(hv.data());

    kFill(d_aP, 1.0, npts);
    kFill(d_aP0, 1.0, npts);
    kZero(d_uf, npts);      kZero(d_vf, npts);
    kZero(d_uf_star, npts); kZero(d_vf_star, npts);
    kBCs(d_u, d_v, d_p, h);

    std::vector<double> partials_host(NUM_BLOCKS);
    auto reduceL2 = [&](occa::memory &d_field) -> double {
        kReduceSum(d_field, d_partials, npts, NUM_BLOCKS);
        d_partials.copyTo(partials_host.data());
        double s = 0.0;
        for (int i = 0; i < NUM_BLOCKS; ++i) s += partials_host[i];
        const int interior = (N - 2) * (N - 2);
        return std::sqrt(s / std::max(interior, 1));
    };
    auto reduceMax = [&](occa::memory &d_field) -> double {
        kReduceMax(d_field, d_partials, npts, NUM_BLOCKS);
        d_partials.copyTo(partials_host.data());
        double m = 0.0;
        for (int i = 0; i < NUM_BLOCKS; ++i)
            if (partials_host[i] > m) m = partials_host[i];
        return m;
    };

    printf("\n--- N = %d ---\n", N);
    printf("%8s  %12s  %12s  %12s  %12s\n",
           "iter", "mass_res", "u_res", "p_res", "max|du|");

    device.finish();
    auto t_start = std::chrono::high_resolution_clock::now();

    int    converged_at = -1;
    double last_mass    = 0.0;
    double last_ures    = 0.0;

    for (int iter = 1; iter <= P.maxiter; ++iter) {
        // 1. Rhie-Chow face velocities (uses aP0)
        kFaceVel(d_u, d_v, d_p, d_aP0, d_uf, d_vf, h);

        // 2. LHS upwind coefficients (1st-order, M-matrix; relaxed aP for SOR)
        kUpwind(d_uf, d_vf, d_aE, d_aW, d_aN, d_aS, d_aP, d_aP0, h, P.Re, P.alpha_u);

        // 3. Momentum RHS (defect-correction blend) + MMS source
        kMomRHS(d_u, d_v, d_p, d_uf, d_vf, d_aP, d_bu, d_bv,
                h, P.Re, P.efac, P.alpha_u, P.dc_blend, P.rhs_scheme);
        kSrc(d_bu, d_bv, h, P.Re);

        // 4. SOR on u, v
        for (int s = 0; s < P.mom_sweeps; ++s) {
            kSOR(d_aE, d_aW, d_aN, d_aS, d_aP, d_bu, d_u, P.omega_mom, 0);
            kSOR(d_aE, d_aW, d_aN, d_aS, d_aP, d_bu, d_u, P.omega_mom, 1);
        }
        for (int s = 0; s < P.mom_sweeps; ++s) {
            kSOR(d_aE, d_aW, d_aN, d_aS, d_aP, d_bv, d_v, P.omega_mom, 0);
            kSOR(d_aE, d_aW, d_aN, d_aS, d_aP, d_bv, d_v, P.omega_mom, 1);
        }
        kSORRes(d_aE, d_aW, d_aN, d_aS, d_aP, d_bu, d_u, d_res);
        double u_res = reduceL2(d_res);
        last_ures = u_res;

        // 5. Apply MMS BCs to u*, v*
        kBCs(d_u, d_v, d_p, h);

        // 6. Pressure correction setup
        kZero(d_pp, npts);
        kFaceVel(d_u, d_v, d_p, d_aP0, d_uf_star, d_vf_star, h);
        kPC(d_uf_star, d_vf_star, d_aP0,
            d_aEp, d_aWp, d_aNp, d_aSp, d_aPp, d_bp);

        // 7. SOR on pp
        for (int s = 0; s < P.press_sweeps; ++s) {
            kSOR(d_aEp, d_aWp, d_aNp, d_aSp, d_aPp, d_bp, d_pp, P.omega_press, 0);
            kSOR(d_aEp, d_aWp, d_aNp, d_aSp, d_aPp, d_bp, d_pp, P.omega_press, 1);
        }
        kSORRes(d_aEp, d_aWp, d_aNp, d_aSp, d_aPp, d_bp, d_pp, d_res);
        double p_res = reduceL2(d_res);

        // 8. Correct u, v, p; reapply BCs (re-pins p[0,0] to exact)
        kCorr(d_u, d_v, d_p, d_pp, d_aP0, P.alpha_p);
        kBCs(d_u, d_v, d_p, h);

        // 9. Mass residual (post-correction face velocities, uses aP)
        kFaceVel(d_u, d_v, d_p, d_aP, d_uf, d_vf, h);
        kMassRes(d_uf, d_vf, d_res);
        double mass_res = reduceL2(d_res);
        last_mass = mass_res;

        // 10. Iterate-stagnation gate: max|u-u_prev|, max|v-v_prev|
        kIterDiff(d_u, d_v, d_u_prev, d_v_prev, d_diff);
        double max_du = reduceMax(d_diff);
        d_u_prev.copyFrom(d_u);
        d_v_prev.copyFrom(d_v);

        bool converged = (iter > 1) && (max_du < P.tol);

        if (iter % P.print_freq == 0 || iter <= 5 || converged) {
            printf("%8d  %12.5e  %12.5e  %12.5e  %12.5e\n",
                   iter, mass_res, u_res, p_res, max_du);
        }
        if (converged) { converged_at = iter; break; }
    }

    device.finish();
    auto t_end = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(t_end - t_start).count();
    if (converged_at > 0)
        printf("converged after %d iters  (u_res=%.3e, mass_res=%.3e, wall=%.2fs)\n",
               converged_at, last_ures, last_mass, elapsed);
    else
        printf("DID NOT converge after %d iters  (u_res=%.3e, mass_res=%.3e, wall=%.2fs)\n",
               P.maxiter, last_ures, last_mass, elapsed);

    // ---- Copy back, compute L2 errors on host ----
    std::vector<double> u(npts), v(npts), p(npts);
    d_u.copyTo(u.data());
    d_v.copyTo(v.data());
    d_p.copyTo(p.data());

    Errors e;
    e.l2_u = l2Error(u, N, h, 'u', false);
    e.l2_v = l2Error(v, N, h, 'v', false);
    e.l2_p = l2Error(p, N, h, 'p', true);
    e.iters = (converged_at > 0) ? converged_at : P.maxiter;
    e.mass_res = last_mass;
    return e;
}

// ----------------------------------------------------------------------------
int main(int argc, char **argv)
{
    if (argc < 2) {
        printf("Usage: %s --cpu|--openmp|--gpu [input_file]\n", argv[0]);
        printf("  Default input_file: cavity_mms.input\n");
        return 0;
    }

    occa::device device;
    if      (strstr(argv[1], "--gpu"))    device.setup({{"mode", "CUDA"},  {"device_id", 0}});
    else if (strstr(argv[1], "--openmp")) device.setup({{"mode", "OpenMP"}});
    else                                  device.setup({{"mode", "Serial"}});
    occa::setDevice(device);

    Params P;
    const char *inputFile = (argc > 2) ? argv[2] : "cavity_mms.input";
    parseInput(inputFile, P);

    const char *scheme_name = (P.rhs_scheme == 2) ? "WENO5"
                            : (P.rhs_scheme == 1) ? "MUSCL"
                            : "central+diss";
    printf("=== Cavity MMS convergence (Taylor-Green, OCCA) ===\n");
    printf("Device: %s\n", device.mode().c_str());
    printf("Re=%.0f  dc_blend=%.2f  rhs_scheme=%d (%s)  tol=%.1e  maxiter=%d\n",
           P.Re, P.dc_blend, P.rhs_scheme, scheme_name, P.tol, P.maxiter);
    printf("alpha_u=%.2f  alpha_p=%.2f  omega_mom=%.2f  omega_press=%.2f\n",
           P.alpha_u, P.alpha_p, P.omega_mom, P.omega_press);
    printf("mom_sweeps=%d  press_sweeps=%d  efac=%.2f\n",
           P.mom_sweeps, P.press_sweeps, P.efac);
    printf("N values:");
    for (int N : P.N_list) printf(" %d", N);
    printf("\n");

    std::vector<Errors> errs;
    for (int N : P.N_list) errs.push_back(runOne(device, N, P));

    printf("\n=== Convergence summary ===\n");
    printf("%6s  %12s  %12s  %12s  %8s  %8s  %8s\n",
           "N", "L2(u)", "L2(v)", "L2(p)", "rate_u", "rate_v", "rate_p");
    for (size_t k = 0; k < P.N_list.size(); k++) {
        if (k == 0) {
            printf("%6d  %12.4e  %12.4e  %12.4e  %8s  %8s  %8s\n",
                   P.N_list[k], errs[k].l2_u, errs[k].l2_v, errs[k].l2_p,
                   "-", "-", "-");
        } else {
            double ratio = (double)P.N_list[k] / (double)P.N_list[k - 1];
            double ru = std::log(errs[k - 1].l2_u / errs[k].l2_u) / std::log(ratio);
            double rv = std::log(errs[k - 1].l2_v / errs[k].l2_v) / std::log(ratio);
            double rp = std::log(errs[k - 1].l2_p / errs[k].l2_p) / std::log(ratio);
            printf("%6d  %12.4e  %12.4e  %12.4e  %8.3f  %8.3f  %8.3f\n",
                   P.N_list[k], errs[k].l2_u, errs[k].l2_v, errs[k].l2_p,
                   ru, rv, rp);
        }
    }
    return 0;
}

#undef IDX
