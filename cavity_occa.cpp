// 2D driven-cavity SIMPLE solver — OCCA host driver.
//
// Orchestrates the kernels in okl/cavity_kernels.okl and okl/cavity_reduce.okl
// to run the same SIMPLE + Rhie-Chow + defect-correction algorithm as the
// CPU reference in ../cavity/cavity.cpp.  Linear solver is red-black SOR on
// device (differs from CPU lexicographic Gauss-Seidel — converged field
// should match, per-iter residual trajectory will not).
//
// Usage: ./cavity_occa --cpu|--openmp|--gpu [input_file]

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
// Ghia et al. (1982) reference data for validation
// ----------------------------------------------------------------------------
static const int nghia = 17;
static const double ghia_y[] = {
    0.0, 0.0547, 0.0625, 0.0703, 0.1016, 0.1719, 0.2813,
    0.4531, 0.5, 0.6172, 0.7344, 0.8516,
    0.9531, 0.9609, 0.9688, 0.9766, 1.0
};
static const double ghia_u_100[] = {
    0.0, -0.03717, -0.04192, -0.04775, -0.06434, -0.10150, -0.15662,
    -0.21090, -0.20581, -0.13641, 0.00332, 0.23151,
    0.68717, 0.73722, 0.78871, 0.84123, 1.0
};
static const double ghia_u_400[] = {
    0.0, -0.08186, -0.09266, -0.10338, -0.14612, -0.24299, -0.32726,
    -0.17119, -0.11477, 0.02135, 0.16256, 0.29093,
    0.55892, 0.61756, 0.68439, 0.75837, 1.0
};
static const double ghia_u_1000[] = {
    0.0, -0.18109, -0.20196, -0.22220, -0.29730, -0.38289, -0.27805,
    -0.10648, -0.06080, 0.05702, 0.18719, 0.33304,
    0.46604, 0.51117, 0.57492, 0.65928, 1.0
};
static const double ghia_x[] = {
    0.0, 0.0625, 0.0703, 0.0781, 0.0938, 0.1563, 0.2266,
    0.2344, 0.5, 0.8047, 0.8594, 0.9063,
    0.9453, 0.9531, 0.9609, 0.9688, 1.0
};
static const double ghia_v_100[] = {
    0.0, 0.09233, 0.10091, 0.10890, 0.12317, 0.16077, 0.17507,
    0.17527, 0.05454, -0.24533, -0.22445, -0.16914,
    -0.10313, -0.08864, -0.07391, -0.05906, 0.0
};
static const double ghia_v_400[] = {
    0.0, 0.18360, 0.19713, 0.20920, 0.22965, 0.28124, 0.30203,
    0.30174, 0.05186, -0.38598, -0.44993, -0.23827,
    -0.22847, -0.19254, -0.15663, -0.12146, 0.0
};
static const double ghia_v_1000[] = {
    0.0, 0.27485, 0.29012, 0.30353, 0.32627, 0.37095, 0.33075,
    0.32235, 0.02526, -0.31966, -0.42665, -0.51550,
    -0.39188, -0.33714, -0.27669, -0.21388, 0.0
};

static double interpolate(const double *field, int N, double x, double y)
{
    double h = 1.0 / N;
    double fi = x / h - 0.5;
    double fj = y / h - 0.5;
    int i0 = (int)std::floor(fi);
    int j0 = (int)std::floor(fj);
    i0 = std::max(0, std::min(i0, N - 2));
    j0 = std::max(0, std::min(j0, N - 2));
    double wx = std::max(0.0, std::min(fi - i0, 1.0));
    double wy = std::max(0.0, std::min(fj - j0, 1.0));
    return (1 - wx) * (1 - wy) * field[IDX(i0,     j0    )]
         + wx       * (1 - wy) * field[IDX(i0 + 1, j0    )]
         + (1 - wx) * wy       * field[IDX(i0,     j0 + 1)]
         + wx       * wy       * field[IDX(i0 + 1, j0 + 1)];
}

// ----------------------------------------------------------------------------
// Input parameters
// ----------------------------------------------------------------------------
struct Params {
    int    N            = 64;
    double Re           = 100.0;
    int    maxiter      = 20000;
    double tol          = 1.0e-6;
    double alpha_u      = 0.7;
    double alpha_p      = 0.3;
    double omega_mom    = 1.2;
    double omega_press  = 1.0;
    int    mom_sweeps   = 5;
    int    press_sweeps = 30;
    double efac         = 0.5;
    double dc_blend     = 0.0;
    int    rhs_scheme   = 0;
    int    print_freq   = 100;
};

static void parseInput(const char *path, Params &P)
{
    FILE *fp = fopen(path, "r");
    if (!fp) {
        printf("No input file '%s', using defaults\n", path);
        return;
    }
    char line[256];
    while (fgets(line, sizeof(line), fp)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        sscanf(line, "N %d",           &P.N);
        sscanf(line, "Re %lf",         &P.Re);
        sscanf(line, "maxiter %d",     &P.maxiter);
        sscanf(line, "tol %lf",        &P.tol);
        sscanf(line, "alpha_u %lf",    &P.alpha_u);
        sscanf(line, "alpha_p %lf",    &P.alpha_p);
        sscanf(line, "omega_mom %lf",  &P.omega_mom);
        sscanf(line, "omega_press %lf",&P.omega_press);
        sscanf(line, "mom_sweeps %d",  &P.mom_sweeps);
        sscanf(line, "press_sweeps %d",&P.press_sweeps);
        sscanf(line, "efac %lf",       &P.efac);
        sscanf(line, "dc_blend %lf",   &P.dc_blend);
        sscanf(line, "rhs_scheme %d",  &P.rhs_scheme);
        sscanf(line, "print_freq %d",  &P.print_freq);
    }
    fclose(fp);
}

// ----------------------------------------------------------------------------
int main(int argc, char **argv)
{
    if (argc < 2) {
        printf("Usage: %s --cpu|--openmp|--gpu [input_file]\n", argv[0]);
        printf("  Default input_file: cavity.input\n");
        return 0;
    }

    occa::device device;
    if      (strstr(argv[1], "--gpu"))    device.setup({{"mode", "CUDA"},  {"device_id", 0}});
    else if (strstr(argv[1], "--openmp")) device.setup({{"mode", "OpenMP"}});
    else                                  device.setup({{"mode", "Serial"}});
    occa::setDevice(device);

    Params P;
    const char *inputFile = (argc > 2) ? argv[2] : "cavity.input";
    parseInput(inputFile, P);

    const int N = P.N;
    const double h = 1.0 / N;
    const int npts = N * N;

    const char *scheme_name = (P.rhs_scheme == 2) ? "WENO5"
                            : (P.rhs_scheme == 1) ? "MUSCL"
                            :                       "central+diss";
    printf("=== 2D Driven Cavity Solver (OCCA: SIMPLE + Defect Correction) ===\n");
    printf("Device: %s\n", device.mode().c_str());
    printf("N=%d  Re=%.0f  maxiter=%d  tol=%.1e\n", N, P.Re, P.maxiter, P.tol);
    printf("alpha_u=%.2f  alpha_p=%.2f  omega_mom=%.2f  omega_press=%.2f\n",
           P.alpha_u, P.alpha_p, P.omega_mom, P.omega_press);
    printf("mom_sweeps=%d  press_sweeps=%d  efac=%.2f  dc_blend=%.2f  rhs_scheme=%d (%s)\n\n",
           P.mom_sweeps, P.press_sweeps, P.efac, P.dc_blend, P.rhs_scheme, scheme_name);

    // ---- Build kernels ----
    const int TPB = 256;
    const int BLOCK_SIZE = 256;
    const int NUM_BLOCKS = 64;

    occa::properties kprops;
    kprops["defines/N"]   = N;
    kprops["defines/TPB"] = TPB;
    kprops["compiler_flags"] = "-O3";

    occa::properties rprops;
    rprops["defines/BLOCK_SIZE"] = BLOCK_SIZE;
    rprops["compiler_flags"] = "-O3";

    const std::string kpath = std::string(CAVITY_OKL_DIR) + "/cavity_kernels.okl";
    const std::string rpath = std::string(CAVITY_OKL_DIR) + "/cavity_reduce.okl";

    occa::kernel kApplyBCs     = device.buildKernel(kpath, "apply_bcs",                kprops);
    occa::kernel kFaceVel      = device.buildKernel(kpath, "compute_face_velocities", kprops);
    occa::kernel kUpwind       = device.buildKernel(kpath, "compute_upwind_coeffs",   kprops);
    occa::kernel kMomRHS       = device.buildKernel(kpath, "build_momentum_rhs",      kprops);
    occa::kernel kPC           = device.buildKernel(kpath, "build_pressure_correction",kprops);
    occa::kernel kCorr         = device.buildKernel(kpath, "correct_velocity_pressure",kprops);
    occa::kernel kSOR          = device.buildKernel(kpath, "sor_sweep",               kprops);
    occa::kernel kSORRes       = device.buildKernel(kpath, "compute_sor_residual_sq", kprops);
    occa::kernel kMassRes      = device.buildKernel(kpath, "compute_mass_divergence_sq",kprops);
    occa::kernel kZero         = device.buildKernel(kpath, "zero_array",              kprops);
    occa::kernel kFill         = device.buildKernel(kpath, "fill_array",              kprops);
    occa::kernel kReduceSum    = device.buildKernel(rpath, "reduce_sum",              rprops);

    // ---- Allocate device memory ----
    auto alloc = [&](size_t n) { return device.malloc<double>(n); };
    occa::memory d_u       = alloc(npts);
    occa::memory d_v       = alloc(npts);
    occa::memory d_p       = alloc(npts);
    occa::memory d_uf      = alloc(npts);
    occa::memory d_vf      = alloc(npts);
    occa::memory d_uf_star = alloc(npts);
    occa::memory d_vf_star = alloc(npts);
    occa::memory d_aE      = alloc(npts);
    occa::memory d_aW      = alloc(npts);
    occa::memory d_aN      = alloc(npts);
    occa::memory d_aS      = alloc(npts);
    occa::memory d_aP      = alloc(npts);
    occa::memory d_aP0     = alloc(npts);
    occa::memory d_bu      = alloc(npts);
    occa::memory d_bv      = alloc(npts);
    occa::memory d_aEp     = alloc(npts);
    occa::memory d_aWp     = alloc(npts);
    occa::memory d_aNp     = alloc(npts);
    occa::memory d_aSp     = alloc(npts);
    occa::memory d_aPp     = alloc(npts);
    occa::memory d_bp      = alloc(npts);
    occa::memory d_pp      = alloc(npts);
    occa::memory d_res     = alloc(npts);
    occa::memory d_partials = device.malloc<double>(NUM_BLOCKS);

    // ---- Initialize: u=v=p=0, aP=aP0=1, apply BCs ----
    kZero(d_u,  npts);  kZero(d_v,  npts);  kZero(d_p,  npts);
    kZero(d_uf, npts);  kZero(d_vf, npts);
    kZero(d_uf_star, npts); kZero(d_vf_star, npts);
    kFill(d_aP, 1.0, npts);
    kFill(d_aP0, 1.0, npts);
    kApplyBCs(d_u, d_v, d_p);

    std::vector<double> partials_host(NUM_BLOCKS);
    auto reduceL2 = [&](occa::memory &d_field) -> double {
        kReduceSum(d_field, d_partials, npts, NUM_BLOCKS);
        d_partials.copyTo(partials_host.data());
        double sum = 0.0;
        for (int i = 0; i < NUM_BLOCKS; ++i) sum += partials_host[i];
        const int interior = (N - 2) * (N - 2);
        return std::sqrt(sum / std::max(interior, 1));
    };

    // ---- SIMPLE outer loop ----
    printf("%6s  %12s  %12s  %12s\n", "iter", "mass_res", "u_res", "p_res");
    printf("------  ------------  ------------  ------------\n");

    device.finish();
    auto t_start = std::chrono::high_resolution_clock::now();

    double mass_res = 0.0;
    int iters_done = 0;
    for (int iter = 1; iter <= P.maxiter; ++iter) {
        iters_done = iter;

        // 1. Rhie-Chow face velocities (use aP0)
        kFaceVel(d_u, d_v, d_p, d_aP0, d_uf, d_vf, h);

        // 2. LHS upwind coefficients
        kUpwind(d_uf, d_vf, d_aE, d_aW, d_aN, d_aS, d_aP, d_aP0, h, P.Re, P.alpha_u);

        // 3. Momentum RHS
        kMomRHS(d_u, d_v, d_p, d_uf, d_vf, d_aP, d_bu, d_bv,
                h, P.Re, P.efac, P.alpha_u, P.dc_blend, P.rhs_scheme);

        // 4. SOR on u and v (red-black)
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

        // 5. Apply BCs to u*, v*
        kApplyBCs(d_u, d_v, d_p);

        // 6. Pressure correction setup: zero pp, recompute face vels from u*/v*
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

        // 8. Correct u, v, p
        kCorr(d_u, d_v, d_p, d_pp, d_aP0, P.alpha_p);
        kApplyBCs(d_u, d_v, d_p);

        // 9. Mass residual from post-correction face velocities (CPU uses aP)
        kFaceVel(d_u, d_v, d_p, d_aP, d_uf, d_vf, h);
        kMassRes(d_uf, d_vf, d_res);
        mass_res = reduceL2(d_res);

        if (iter % P.print_freq == 0 || iter <= 20 || mass_res < P.tol) {
            printf("%6d  %12.5e  %12.5e  %12.5e\n", iter, mass_res, u_res, p_res);
        }
        if (mass_res < P.tol) {
            printf("\nConverged after %d iterations (mass_res = %.3e)\n", iter, mass_res);
            break;
        }
        if (iter == P.maxiter) {
            printf("\nDid not converge after %d iterations (mass_res = %.3e)\n",
                   P.maxiter, mass_res);
        }
    }

    device.finish();
    auto t_end = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double>(t_end - t_start).count();
    printf("Wall time: %.2f seconds  (%d iters, %.3f ms/iter)\n\n",
           elapsed, iters_done, 1e3 * elapsed / std::max(iters_done, 1));

    // ---- Copy back for output ----
    std::vector<double> u(npts), v(npts), p(npts);
    d_u.copyTo(u.data());
    d_v.copyTo(v.data());
    d_p.copyTo(p.data());

    // Centerline profiles
    FILE *fout = fopen("cavity_profiles.dat", "w");
    fprintf(fout, "# Driven cavity Re=%.0f N=%d\n", P.Re, N);
    fprintf(fout, "\n# u-velocity along x=0.5 (vertical centerline)\n");
    fprintf(fout, "# %10s %14s\n", "y", "u");
    const int nsamp = 101;
    for (int k = 0; k < nsamp; ++k) {
        double y = (double)k / (nsamp - 1);
        fprintf(fout, "  %12.6f %14.8f\n", y, interpolate(u.data(), N, 0.5, y));
    }
    fprintf(fout, "\n# v-velocity along y=0.5 (horizontal centerline)\n");
    fprintf(fout, "# %10s %14s\n", "x", "v");
    for (int k = 0; k < nsamp; ++k) {
        double x = (double)k / (nsamp - 1);
        fprintf(fout, "  %12.6f %14.8f\n", x, interpolate(v.data(), N, x, 0.5));
    }
    fclose(fout);
    printf("Centerline profiles written to cavity_profiles.dat\n");

    // Full 2D field
    FILE *ffield = fopen("cavity_field.dat", "w");
    fprintf(ffield, "# 2D Driven Cavity field data (OCCA)\n");
    fprintf(ffield, "# N=%d Re=%.0f h=%.10f scheme=%d\n", N, P.Re, h, P.rhs_scheme);
    fprintf(ffield, "# Grid: cell-centered, N x N. Row-major (j outer, i inner).\n");
    fprintf(ffield, "# Columns: x y u v p\n");
    for (int j = 0; j < N; ++j) {
        for (int i = 0; i < N; ++i) {
            double x = (i + 0.5) * h;
            double y = (j + 0.5) * h;
            int ij = IDX(i, j);
            fprintf(ffield, "%14.8f %14.8f %16.10e %16.10e %16.10e\n",
                    x, y, u[ij], v[ij], p[ij]);
        }
    }
    fclose(ffield);
    printf("Full 2D field written to cavity_field.dat\n");

    // Ghia validation
    const double *ghia_u_ref = ghia_u_100;
    const double *ghia_v_ref = ghia_v_100;
    if (P.Re > 350 && P.Re < 450) { ghia_u_ref = ghia_u_400;  ghia_v_ref = ghia_v_400; }
    if (P.Re > 900)                { ghia_u_ref = ghia_u_1000; ghia_v_ref = ghia_v_1000; }

    printf("\nComparison with Ghia et al. (1982), Re=%.0f:\n", P.Re);
    printf("\n  u-velocity along vertical centerline (x=0.5):\n");
    printf("  %10s  %12s  %12s  %12s\n", "y", "computed", "Ghia", "error");
    double l2_u = 0.0;
    for (int k = 0; k < nghia; ++k) {
        double uc = interpolate(u.data(), N, 0.5, ghia_y[k]);
        double err = uc - ghia_u_ref[k];
        l2_u += err * err;
        printf("  %10.4f  %12.6f  %12.6f  %12.6f\n", ghia_y[k], uc, ghia_u_ref[k], err);
    }
    printf("  L2 error: %.6e\n", std::sqrt(l2_u / nghia));

    printf("\n  v-velocity along horizontal centerline (y=0.5):\n");
    printf("  %10s  %12s  %12s  %12s\n", "x", "computed", "Ghia", "error");
    double l2_v = 0.0;
    for (int k = 0; k < nghia; ++k) {
        double vc = interpolate(v.data(), N, ghia_x[k], 0.5);
        double err = vc - ghia_v_ref[k];
        l2_v += err * err;
        printf("  %10.4f  %12.6f  %12.6f  %12.6f\n", ghia_x[k], vc, ghia_v_ref[k], err);
    }
    printf("  L2 error: %.6e\n", std::sqrt(l2_v / nghia));

    return 0;
}

#undef IDX
