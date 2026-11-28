/* ****************************************************************** **
**    OpenSees - Open System for Earthquake Engineering Simulation    **
**          Pacific Earthquake Engineering Research Center            **
**                                                                    **
**                                                                    **
** (C) Copyright 1999, The Regents of the University of California    **
** All Rights Reserved.                                               **
**                                                                    **
** Commercial use of this program without express permission of the   **
** University of California, Berkeley, is strictly prohibited.  See   **
** file 'COPYRIGHT'  in main directory for information on usage and   **
** redistribution,  and for a DISCLAIMER OF ALL WARRANTIES.           **
**                                                                    **
** Developed by:                                                      **
**   Frank McKenna (fmckenna@ce.berkeley.edu)                         **
**   Gregory L. Fenves (fenves@ce.berkeley.edu)                       **
**   Filip C. Filippou (filippou@ce.berkeley.edu)                     **
**                                                                    **
** ****************************************************************** */

#include <CudaExplicitAlpha.h>
#include <CudaBcsrLinSOE.h>
#include <DistributedCudaBcsrLinSOE.h>
#include <AnalysisModel.h>
#include <Channel.h>
#include <DOF_Group.h>
#include <DOF_GrpIter.h>
#include <FE_EleIter.h>
#include <FE_Element.h>
#include <FEM_ObjectBroker.h>
#include <Integrator.h>
#include <Matrix.h>
#include <OPS_Globals.h>
#include <LinearSOE.h>
#include <Vector.h>
#include <classTags.h>
#include <elementAPI.h>
#include <cmath>
#include <Domain.h>
#include <Element.h>
#include <Node.h>
#include <cstring>
#include <cstdlib>
#include <algorithm>

#include "CudaCsrMatrix.h"
#include "CudaDirectSparseSolver.h"
#include "CudaUtils.h"
#include "PhaseTimers.h"  // PHASETIMERS
#include <cuda_runtime.h>
#include <cusparse.h>
#include <thrust/device_vector.h>
#include <thrust/memory.h>
#include <thrust/inner_product.h>
#include <thrust/execution_policy.h>
#include <functional>
#include <vector>

using thrust::raw_pointer_cast;

using namespace CudaUtils;



// Kolay-Ricles midpoint-rule integrator on GPU (CudaBcsrLinSOE + cuDSS).
// Per step: GPU predictor -> equilibrium at t + alphaF*dt -> Linear solve -> update.
// Device scalar type T follows SOE precision (dDDI=double, dFFI=float); host stays double.

namespace {

// --- Templated device kernels ---

template<typename T>
__global__ void kernelAxpy(int n, T alpha, const T *x, T *y)
{
    const int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        y[i] += alpha * x[i];
    }
}

// Midpoint predictor + alpha-interpolated response at t + alphaF*dt.
// alphaSol1 holds alpha^{-1} M Uddot_n. Since A = alphaF*alpha + (alphaM - alphaF)*M,
// alpha^{-1} A Uddot_n = alphaF*Uddot_n + (alphaM - alphaF)*alphaSol1: no second solve.
template<typename T>
__global__ void kernelNewStep(int n, T dt, T gamma, T alphaF, T alphaM, T *U, T *Udot,
                              const T *Uddot, T *alphaSol1, T *Ualpha, T *Ualphadot, T *Ualphadotdot,
                              int incrementalAccel, int alphaClose)
{
    const int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const T ut = U[i];
        const T utdot = Udot[i];
        const T utddot = Uddot[i];
        const T sol1 = alphaSol1[i];
        const T uhat = dt * sol1;  // Udot_hat = dt * alpha_1 * Uddot_n
        alphaSol1[i] = uhat;
        const T un1 = ut + dt * utdot + (static_cast<T>(0.5) + gamma) * dt * uhat;
        const T udotn1 = utdot + uhat;
        U[i] = un1;
        Udot[i] = udotn1;
        // Alpha-level kinematics for equilibrium evaluation
        Ualpha[i] = (static_cast<T>(1.0) - alphaF) * ut + alphaF * un1;
        Ualphadot[i] = (static_cast<T>(1.0) - alphaF) * utdot + alphaF * udotn1;
        if (incrementalAccel) {
            Ualphadotdot[i] = utddot;
        } else if (alphaClose) {
            Ualphadotdot[i] = (static_cast<T>(1.0) - alphaM) * utddot;
        } else {
            Ualphadotdot[i] = utddot - (alphaF * utddot + (alphaM - alphaF) * sol1);  // alpha_3 * Uddot_n
        }
    }
}

// y = d .* x and y = b ./ d for a diagonal mass matrix d.
template<typename T>
__global__ void kernelDiagMul(int n, const T *d, const T *x, T *y)
{
    const int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        y[i] = d[i] * x[i];
    }
}

template<typename T>
__global__ void kernelDiagDiv(int n, const T *d, const T *b, T *y)
{
    const int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        y[i] = b[i] / d[i];
    }
}

// -singleFactor helpers: y = a*x; r = b - w; dinv = 1/diag(M) from the device CSR of M.
template<typename T>
__global__ void kernelScaleCopy(int n, T a, const T *x, T *y)
{
    const int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        y[i] = a * x[i];
    }
}

template<typename T>
__global__ void kernelSub(int n, const T *b, const T *w, T *r)
{
    const int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        r[i] = b[i] - w[i];
    }
}

// CG direction update: p = z + beta*p
template<typename T>
__global__ void kernelXpby(int n, const T *z, T beta, T *p)
{
    const int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        p[i] = z[i] + beta * p[i];
    }
}

template<typename T>
__global__ void kernelDiagInvFromCsr(int n, const int *rowPtr, const int *colIdx, const T *values, T *dinv)
{
    const int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        T d = static_cast<T>(0.0);
        for (int k = rowPtr[i]; k < rowPtr[i + 1]; ++k) {
            if (colIdx[k] == i) {
                d = values[k];
            }
        }
        dinv[i] = (d != static_cast<T>(0.0)) ? static_cast<T>(1.0) / d : static_cast<T>(1.0);
    }
}

// Diagonal of a CSR matrix whose off-diagonal stored entries are all exactly zero and whose diagonal
// entries are all present and non-zero (a lumped mass matrix); false otherwise. One pass over nnz.
static bool csrDiagonalOnly(int n, const int *rowPtr, const int *colIdx, const double *values,
                            std::vector<double> &diag)
{
    if (n <= 0 || rowPtr == nullptr || colIdx == nullptr || values == nullptr)
        return false;
    diag.assign(static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        bool found = false;
        for (int k = rowPtr[i]; k < rowPtr[i + 1]; ++k) {
            if (colIdx[k] == i) {
                diag[i] = values[k];
                found = true;
            } else if (values[k] != 0.0) {
                return false;
            }
        }
        if (!found || diag[i] == 0.0)
            return false;
    }
    return true;
}

static int gridBlocks(int n, int blockSize = 256)
{
    return (n + blockSize - 1) / blockSize;
}

} // namespace

static constexpr int kMotionFields = 3;  // U, Udot, Uddot packed per node block

// Pimpl interface: double (host) / float|double (device) selected from SOE precision.
struct CudaExplicitAlpha::ImplBase {
    struct HostMotionPtrs {
        double *U;
        double *Udot;
        double *Uddot;
        double *Ut;       // step-start backup (maps to h_state_prev)
        double *Utdot;
        double *Utdotdot;
        double *Ualpha;   // response at t + alphaF*dt
        double *Ualphadot;
        double *Ualphadotdot;
    };

    virtual ~ImplBase() = default;

    virtual void allocate(int n, int alphaNumRhs) = 0;
    virtual void destroySolvers() = 0;
    virtual void shutdown() = 0;
    virtual void ensureAlphaBuffers(int alphaNumRhs) = 0;
    virtual int formOperators(CudaExplicitAlpha *integrator, CudaBcsrLinSOE *cudaSOE) = 0;
    virtual HostMotionPtrs ensureHostMotionBuffers(int n) = 0;
    virtual int newStepPredictor(CudaExplicitAlpha *integrator) = 0;
    virtual int launchPredictor(CudaExplicitAlpha *integrator) = 0;
    virtual int finishPredictor() = 0;
    virtual void discardPredictor() = 0;
    virtual bool predictorInFlight() const = 0;
    virtual int formUnbalance(CudaBcsrLinSOE *cudaSOE) = 0;
    virtual int updateState(CudaBcsrLinSOE *cudaSOE, bool incrementalAccel) = 0;
    virtual int applyStart(CudaExplicitAlpha *integrator, CudaBcsrLinSOE *cudaSOE) = 0;
    // -singleFactor: route the next SOE solve (A x = b) to the integrator's FGMRES (rank 0).
    virtual void armSingleFactorSolve(CudaBcsrLinSOE *cudaSOE, double alphaM, bool alphaClose) = 0;
    virtual void zeroState() = 0;
    virtual int getSize() const = 0;
};

template<typename T>
struct ImplT : CudaExplicitAlpha::ImplBase {
    int size = 0;
    int alphaNumRhs = 1;  // one RHS: alpha_3 Uddot_n follows from alpha^{-1} M Uddot_n
    int alphaLd = 0;      // column stride of d_alphaRhs / d_alphaSol (CuDSSBackend::denseLeadingDim)

    thrust::device_vector<T> d_state_cur;    // [U | Udot | Uddot]
    thrust::device_vector<T> d_state_alpha;  // [Ualpha | Ualphadot | Ualphadotdot]
    thrust::device_vector<T> d_w2;           // workspace for M^{-1} and solves
    thrust::device_vector<T> d_alphaRhs;     // RHS for alpha-operator solve(s)
    thrust::device_vector<T> d_alphaSol;     // alphaSol1 = alpha^{-1} M Uddot_n
    thrust::device_vector<T> d_massDiag;     // diagonal of M when M is diagonal (massDiagonal)
    bool massDiagonal = false;               // M products and solves element-wise
    // cuDSS hybrid settings of the linked SOE's solver (system ... -hybridMemoryMode 1), applied to matM,
    // matAlpha and matA, which are factorized here rather than by the SOE's solver.
    bool hybridMemoryMode = false;
    std::vector<size_t> hybridDeviceMemoryLimits;
    bool hybridExecuteMode = false;
    // -singleFactor: only matAlpha is factorized. The SOE solve with A uses FGMRES preconditioned by
    // matAlpha's factors (A = alphaF*alpha + (alphaM - alphaF)*M, so alpha^{-1}A has eigenvalues in
    // [alphaF, alphaM] for SPD operators); solves with M use FGMRES with a Jacobi preconditioner.
    bool singleFactor = false;
    double sfTol = 1.0e-12;
    int sfMaxIterA = 200;
    int sfMaxIterM = 1000;
    int sfRestartA = 30;
    int sfRestartM = 50;
    double sfAlphaM = 1.0;
    bool sfAlphaClose = false;
    bool sfLogAll = false;
    thrust::device_vector<T> d_invMassDiag;            // Jacobi preconditioner of M
    std::vector<thrust::device_vector<T>> kV, kZ;      // FGMRES bases (separate, aligned buffers)
    thrust::device_vector<T> kW, kR;
    bool sfFgmresM = false;                            // M solve by FGMRES (default: Jacobi-preconditioned CG)
    thrust::device_vector<T> cgR, cgZ, cgP, cgQ;       // CG work vectors of the M solve
    bool sfWarmStart = false;                          // -sfWarmStart: previous solution as initial guess
    thrust::device_vector<T> sfPrevM, sfPrevA;
    bool sfHavePrevM = false, sfHavePrevA = false;
    long sfCountA = 0, sfCountM = 0;
    int sfMinItA = 1 << 30, sfMaxItA = -1, sfMinItM = 1 << 30, sfMaxItM = -1;
    pinned_host_vector<double> h_state_cur;    // [U | Udot | Uddot]
    pinned_host_vector<double> h_state_prev;   // [Ut | Utdot | Utdotdot] step-start backup
    pinned_host_vector<double> h_state_alpha;  // [Ualpha | Ualphadot | Ualphadotdot]
    pinned_host_vector<double> h_stage;        // [U | Udot] of a predictor launched early (launchPredictor)
    bool inFlight = false;                     // launchPredictor work not yet consumed

    cusparseHandle_t cusparseHandle = nullptr;
    cudaStream_t stream = nullptr;           // cached SOE stream from getCudaStream()
    CudaCsrMatrix *matM = nullptr;             // mass operator M
    CudaCsrMatrix *matAlpha = nullptr;         // alpha = M + gamma*dt*C + beta*dt^2*K
    CudaCsrMatrix *matA = nullptr;             // A = alphaM*M + alphaF*gamma*dt*C + alphaF*beta*dt^2*K (snapshot; the predictor no longer needs it)
    int boundStructureRows = 0;
    int boundStructureNnz = 0;
    const int *boundRowPtr = nullptr;
    const int *boundColIdx = nullptr;

    int getSize() const override { return size; }

    T *devU() { return raw_pointer_cast(d_state_cur.data()); }
    T *devUdot() { return devU() + size; }
    T *devUddot() { return devU() + 2 * size; }
    const T *devU() const { return raw_pointer_cast(d_state_cur.data()); }
    const T *devUdot() const { return devU() + size; }
    const T *devUddot() const { return devU() + 2 * size; }
    T *devUalpha() { return raw_pointer_cast(d_state_alpha.data()); }
    T *devUalphadot() { return devUalpha() + size; }
    T *devUalphadotdot() { return devUalpha() + 2 * size; }

    void allocate(int n, int alphaNumRhsIn) override
    {
        size = n;
        alphaNumRhs = alphaNumRhsIn;
        const T zero = static_cast<T>(0.0);
        const std::size_t motionSize = static_cast<std::size_t>(kMotionFields * n);
        d_state_cur.assign(motionSize, zero);
        d_state_alpha.assign(motionSize, zero);
        d_w2.assign(n, zero);
        alphaLd = static_cast<int>(CuDSSBackend::denseLeadingDim(n, alphaNumRhs, sizeof(T)));
        d_alphaRhs.assign(static_cast<std::size_t>(alphaNumRhs) * alphaLd, zero);
        d_alphaSol.assign(static_cast<std::size_t>(alphaNumRhs) * alphaLd, zero);
    }

    HostMotionPtrs ensureHostMotionBuffers(int n) override
    {
        HostMotionPtrs buf{};
        if (n <= 0) {
            return buf;
        }
        const std::size_t un = static_cast<std::size_t>(n);
        const std::size_t motionSize = static_cast<std::size_t>(kMotionFields) * un;
        h_state_cur.resize(motionSize);
        h_state_prev.resize(motionSize);
        h_state_alpha.resize(motionSize);
        double *cur = raw_pointer_cast(h_state_cur.data());
        double *prev = raw_pointer_cast(h_state_prev.data());
        double *alpha = raw_pointer_cast(h_state_alpha.data());
        buf.U = cur;
        buf.Udot = cur + n;
        buf.Uddot = cur + 2 * n;
        buf.Ut = prev;
        buf.Utdot = prev + n;
        buf.Utdotdot = prev + 2 * n;
        buf.Ualpha = alpha;
        buf.Ualphadot = alpha + n;
        buf.Ualphadotdot = alpha + 2 * n;
        return buf;
    }

    void ensureAlphaBuffers(int alphaNumRhsIn) override
    {
        const int ld = static_cast<int>(CuDSSBackend::denseLeadingDim(size, alphaNumRhsIn, sizeof(T)));
        if (alphaNumRhsIn == alphaNumRhs && alphaLd == ld &&
            d_alphaSol.size() == static_cast<std::size_t>(alphaNumRhs) * ld) {
            return;
        }
        alphaNumRhs = alphaNumRhsIn;
        alphaLd = ld;
        const T zero = static_cast<T>(0.0);
        d_alphaRhs.assign(static_cast<std::size_t>(alphaNumRhs) * alphaLd, zero);
        d_alphaSol.assign(static_cast<std::size_t>(alphaNumRhs) * alphaLd, zero);
    }

    void destroySolvers() override
    {
        if (matAlpha != nullptr) {
            matAlpha->detachSharedSpmvPattern();
        }
        if (matA != nullptr) {
            matA->detachSharedSpmvPattern();
        }
        delete matAlpha;
        delete matA;
        delete matM;
        matM = nullptr;
        matAlpha = nullptr;
        matA = nullptr;
        boundStructureRows = 0;
        boundStructureNnz = 0;
        boundRowPtr = nullptr;
        boundColIdx = nullptr;
    }

    void shutdown() override
    {
        if (stream != nullptr) {
            cudaStreamSynchronize(stream);
        }
        cudaDeviceSynchronize();
        destroySolvers();
        if (cusparseHandle != nullptr) {
            cusparseDestroy(cusparseHandle);
            cusparseHandle = nullptr;
        }
        stream = nullptr;
    }

    void makeMatrixConfigs(CudaPrecision prec, CudaCsrMatrix::SolverConfig &solver,
                           CudaCsrMatrix::SpmvConfig &spmv, CudaCsrMatrix::ExecutionContext &exec,
                           const CuSparseBackend *sharedPattern = nullptr) const
    {
        solver = CudaCsrMatrix::SolverConfig{};
        solver.precision = prec;
        solver.syncAfterSolve = false;
        solver.hybridMemoryMode = hybridMemoryMode;
        solver.hybridDeviceMemoryLimits = hybridDeviceMemoryLimits;
        solver.hybridExecuteMode = hybridExecuteMode;
        exec.stream = stream;
        spmv.externalHandle = cusparseHandle;
        spmv.sharedPattern = sharedPattern;
    }

    int bindStream(CudaBcsrLinSOE *cudaSOE)
    {
        if (cudaSOE == nullptr) {
            return -1;
        }
        stream = static_cast<cudaStream_t>(cudaSOE->getCudaStream());
        return stream == nullptr ? -1 : 0;
    }

    void initCusparse()
    {
        if (cusparseHandle == nullptr) {
            cuSparseCheckError(cusparseCreate(&cusparseHandle), "cusparseCreate");
            cuSparseCheckError(cusparseSetStream(cusparseHandle, stream), "cusparseSetStream");
        }
    }

    void ensureMatrices(CudaPrecision prec)
    {
        initCusparse();
        if (matM == nullptr) {
            CudaCsrMatrix::SolverConfig solver;
            CudaCsrMatrix::SpmvConfig spmv;
            CudaCsrMatrix::ExecutionContext exec;
            makeMatrixConfigs(prec, solver, spmv, exec);
            matM = new CudaCsrMatrix(solver, spmv, exec);

            makeMatrixConfigs(prec, solver, spmv, exec, matM->getSpmvBackend());
            matAlpha = new CudaCsrMatrix(solver, spmv, exec);

            makeMatrixConfigs(prec, solver, spmv, exec, matM->getSpmvBackend());
            matA = new CudaCsrMatrix(solver, spmv, exec);
        }
    }

    int bindSharedStructure(CudaBcsrLinSOE *soe)
    {
        // Reuse one CSR pattern for matM, matAlpha, and matA (values differ).
        const int nnz = soe->getNumNonZeroValues();
        const int *rowPtr = soe->getDeviceRowPtrs();
        const int *colIdx = soe->getDeviceColIndices();
        if (rowPtr == nullptr || colIdx == nullptr) {
            opserr << "ERROR CudaExplicitAlpha::bindSharedStructure - null device CSR indices "
                   << "(size=" << size << " nnz=" << nnz << " rowPtr=" << rowPtr
                   << " colIdx=" << colIdx << ")\n";
            return -1;
        }

        const bool samePattern = boundStructureRows == size && boundStructureNnz == nnz && boundRowPtr == rowPtr &&
                                 boundColIdx == colIdx && matM != nullptr && matM->isStructureBound();

        if (!samePattern) {
            if (matM != nullptr && matM->isStructureBound()) {
                matM->reset();
                matAlpha->reset();
                matA->reset();
            }
            if (matM->bindStructure(size, nnz, rowPtr, colIdx) != 0) {
                opserr << "ERROR CudaExplicitAlpha::bindSharedStructure - matM->bindStructure failed\n";
                return -1;
            }
            if (matAlpha->bindStructure(size, nnz, rowPtr, colIdx) != 0) {
                opserr << "ERROR CudaExplicitAlpha::bindSharedStructure - matAlpha->bindStructure failed\n";
                return -1;
            }
            if (matA->bindStructure(size, nnz, rowPtr, colIdx) != 0) {
                opserr << "ERROR CudaExplicitAlpha::bindSharedStructure - matA->bindStructure failed\n";
                return -1;
            }
            boundStructureRows = size;
            boundStructureNnz = nnz;
            boundRowPtr = rowPtr;
            boundColIdx = colIdx;
        }
        return 0;
    }

    // ---- -singleFactor: FGMRES (right-preconditioned, restarted, x0 = 0) on the integrator stream ----
    double sfDot(const T *a, const T *b) const
    {
        return static_cast<double>(thrust::inner_product(thrust::cuda::par.on(stream), thrust::device_pointer_cast(a),
                                                         thrust::device_pointer_cast(a) + size,
                                                         thrust::device_pointer_cast(b), static_cast<T>(0.0)));
    }
    double sfNorm(const T *a) const { return std::sqrt(sfDot(a, a)); }
    void sfAxpy(double a, const T *x, T *y) const
    {
        kernelAxpy<<<gridBlocks(size), 256, 0, stream>>>(size, static_cast<T>(a), x, y);
    }
    void sfScale(double a, const T *x, T *y) const
    {
        kernelScaleCopy<<<gridBlocks(size), 256, 0, stream>>>(size, static_cast<T>(a), x, y);
    }
    void sfEnsureKrylov(int m)
    {
        const std::size_t n = static_cast<std::size_t>(size);
        if (static_cast<int>(kV.size()) < m + 1) {
            kV.resize(m + 1);
        }
        if (static_cast<int>(kZ.size()) < m) {
            kZ.resize(m);
        }
        for (auto &v : kV) {
            if (v.size() != n) v.assign(n, static_cast<T>(0.0));
        }
        for (auto &v : kZ) {
            if (v.size() != n) v.assign(n, static_cast<T>(0.0));
        }
        if (kW.size() != n) kW.assign(n, static_cast<T>(0.0));
        if (kR.size() != n) kR.assign(n, static_cast<T>(0.0));
    }

    // Solves Op x = b from x0 (zero when x0 is null; -sfWarmStart passes the previous solution of the same
    // operator). Returns 0 if ||b - Op x|| <= tol ||b|| (GMRES estimate), 1 if not converged within maxIter,
    // < 0 on an operator failure or a non-finite residual.
    int sfFgmres(const std::function<int(const T *, T *)> &applyOp, const std::function<int(const T *, T *)> &applyPrec,
                 const T *b, T *x, int restart, int maxIter, int &iters, double &relres, const T *x0 = nullptr)
    {
        sfEnsureKrylov(restart);
        T *r = raw_pointer_cast(kR.data());
        T *w = raw_pointer_cast(kW.data());
        const std::size_t bytes = static_cast<std::size_t>(size) * sizeof(T);
        iters = 0;
        relres = 0.0;
        const double bnorm = sfNorm(b);
        if (!std::isfinite(bnorm)) {
            return -4;
        }
        if (bnorm == 0.0) {
            cudaMemsetAsync(x, 0, bytes, stream);
            return 0;
        }
        if (x0 != nullptr) {
            cudaMemcpyAsync(x, x0, bytes, cudaMemcpyDeviceToDevice, stream);
            if (applyOp(x, w) != 0) return -3;
            kernelSub<<<gridBlocks(size), 256, 0, stream>>>(size, b, w, r);
        } else {
            cudaMemcpyAsync(r, b, bytes, cudaMemcpyDeviceToDevice, stream);
            cudaMemsetAsync(x, 0, bytes, stream);
        }
        const int ld = restart + 1;
        std::vector<double> H(static_cast<std::size_t>(ld) * restart), cs(restart), sn(restart), g(ld), y(restart);
        auto h = [&](int i, int j) -> double & { return H[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * ld]; };
        double beta = (x0 != nullptr) ? sfNorm(r) : bnorm;
        relres = beta / bnorm;
        if (!std::isfinite(relres)) return -4;
        if (relres <= sfTol) return 0;
        while (true) {
            sfScale(1.0 / beta, r, raw_pointer_cast(kV[0].data()));
            std::fill(g.begin(), g.end(), 0.0);
            g[0] = beta;
            int k = 0;
            bool done = false;
            for (int j = 0; j < restart; ++j) {
                T *vj = raw_pointer_cast(kV[j].data());
                T *zj = raw_pointer_cast(kZ[j].data());
                if (applyPrec(vj, zj) != 0) return -2;
                if (applyOp(zj, w) != 0) return -3;
                for (int i = 0; i <= j; ++i) {  // modified Gram-Schmidt
                    const T *vi = raw_pointer_cast(kV[i].data());
                    const double hij = sfDot(w, vi);
                    h(i, j) = hij;
                    sfAxpy(-hij, vi, w);
                }
                const double hn = sfNorm(w);
                h(j + 1, j) = hn;
                if (hn > 0.0) {
                    sfScale(1.0 / hn, w, raw_pointer_cast(kV[j + 1].data()));
                }
                for (int i = 0; i < j; ++i) {  // previous Givens rotations
                    const double t = cs[i] * h(i, j) + sn[i] * h(i + 1, j);
                    h(i + 1, j) = -sn[i] * h(i, j) + cs[i] * h(i + 1, j);
                    h(i, j) = t;
                }
                const double den = std::hypot(h(j, j), h(j + 1, j));
                cs[j] = (den > 0.0) ? h(j, j) / den : 1.0;
                sn[j] = (den > 0.0) ? h(j + 1, j) / den : 0.0;
                h(j, j) = den;
                h(j + 1, j) = 0.0;
                g[j + 1] = -sn[j] * g[j];
                g[j] = cs[j] * g[j];
                ++iters;
                k = j + 1;
                relres = std::fabs(g[j + 1]) / bnorm;
                if (!std::isfinite(relres)) return -4;
                if (relres <= sfTol || iters >= maxIter || hn == 0.0) {
                    done = true;
                    break;
                }
            }
            for (int i = k - 1; i >= 0; --i) {  // back substitution, x += Z y
                double s = g[i];
                for (int l = i + 1; l < k; ++l) s -= h(i, l) * y[l];
                y[i] = (h(i, i) != 0.0) ? s / h(i, i) : 0.0;
            }
            for (int i = 0; i < k; ++i) {
                sfAxpy(y[i], raw_pointer_cast(kZ[i].data()), x);
            }
            if (done) break;
            if (applyOp(x, w) != 0) return -3;  // restart: r = b - Op x
            kernelSub<<<gridBlocks(size), 256, 0, stream>>>(size, b, w, r);
            beta = sfNorm(r);
            relres = beta / bnorm;
            if (!std::isfinite(relres)) return -4;
            if (relres <= sfTol) break;
        }
        return (relres <= sfTol) ? 0 : 1;
    }

    void sfReport(const char *what, long count, int it, double rr, int &mn, int &mx)
    {
        const bool extreme = it < mn || it > mx;
        mn = std::min(mn, it);
        mx = std::max(mx, it);
        if (sfLogAll || count <= 3 || extreme) {
            opserr << "CudaExplicitAlpha -singleFactor: " << what << " solve " << count << " iterations " << it
                   << " relres " << rr << " (range so far " << mn << "-" << mx << ")\n";
        }
    }

    // Solves M x = b by conjugate gradients with the Jacobi preconditioner (M is symmetric positive
    // definite), x0 = 0. Stops when the recursive residual satisfies ||r|| <= tol ||b||, then recomputes
    // the true residual b - M x once; relres returns the true one. Returns 0 if the true residual meets
    // the tolerance, 1 if not converged within maxIter, < 0 on an operator failure or non-finite values.
    int sfPcgM(const T *b, T *x, int maxIter, int &iters, double &relres, const T *x0 = nullptr)
    {
        const std::size_t n = static_cast<std::size_t>(size);
        for (auto *v : {&cgR, &cgZ, &cgP, &cgQ}) {
            if (v->size() != n) v->assign(n, static_cast<T>(0.0));
        }
        T *r = raw_pointer_cast(cgR.data());
        T *z = raw_pointer_cast(cgZ.data());
        T *p = raw_pointer_cast(cgP.data());
        T *q = raw_pointer_cast(cgQ.data());
        const T *dinv = raw_pointer_cast(d_invMassDiag.data());
        const std::size_t bytes = n * sizeof(T);
        const int grid = gridBlocks(size);
        iters = 0;
        relres = 0.0;
        const double bnorm = sfNorm(b);
        if (!std::isfinite(bnorm)) return -4;
        if (bnorm == 0.0) {
            cudaMemsetAsync(x, 0, bytes, stream);
            return 0;
        }
        if (x0 != nullptr) {  // warm start: r = b - M x0
            cudaMemcpyAsync(x, x0, bytes, cudaMemcpyDeviceToDevice, stream);
            if (matM->spmv(x, q) != 0) return -3;
            kernelSub<<<grid, 256, 0, stream>>>(size, b, q, r);
            relres = sfNorm(r) / bnorm;
            if (!std::isfinite(relres)) return -4;
            if (relres <= sfTol) return 0;
        } else {
            cudaMemcpyAsync(r, b, bytes, cudaMemcpyDeviceToDevice, stream);
            cudaMemsetAsync(x, 0, bytes, stream);
        }
        kernelDiagMul<<<grid, 256, 0, stream>>>(size, dinv, r, z);
        cudaMemcpyAsync(p, z, bytes, cudaMemcpyDeviceToDevice, stream);
        double rz = sfDot(r, z);
        while (iters < maxIter) {
            if (matM->spmv(p, q) != 0) return -3;
            const double pq = sfDot(p, q);
            if (!(pq > 0.0) || !std::isfinite(pq)) return -5;  // M not positive definite along p
            const double a = rz / pq;
            sfAxpy(a, p, x);
            sfAxpy(-a, q, r);
            ++iters;
            relres = sfNorm(r) / bnorm;
            if (!std::isfinite(relres)) return -4;
            if (relres <= sfTol) break;
            kernelDiagMul<<<grid, 256, 0, stream>>>(size, dinv, r, z);
            const double rzNew = sfDot(r, z);
            kernelXpby<<<grid, 256, 0, stream>>>(size, z, static_cast<T>(rzNew / rz), p);
            rz = rzNew;
        }
        if (matM->spmv(x, q) != 0) return -3;  // true residual
        kernelSub<<<grid, 256, 0, stream>>>(size, b, q, r);
        relres = sfNorm(r) / bnorm;
        if (!std::isfinite(relres)) return -4;
        // the recursive residual can stall slightly above the true one near round-off: accept 10x tol
        return (relres <= 10.0 * sfTol) ? 0 : 1;
    }

    // y = M^{-1} b by Jacobi-preconditioned CG (default) or FGMRES (-sfFgmresM).
    int sfSolveM(const void *b, T *y)
    {
        int it = 0;
        double rr = 0.0;
        int rc = 0;
        const T *x0 = sfWarmStartPtr(sfPrevM, sfHavePrevM, static_cast<const T *>(b), y);
        if (!sfFgmresM) {
            rc = sfPcgM(static_cast<const T *>(b), y, sfMaxIterM, it, rr, x0);
        } else {
            const T *dinv = raw_pointer_cast(d_invMassDiag.data());
            auto op = [&](const T *x, T *out) { return matM->spmv(x, out); };
            auto prec = [&](const T *x, T *out) {
                kernelDiagMul<<<gridBlocks(size), 256, 0, stream>>>(size, dinv, x, out);
                return 0;
            };
            rc = sfFgmres(op, prec, static_cast<const T *>(b), y, sfRestartM, sfMaxIterM, it, rr, x0);
        }
        sfReport("M", ++sfCountM, it, rr, sfMinItM, sfMaxItM);
        if (rc != 0) {
            opserr << "ERROR CudaExplicitAlpha -singleFactor: M solve did not converge (rc " << rc << ", " << it
                   << " iterations, relres " << rr << ")\n";
            return -1;
        }
        sfKeepSolution(sfPrevM, sfHavePrevM, y);
        return 0;
    }

    // -sfWarmStart: the previous solution of the same operator is the initial guess, unless the output
    // aliases the right-hand side (copying x0 into it would overwrite b).
    const T *sfWarmStartPtr(thrust::device_vector<T> &prev, bool have, const T *b, const T *x) const
    {
        if (!sfWarmStart || !have || static_cast<const void *>(b) == static_cast<const void *>(x) ||
            prev.size() != static_cast<std::size_t>(size)) {
            return nullptr;
        }
        return raw_pointer_cast(prev.data());
    }
    void sfKeepSolution(thrust::device_vector<T> &prev, bool &have, const T *x)
    {
        if (!sfWarmStart) return;
        const std::size_t n = static_cast<std::size_t>(size);
        if (prev.size() != n) prev.resize(n);
        cudaMemcpyAsync(raw_pointer_cast(prev.data()), x, n * sizeof(T), cudaMemcpyDeviceToDevice, stream);
        have = true;
    }

    // x = A^{-1} b: FGMRES preconditioned by matAlpha's cuDSS factors (A = alphaM*M when alphaF ~ alphaM).
    int sfSolveA(const void *b, void *xv)
    {
        T *x = static_cast<T *>(xv);
        if (sfAlphaClose) {
            if (sfSolveM(b, x) != 0) return -1;
            sfScale(1.0 / sfAlphaM, x, x);
            return 0;
        }
        auto op = [&](const T *z, T *out) { return matA->spmv(z, out); };
        auto prec = [&](const T *v, T *out) { return matAlpha->solve(const_cast<T *>(v), out, 1); };
        int it = 0;
        double rr = 0.0;
        const T *x0 = sfWarmStartPtr(sfPrevA, sfHavePrevA, static_cast<const T *>(b), x);
        const int rc = sfFgmres(op, prec, static_cast<const T *>(b), x, sfRestartA, sfMaxIterA, it, rr, x0);
        sfReport("A", ++sfCountA, it, rr, sfMinItA, sfMaxItA);
        if (rc != 0) {
            opserr << "ERROR CudaExplicitAlpha -singleFactor: A solve did not converge (rc " << rc << ", " << it
                   << " iterations, relres " << rr << ")\n";
            return -1;
        }
        sfKeepSolution(sfPrevA, sfHavePrevA, x);
        return 0;
    }

    static int sfSolveThunk(void *ctx, const void *b, void *x)
    {
        return static_cast<ImplT<T> *>(ctx)->sfSolveA(b, x);
    }

    void armSingleFactorSolve(CudaBcsrLinSOE *cudaSOE, double alphaM, bool alphaClose) override
    {
        if (!singleFactor || cudaSOE == nullptr) {
            return;
        }
        sfAlphaM = alphaM;
        sfAlphaClose = alphaClose;
        cudaSOE->setExternalSolve(&ImplT<T>::sfSolveThunk, this);
    }

    int applyM(const T *x, T *y)
    {
        if (massDiagonal) {
            kernelDiagMul<<<gridBlocks(size), 256, 0, stream>>>(size, raw_pointer_cast(d_massDiag.data()), x, y);
            return 0;
        }
        return matM->spmv(x, y);
    }

    // y = M^{-1} b (on the integrator stream).
    int solveM(void *b, T *y)
    {
        if (massDiagonal) {
            kernelDiagDiv<<<gridBlocks(size), 256, 0, stream>>>(size, raw_pointer_cast(d_massDiag.data()),
                                                                static_cast<const T *>(b), y);
            return 0;
        }
        if (singleFactor) {
            return sfSolveM(b, y);
        }
        return matM->solve(b, y);
    }

    // Diagonal-M check on the merged host values of M (once per operator build).
    void detectDiagonalMass(CudaExplicitAlpha *integrator, CudaBcsrLinSOE *cudaSOE)
    {
        massDiagonal = false;
        if (integrator->generalMass) {
            return;
        }
        cudaSOE->syncAValuesToHost();
        const int *csr = cudaSOE->getHostCsrIndicesData();
        if (std::getenv("OPS_MKR_DIAG_DEBUG") != nullptr) {
            const double *v = cudaSOE->getHostAValuesData();
            opserr << "CudaExplicitAlpha diag check: size " << size << " numCsrIndices " << cudaSOE->getNumCsrIndices()
                   << " numValues(nnz) " << cudaSOE->getNumNonZeroValues() << " csr " << (csr ? "ok" : "null")
                   << " values " << (v ? "ok" : "null") << "\n";
            if (csr != nullptr && v != nullptr) {
                int offNz = 0, zeroDiag = 0, missDiag = 0, shown = 0;
                double maxOff = 0.0, maxDiag = 0.0;
                for (int i = 0; i < size; ++i) {
                    bool found = false;
                    for (int k = csr[i]; k < csr[i + 1]; ++k) {
                        const int j = csr[size + 1 + k];
                        if (j == i) {
                            found = true;
                            if (v[k] == 0.0) ++zeroDiag;
                            maxDiag = std::max(maxDiag, std::fabs(v[k]));
                        } else if (v[k] != 0.0) {
                            ++offNz;
                            maxOff = std::max(maxOff, std::fabs(v[k]));
                            if (shown++ < 5) opserr << "  off-diagonal (" << i << "," << j << ") = " << v[k] << "\n";
                        }
                    }
                    if (!found) ++missDiag;
                }
                opserr << "  off-diagonal nonzeros " << offNz << " (max " << maxOff << "), zero diagonals " << zeroDiag
                       << ", missing diagonals " << missDiag << ", max diagonal " << maxDiag << "\n";
            }
        }
        std::vector<double> diag;
        if (csr == nullptr ||
            !csrDiagonalOnly(size, csr, csr + size + 1, cudaSOE->getHostAValuesData(), diag)) {
            return;
        }
        std::vector<T> diagT(diag.begin(), diag.end());
        d_massDiag.assign(diagT.begin(), diagT.end());
        massDiagonal = true;
        static bool reported = false;
        if (!reported) {
            opserr << "CudaExplicitAlpha: diagonal mass matrix; M products and solves are element-wise and M is not factorized\n";
            reported = true;
        }
    }

    int formOperators(CudaExplicitAlpha *integrator, CudaBcsrLinSOE *cudaSOE) override
    {
        // Build/refactor GPU operators used by newStepPredictor() and formUnbalance().
        // Critical MPI ordering: finish ALL three collective formTangentIntoSOE /
        // ensureMergedA exchanges BEFORE any long GPU factorize. Factorizing between
        // merges leaves worker triplet messages buffered in the MPI layer; with
        // np>=4 (several large Auto/penalty triplet payloads) that has produced
        // silently wrong operators and an exploding predictor. MultiSOE avoids this
        // by merging once per workspace SOE inside solve/formAp, not around GPU work.
        const double bdt2 = integrator->beta * integrator->deltaT * integrator->deltaT;
        const double gdt = integrator->gamma * integrator->deltaT;
        const bool areClose = integrator->areAlphaMFClose();
        // One RHS in every case: the predictor forms alpha_3 Uddot_n from alpha^{-1} M Uddot_n.
        const int numRhs = 1;
        int gpuRc = 0;

        ensureAlphaBuffers(numRhs);
        if (integrator->singleFactor && !singleFactor) {
            opserr << "CudaExplicitAlpha: -singleFactor: only the alpha operator is factorized; FGMRES for A "
                      "(preconditioned by it) and M (Jacobi), relative tolerance "
                   << integrator->sfTol << "\n";
        }
        singleFactor = integrator->singleFactor;
        sfTol = integrator->sfTol;
        sfMaxIterA = integrator->sfMaxIter;
        sfMaxIterM = 5 * integrator->sfMaxIter;
        sfFgmresM = integrator->sfFgmresM;
        sfWarmStart = integrator->sfWarmStart;
        sfLogAll = std::getenv("OPS_MKR_SF_LOG") != nullptr;

        void *rhsM = thrust::raw_pointer_cast(d_alphaRhs.data());
        void *solM = thrust::raw_pointer_cast(d_w2.data());
        void *rhsAlpha = rhsM;
        void *solAlpha1 = thrust::raw_pointer_cast(d_alphaSol.data());

        // --- Mass operator M (collective assemble+merge, then fast D2D snapshot) ---
        if (integrator->formTangentIntoSOE(INITIAL_TANGENT, 0.0, 0.0, 1.0) != 0)
            return -1;

        if (gpuRc == 0 && bindStream(cudaSOE) != 0) {
            opserr << "ERROR CudaExplicitAlpha::formOperators - bindStream failed\n";
            gpuRc = -1;
        }
        if (gpuRc == 0) {
            cudaSOE->syncIndicesToDevice();
            cudaSOE->ensureDeviceVectorSizes();
            if (matM == nullptr) {
                const CudaDirectSparseSolver *direct =
                    dynamic_cast<const CudaDirectSparseSolver *>(cudaSOE->getCudaBcsrLinSolver());
                if (direct != nullptr) {
                    const CudaCsrMatrix::SolverConfig base = direct->makeSolverConfig(cudaSOE->getPrecision());
                    hybridMemoryMode = base.hybridMemoryMode;
                    hybridDeviceMemoryLimits = base.hybridDeviceMemoryLimits;
                    hybridExecuteMode = base.hybridExecuteMode;
                    if (hybridMemoryMode || hybridExecuteMode) {
                        opserr << "CudaExplicitAlpha: cuDSS hybrid " << (hybridMemoryMode ? "memory" : "execute")
                               << " mode from the linked system applies to the integrator factorizations\n";
                    }
                }
            }
            ensureMatrices(cudaSOE->getPrecision());
            if (bindSharedStructure(cudaSOE) != 0)
                gpuRc = -1;
        }
        if (gpuRc == 0) {
            cudaSOE->syncAValuesToDevice();
            if (matM->copyValues(cudaSOE->getDeviceAValues()) != 0) {
                opserr << "ERROR CudaExplicitAlpha::formOperators - matM->copyValues failed\n";
                gpuRc = -2;
            }
        }
        if (gpuRc == 0) {
            detectDiagonalMass(integrator, cudaSOE);
        }

        // --- A_alpha (collective; snapshot only — factorize later) ---
        if (integrator->formTangentIntoSOE(INITIAL_TANGENT, bdt2, gdt, 1.0) != 0)
            return -3;
        if (gpuRc == 0) {
            cudaSOE->syncAValuesToDevice();
            if (matAlpha->copyValues(cudaSOE->getDeviceAValues()) != 0) {
                opserr << "ERROR CudaExplicitAlpha::formOperators - matAlpha->copyValues failed\n";
                gpuRc = -4;
            }
        }

        // --- A / Ã (collective; snapshot only) ---
        if (areClose) {
            if (integrator->formTangentIntoSOE(INITIAL_TANGENT, 0.0, 0.0, integrator->alphaM) != 0)
                return -5;
        } else if (integrator->formTangentIntoSOE(INITIAL_TANGENT, integrator->alphaF * bdt2,
                                                  integrator->alphaF * gdt, integrator->alphaM) != 0) {
            return -5;
        }
        if (gpuRc == 0) {
            cudaSOE->syncAValuesToDevice();
            if (matA->copyValues(cudaSOE->getDeviceAValues()) != 0) {
                opserr << "ERROR CudaExplicitAlpha::formOperators - matA->copyValues failed\n";
                gpuRc = -5;
            }
        }

        // --- GPU factorize AFTER all MPI merges are complete ---
        if (gpuRc == 0) {
            if (!matAlpha->isFactored()) {
                if (matAlpha->factorize(rhsAlpha, solAlpha1, numRhs, nullptr) != 0) {
                    opserr << "ERROR CudaExplicitAlpha::formOperators - matAlpha->factorize failed\n";
                    gpuRc = -4;
                }
            } else if (matAlpha->refactorize(rhsAlpha, solAlpha1, numRhs) != 0) {
                opserr << "ERROR CudaExplicitAlpha::formOperators - matAlpha->refactorize failed\n";
                gpuRc = -4;
            }
        }
        // Factorize M independently. Sharing alpha's symbolic factorization has
        // been observed to produce huge M^{-1} amplification under Auto penalties
        // at np>=4 even when ||M|| matches the working np=3 assemble.
        // A diagonal M is solved element-wise (solveM), so its factorization on the shared
        // stiffness-type pattern is skipped; a factorization left from an earlier non-diagonal
        // M is released.
        if (gpuRc == 0 && (massDiagonal || singleFactor)) {
            if (matM->getCuDSSBackend() != nullptr) {
                matM->releaseFactorization();
            }
            if (singleFactor && !massDiagonal) {
                d_invMassDiag.resize(static_cast<std::size_t>(size));
                kernelDiagInvFromCsr<<<gridBlocks(size), 256, 0, stream>>>(
                    size, cudaSOE->getDeviceRowPtrs(), cudaSOE->getDeviceColIndices(),
                    static_cast<const T *>(matM->getValues()), raw_pointer_cast(d_invMassDiag.data()));
                cudaCheckError(cudaGetLastError(), "-singleFactor Jacobi diagonal of M");
            }
        } else if (gpuRc == 0) {
            if (!matM->isFactored()) {
                if (matM->factorize(rhsM, solM, 1, nullptr) != 0) {
                    opserr << "ERROR CudaExplicitAlpha::formOperators - matM->factorize failed\n";
                    gpuRc = -2;
                }
            } else if (matM->refactorize(rhsM, solM) != 0) {
                opserr << "ERROR CudaExplicitAlpha::formOperators - matM->refactorize failed\n";
                gpuRc = -2;
            }
        }
        return gpuRc;
    }

    // GPU predictor: alpha_1 solve, then midpoint + alpha-interpolated kinematics.
    int newStepPredictor(CudaExplicitAlpha *integrator) override
    {
        // Steady steps already hold committed (U,Udot,Uddot) on the device from updateState.
        // Re-upload only after host-only writes (domainChanged / revert / DistCuDSS gather).
        if (size > 0 && integrator->deviceMotionStale) {
            d_state_cur = h_state_cur;
            integrator->deviceMotionStale = false;
        }
        if (enqueuePredictor(integrator) != 0) {
            return -5;
        }
        // All predictor ops share integrator stream; sync once before Thrust D2H host mirror update.
        cudaCheckError(cudaStreamSynchronize(stream), "integrator stream sync before host read");
        // Host U/Udot are updated to n+1 here — required before OpenSeesMP broadcastFromRoot
        // so workers (who may own recorded nodes) setDisp the predicted displacement.
        // The predictor leaves Uddot unchanged (host and device agree): download U and Udot only.
        thrust::copy(d_state_cur.begin(), d_state_cur.begin() + 2 * size, h_state_cur.begin());
        h_state_alpha = d_state_alpha;
        return 0;
    }

    // Predictor kernels on the integrator stream (no synchronization).
    int enqueuePredictor(CudaExplicitAlpha *integrator)
    {
        T *dUddot = devUddot();
        T *dAlphaSol1 = thrust::raw_pointer_cast(d_alphaSol.data());
        T *dAlphaRhs = thrust::raw_pointer_cast(d_alphaRhs.data());
        const T dt = static_cast<T>(integrator->deltaT);
        const T gammaT = static_cast<T>(integrator->gamma);
        const T alphaFT = static_cast<T>(integrator->alphaF);
        const T alphaMT = static_cast<T>(integrator->alphaM);
        const bool alphaClose = integrator->areAlphaMFClose();
        const int incAccel = integrator->incrementalAccel ? 1 : 0;

        applyM(dUddot, dAlphaRhs);
        if (matAlpha->solve(dAlphaRhs, dAlphaSol1, 1) != 0) {
            return -5;
        }
        kernelNewStep<<<gridBlocks(size), 256, 0, stream>>>(size, dt, gammaT, alphaFT, alphaMT, devU(), devUdot(),
                                                            dUddot, dAlphaSol1, devUalpha(), devUalphadot(),
                                                            devUalphadotdot(), incAccel, alphaClose ? 1 : 0);
        return 0;
    }

    // Early predictor for the next step, launched at the end of update() (double precision only): the
    // GPU runs it while the host commits. U and Udot go to a staging buffer (the host U/Udot are the
    // step-start backup of the next newStep); the alpha-level motion goes straight to its host mirror,
    // which nothing reads before the next newStep.
    int launchPredictor(CudaExplicitAlpha *integrator) override
    {
        if (sizeof(T) != sizeof(double) || size <= 0 || integrator->deviceMotionStale) {
            return -1;
        }
        h_stage.resize(static_cast<std::size_t>(2) * size);
        if (enqueuePredictor(integrator) != 0) {
            return -5;
        }
        const std::size_t bytes = static_cast<std::size_t>(size) * sizeof(double);
        cudaMemcpyAsync(raw_pointer_cast(h_stage.data()), devU(), 2 * bytes, cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(raw_pointer_cast(h_state_alpha.data()), devUalpha(), 3 * bytes, cudaMemcpyDeviceToHost,
                        stream);
        inFlight = true;
        return 0;
    }

    // Wait for the early predictor and move U/Udot into the host mirror (same values as newStepPredictor).
    int finishPredictor() override
    {
        cudaCheckError(cudaStreamSynchronize(stream), "integrator stream sync for the early predictor");
        inFlight = false;
        std::memcpy(raw_pointer_cast(h_state_cur.data()), raw_pointer_cast(h_stage.data()),
                    static_cast<std::size_t>(2) * size * sizeof(double));
        return 0;
    }

    // Drop an early predictor (its device U/Udot are ahead of the host: the caller re-uploads).
    void discardPredictor() override
    {
        if (inFlight && stream != nullptr) {
            cudaStreamSynchronize(stream);
        }
        inFlight = false;
    }

    bool predictorInFlight() const override { return inFlight; }

    // -initAccel start: host B holds R0 = p - C v0 - f(u0, v0) (zero trial accel).
    // a0 = M^{-1} R0. Host mirror refreshed.
    int applyStart(CudaExplicitAlpha *integrator, CudaBcsrLinSOE *cudaSOE) override
    {
        if (matM == nullptr || (!massDiagonal && !singleFactor && !matM->isFactored())) {
            return -1;
        }
        if (size > 0 && integrator->deviceMotionStale) {
            d_state_cur = h_state_cur;
            integrator->deviceMotionStale = false;
        }
        cudaSOE->setBPrimaryLocation(CudaBcsrLinSOE::DataLocation::Host);
        cudaSOE->syncBToDevice();
        void *b = cudaSOE->getDeviceB();
        if (solveM(b, devUddot()) != 0) {
            return -2;
        }
        cudaCheckError(cudaStreamSynchronize(stream), "integrator stream sync after -initAccel start");
        h_state_cur = d_state_cur;
        return 0;
    }

    // Called after host equilibrium assembly: B <- alpha * M^{-1} * Phat.
    int formUnbalance(CudaBcsrLinSOE *cudaSOE) override
    {
        cudaSOE->syncBToDevice();
        void *b = cudaSOE->getDeviceB();
        T *w2 = thrust::raw_pointer_cast(d_w2.data());
        if (matM == nullptr || (!massDiagonal && !singleFactor && !matM->isFactored())) {
            return -3;
        }
        if (solveM(b, w2) != 0) {
            return -3;
        }
        matAlpha->spmv(w2, b);
        cudaSOE->setBPrimaryLocation(CudaBcsrLinSOE::DataLocation::Device);
        return 0;
    }

    // Copy solved acceleration from SOE X into device state; refresh host Uddot only.
    // U/Udot are already on the host from newStepPredictor (and were not changed here).
    int updateState(CudaBcsrLinSOE *cudaSOE, bool incrementalAccel) override
    {
        T *dUddot = devUddot();
        const T *dX = static_cast<const T *>(cudaSOE->getDeviceX());
        if (dX == nullptr) {
            return -4;
        }
        if (incrementalAccel) {
            const T one = static_cast<T>(1.0);
            kernelAxpy<<<gridBlocks(size), 256, 0, stream>>>(size, one, dX, dUddot);
        } else {
            cudaMemcpyAsync(dUddot, dX, static_cast<std::size_t>(size) * sizeof(T), cudaMemcpyDeviceToDevice, stream);
        }
        cudaCheckError(cudaStreamSynchronize(stream), "integrator stream sync before host read");

        double *hUddot = raw_pointer_cast(h_state_cur.data()) + 2 * size;
        if (incrementalAccel) {
            // Pull only accel (n) so host matches GPU float/double accumulation.
            thrust::copy(d_state_cur.begin() + 2 * size, d_state_cur.begin() + 3 * size,
                         h_state_cur.begin() + 2 * size);
        } else {
            // X already on host after DistCuDSS::solve (or sync here for serial CuDSS).
            cudaSOE->syncXToHost();
            const Vector &x = cudaSOE->getHostXVector();
            for (int i = 0; i < size; ++i)
                hUddot[i] = x(i);
        }
        return 0;
    }

    void zeroState() override
    {
        discardPredictor();
        if (size <= 0) {
            return;
        }
        const T zero = static_cast<T>(0.0);
        d_state_cur.assign(static_cast<std::size_t>(kMotionFields * size), zero);
    }
};

template struct ImplT<double>;
template struct ImplT<float>;

void CudaExplicitAlpha::destroyDeviceImpl()
{
    if (m_impl != nullptr) {
        m_impl->shutdown();
        delete m_impl;
        m_impl = nullptr;
    }
}

void CudaExplicitAlpha::ensureDeviceImpl(CudaBcsrLinSOE *cudaSOE)
{
    // Pick ImplT<float> or ImplT<double> to match uniform SOE precision.
    const CudaPrecision prec = cudaSOE->getPrecision();
    const bool useFloat = (prec == CudaPrecision::dFFI);
    if (m_impl != nullptr && m_deviceUsesFloat == useFloat) {
        return;
    }
    destroyDeviceImpl();
    if (useFloat) {
        m_impl = new ImplT<float>();
    } else {
        m_impl = new ImplT<double>();
    }
    m_deviceUsesFloat = useFloat;
}

int CudaExplicitAlpha::formOperators(CudaBcsrLinSOE *cudaSOE)
{
    ++stateEpoch;
    const double bdt2 = beta * deltaT * deltaT;
    const double gdt = gamma * deltaT;
    const bool areClose = areAlphaMFClose();
    auto *distSOE = dynamic_cast<DistributedCudaBcsrLinSOE *>(this->getLinearSOE());

    // OpenSeesMP workers: same three collective assemblies as rank 0, then wait for
    // root's GPU factorize via a status broadcast (avoids hanging in newStep broadcast).
    if (!cudaSOE->isCudaDeviceEnabled()) {
        if (formTangentIntoSOE(INITIAL_TANGENT, 0.0, 0.0, 1.0) != 0)
            return -1;
        if (formTangentIntoSOE(INITIAL_TANGENT, bdt2, gdt, 1.0) != 0)
            return -3;
        if (areClose) {
            if (formTangentIntoSOE(INITIAL_TANGENT, 0.0, 0.0, alphaM) != 0)
                return -5;
        } else if (formTangentIntoSOE(INITIAL_TANGENT, alphaF * bdt2, alphaF * gdt, alphaM) != 0) {
            return -5;
        }
        if (distSOE != nullptr) {
            Vector status(1);
            if (distSOE->broadcastFromRoot(status) < 0)
                return -6;
            if (status(0) < 0.0) {
                opserr << "ERROR CudaExplicitAlpha::formOperators - rank 0 GPU operator build failed\n";
                return -6;
            }
        }
        return 0;
    }

    if (m_impl == nullptr)
        return -1;
    const int rc = m_impl->formOperators(this, cudaSOE);
    if (distSOE != nullptr) {
        Vector status(1);
        status(0) = (rc == 0) ? 1.0 : -1.0;
        if (distSOE->broadcastFromRoot(status) < 0)
            return -6;
    }
    return rc;
}

namespace {

bool parseCudaExplicitAlphaOptions(CudaExplicitAlpha::Options &opts)
{
    opts = CudaExplicitAlpha::Options{};
    while (OPS_GetNumRemainingInputArgs() > 0) {
        const char *tok = OPS_GetString();
        if (tok == nullptr) {
            break;
        }
        if (strcmp(tok, "-updateElemDisp") == 0) {
            opts.updElemDisp = true;
        } else if (strcmp(tok, "-incrementalAccel") == 0) {
            opts.incrementalAccel = true;
        } else if (strcmp(tok, "-alphaCloseCheck") == 0) {
            opts.useAlphaCloseCheck = true;
        } else if (strcmp(tok, "-initAccel") == 0) {
            opts.initAccel = true;
        } else if (strcmp(tok, "-noSecondPass") == 0) {
            opts.noSecondPass = true;
        } else if (strcmp(tok, "-tangentAtStart") == 0) {
            opts.tangentAtStart = true;
        } else if (strcmp(tok, "-generalMass") == 0) {
            opts.generalMass = true;
        } else if (strcmp(tok, "-noPredictorOverlap") == 0) {
            opts.noPredictorOverlap = true;
        } else if (strcmp(tok, "-singleFactor") == 0) {
            opts.singleFactor = true;
        } else if (strcmp(tok, "-sfTol") == 0) {
            int one = 1;
            if (OPS_GetNumRemainingInputArgs() < 1 || OPS_GetDoubleInput(&one, &opts.sfTol) != 0 ||
                !(opts.sfTol > 0.0)) {
                opserr << "WARNING CudaExplicitAlpha family - -sfTol needs a positive value\n";
                return false;
            }
        } else if (strcmp(tok, "-sfFgmresM") == 0) {
            opts.sfFgmresM = true;
        } else if (strcmp(tok, "-sfWarmStart") == 0) {
            opts.sfWarmStart = true;
        } else if (strcmp(tok, "-sfMaxIter") == 0) {
            int one = 1;
            if (OPS_GetNumRemainingInputArgs() < 1 || OPS_GetIntInput(&one, &opts.sfMaxIter) != 0 ||
                opts.sfMaxIter < 1) {
                opserr << "WARNING CudaExplicitAlpha family - -sfMaxIter needs a positive integer\n";
                return false;
            }
        } else if (strcmp(tok, "-stiffnessFactor") == 0) {
            int one = 1;
            if (OPS_GetNumRemainingInputArgs() < 1 || OPS_GetDoubleInput(&one, &opts.stiffnessFactor) != 0 ||
                !(opts.stiffnessFactor > 0.0)) {
                opserr << "WARNING CudaExplicitAlpha family - -stiffnessFactor needs a positive value\n";
                return false;
            }
        } else {
            opserr << "WARNING CudaExplicitAlpha family - unknown flag " << tok
                   << "; want <-updateElemDisp> <-incrementalAccel> <-alphaCloseCheck> <-initAccel>"
                      " <-noSecondPass> <-tangentAtStart> <-stiffnessFactor s> <-generalMass>"
                      " <-noPredictorOverlap> <-singleFactor> <-sfTol tol> <-sfMaxIter n> <-sfFgmresM> <-sfWarmStart>\n";
            return false;
        }
    }
    return true;
}

} // namespace

void *OPS_CudaExplicitAlpha(void)
{
    if (OPS_GetNumRemainingInputArgs() < 4) {
        opserr << "WARNING integrator CudaExplicitAlpha alphaF alphaM gamma beta "
                  "<-updateElemDisp> <-incrementalAccel> <-alphaCloseCheck>\n";
        return nullptr;
    }
    double alphaF = 0.0;
    double alphaM = 0.0;
    double gamma = 0.0;
    double beta = 0.0;
    int numData = 1;
    if (OPS_GetDoubleInput(&numData, &alphaF) != 0 || OPS_GetDoubleInput(&numData, &alphaM) != 0 ||
        OPS_GetDoubleInput(&numData, &gamma) != 0 || OPS_GetDoubleInput(&numData, &beta) != 0) {
        opserr << "WARNING CudaExplicitAlpha - invalid alphaF/alphaM/gamma/beta\n";
        return nullptr;
    }
    CudaExplicitAlpha::Options opts;
    if (!parseCudaExplicitAlphaOptions(opts)) {
        return nullptr;
    }
    return new CudaExplicitAlpha(alphaF, alphaM, gamma, beta, opts);
}

void *OPS_CudaKRAlpha(void)
{
    if (OPS_GetNumRemainingInputArgs() < 1) {
        opserr << "WARNING integrator CudaKRAlpha rhoInf "
                  "<-updateElemDisp> <-incrementalAccel> <-alphaCloseCheck>\n";
        return nullptr;
    }
    double rhoInf = 0.0;
    int numData = 1;
    if (OPS_GetDoubleInput(&numData, &rhoInf) != 0) {
        opserr << "WARNING CudaKRAlpha - invalid rhoInf\n";
        return nullptr;
    }
    const double den = 1.0 + rhoInf;
    const double alphaF = 1.0 / den;
    const double alphaM = (2.0 - rhoInf) / den;
    const double gamma = 0.5 * (3.0 - rhoInf) / den;
    const double beta = 1.0 / (den * den);
    CudaExplicitAlpha::Options opts;
    if (!parseCudaExplicitAlphaOptions(opts)) {
        return nullptr;
    }
    return new CudaExplicitAlpha(alphaF, alphaM, gamma, beta, opts);
}

void *OPS_CudaMKRAlpha(void)
{
    if (OPS_GetNumRemainingInputArgs() < 1) {
        opserr << "WARNING integrator CudaMKRAlpha rhoInfEquivalent "
                  "<-updateElemDisp> <-incrementalAccel> <-alphaCloseCheck>\n";
        return nullptr;
    }
    double rhoInfEquivalent = 0.0;
    int numData = 1;
    if (OPS_GetDoubleInput(&numData, &rhoInfEquivalent) != 0) {
        opserr << "WARNING CudaMKRAlpha - invalid rhoInfEquivalent\n";
        return nullptr;
    }
    const double r = (rhoInfEquivalent >= 0.0) ? std::sqrt(rhoInfEquivalent) : rhoInfEquivalent;
    const double alphaF = 1.0 / (r + 1.0);
    const double r2 = r * r;
    const double r3 = r2 * r;
    const double num = (2.0 * r3 + r2 - 1.0);
    const double den = (r3 + r2 + r + 1.0);
    const double alphaM = 1.0 - num / den;
    const double gamma = alphaM - alphaF + 0.5;
    const double beta = 0.5 * (gamma + 0.5);
    CudaExplicitAlpha::Options opts;
    if (!parseCudaExplicitAlphaOptions(opts)) {
        return nullptr;
    }
    return new CudaExplicitAlpha(alphaF, alphaM, gamma, beta, opts);
}

CudaExplicitAlpha::CudaExplicitAlpha()
    : CudaExplicitAlpha(INTEGRATOR_TAGS_CudaExplicitAlpha, 0.5, 0.5, 0.5, 0.25, Options{})
{
}

CudaExplicitAlpha::CudaExplicitAlpha(double _alphaF, double _alphaM, double _gamma, double _beta)
    : CudaExplicitAlpha(_alphaF, _alphaM, _gamma, _beta, Options{})
{
}

CudaExplicitAlpha::CudaExplicitAlpha(double _alphaF, double _alphaM, double _gamma, double _beta, const Options &opts)
    : CudaExplicitAlpha(INTEGRATOR_TAGS_CudaExplicitAlpha, _alphaF, _alphaM, _gamma, _beta, opts)
{
}

CudaExplicitAlpha::CudaExplicitAlpha(int classTag, double _alphaF, double _alphaM, double _gamma, double _beta,
                                     const Options &opts)
    : TransientIntegrator(classTag),
      alphaM(_alphaM),
      alphaF(_alphaF),
      beta(_beta),
      gamma(_gamma),
      updElemDisp(opts.updElemDisp),
      noSecondPass(opts.noSecondPass),
      tangentAtStart(opts.tangentAtStart),
      stiffnessFactor(opts.stiffnessFactor),
      generalMass(opts.generalMass),
      noPredictorOverlap(opts.noPredictorOverlap),
      singleFactor(opts.singleFactor),
      sfTol(opts.sfTol),
      sfMaxIter(opts.sfMaxIter),
      sfFgmresM(opts.sfFgmresM),
      sfWarmStart(opts.sfWarmStart),
      incrementalAccel(opts.incrementalAccel),
      useAlphaCloseCheck(opts.useAlphaCloseCheck),
      initAccel(opts.initAccel),
      startPending(true),
      tStepStart(-1.0),
      updateCount(0),
      c1(0.0),
      c2(0.0),
      c3(0.0),
      deltaT(0.0),
      Ut(new Vector(0)),
      Utdot(new Vector(0)),
      Utdotdot(new Vector(0)),
      U(new Vector(0)),
      Udot(new Vector(0)),
      Udotdot(new Vector(0)),
      Ualpha(new Vector(0)),
      Ualphadot(new Vector(0)),
      Ualphadotdot(new Vector(0)),
      operatorsBuilt(false),
      motionNeedsGather(true),
      deviceMotionStale(true),
      stateEpoch(0),
      predictorEpoch(-1),
      predictorDt(0.0),
      m_impl(nullptr)
{
}

CudaExplicitAlpha::~CudaExplicitAlpha()
{
    CudaBcsrLinSOE *cudaSOE = nullptr;
    if (validateCudaSOE(cudaSOE) == 0) {
        cudaSOE->setXSyncMode(true);
    }
    destroyDeviceImpl();
    delete Ut;
    delete Utdot;
    delete Utdotdot;
    delete U;
    delete Udot;
    delete Udotdot;
    delete Ualpha;
    delete Ualphadot;
    delete Ualphadotdot;
}

bool CudaExplicitAlpha::areAlphaMFClose() const
{
    return useAlphaCloseCheck && std::fabs(alphaM - alphaF) <= toleranceAlphaMF;
}

int CudaExplicitAlpha::validateCudaSOE(CudaBcsrLinSOE *&cudaSOE) const
{
    LinearSOE *soe = this->getLinearSOE();
    if (soe == nullptr) {
        opserr << "ERROR CudaExplicitAlpha - no LinearSOE linked; use `system CuDSS` or `system DistributedCuDSS`.\n";
        return -1;
    }
    cudaSOE = dynamic_cast<CudaBcsrLinSOE *>(soe);
    if (cudaSOE == nullptr) {
        if (auto *dist = dynamic_cast<DistributedCudaBcsrLinSOE *>(soe))
            cudaSOE = dist->getCudaBcsrLinSOE();
    }
    if (cudaSOE == nullptr || cudaSOE->getBlockSize() != 1 || cudaSOE->getCudaBcsrLinSolver() == nullptr) {
        opserr << "ERROR CudaExplicitAlpha (CudaKRAlpha/CudaMKRAlpha) requires `system CuDSS` or `system DistributedCuDSS`.\n";
        return -2;
    }
    if (!isUniformPrecision(cudaSOE->getPrecision())) {
        opserr << "ERROR CudaExplicitAlpha - unsupported CuDSS precision "
               << cudaPrecisionToString(cudaSOE->getPrecision())
               << "; only uniform dDDI and dFFI are supported.\n";
        return -3;
    }
    return 0;
}

int CudaExplicitAlpha::formTangentIntoSOE(int statFlag, double c1v, double c2v, double c3v)
{
    if (this->getAnalysisModel() == nullptr) {
        return -1;
    }
    LinearSOE *soe = this->getLinearSOE();
    if (soe == nullptr) {
        return -1;
    }
    // Zero/assemble through the linked SOE (Distributed wrapper when present) so
    // worker triplets participate; then flush them into rank-0 CSR if needed.
    soe->zeroA();
    statusFlag = statFlag;
    c1 = c1v;
    c2 = c2v;
    c3 = c3v;
    if (this->TransientIntegrator::formTangent(statFlag) != 0) {
        return -1;
    }
    if (auto *dist = dynamic_cast<DistributedCudaBcsrLinSOE *>(soe)) {
        if (dist->ensureMergedA() != 0) {
            return -1;
        }
        // Merged coefficients live on host; force Host authority so the next
        // syncAValuesToDevice cannot skip a stale Both/device snapshot.
        if (CudaBcsrLinSOE *cuda = dist->getCudaBcsrLinSOE()) {
            cuda->setAValuesPrimaryLocation(CudaBcsrLinSOE::DataLocation::Host);
        }
    }
    return 0;
}

int CudaExplicitAlpha::formTangent(int statFlag)
{
    (void)statFlag;
    return 0;  // operators assembled in formOperators(); Linear::formTangent is a no-op
}

int CudaExplicitAlpha::formEleTangent(FE_Element *theEle)
{
    if (operatorsBuilt) {
        return 0;
    }
    theEle->zeroTangent();
    // -tangentAtStart: K from the current tangent at the moment the operators are formed (e.g. the
    // post-gravity state) instead of the initial tangent; -stiffnessFactor s: s*K in every operator.
    const int kFlag = (tangentAtStart && statusFlag == INITIAL_TANGENT) ? CURRENT_TANGENT : statusFlag;
    if (kFlag == CURRENT_TANGENT) {
        theEle->addKtToTang(c1 * stiffnessFactor);
    } else if (kFlag == INITIAL_TANGENT) {
        theEle->addKiToTang(c1 * stiffnessFactor);
    }
    theEle->addCtoTang(c2);
    theEle->addMtoTang(c3);
    return 0;
}

int CudaExplicitAlpha::formNodTangent(DOF_Group *theDof)
{
    if (operatorsBuilt) {
        return 0;
    }
    theDof->zeroTangent();
    theDof->addCtoTang(c2);
    theDof->addMtoTang(c3);
    return 0;
}

int CudaExplicitAlpha::domainChanged()
{
    CudaBcsrLinSOE *cudaSOE = nullptr;
    if (validateCudaSOE(cudaSOE) != 0) {
        operatorsBuilt = false;
        return -1;
    }
    const int size = cudaSOE->getNumEqn();
    if (size <= 0) {
        operatorsBuilt = false;
        return 0;
    }

    const bool deviceOn = cudaSOE->isCudaDeviceEnabled();
    ++stateEpoch;
    if (m_impl != nullptr) {
        m_impl->discardPredictor();
    }
    if (deviceOn) {
        ensureDeviceImpl(cudaSOE);
        cudaSOE->setXSyncMode(false);  // keep X on device between solve and updateState
        m_impl->destroySolvers();
        m_impl->allocate(size, 1);
        const ImplBase::HostMotionPtrs buf = m_impl->ensureHostMotionBuffers(size);
        Ut->setData(buf.Ut, size);
        Utdot->setData(buf.Utdot, size);
        Utdotdot->setData(buf.Utdotdot, size);
        U->setData(buf.U, size);
        Udot->setData(buf.Udot, size);
        Udotdot->setData(buf.Uddot, size);
        Ualpha->setData(buf.Ualpha, size);
        Ualphadot->setData(buf.Ualphadot, size);
        Ualphadotdot->setData(buf.Ualphadotdot, size);
    } else {
        // OpenSeesMP workers: host-only kinematics; GPU lives on rank 0.
        destroyDeviceImpl();
        Ut->resize(size); Utdot->resize(size); Utdotdot->resize(size);
        U->resize(size); Udot->resize(size); Udotdot->resize(size);
        Ualpha->resize(size); Ualphadot->resize(size); Ualphadotdot->resize(size);
        Ut->Zero(); Utdot->Zero(); Utdotdot->Zero();
        U->Zero(); Udot->Zero(); Udotdot->Zero();
        Ualpha->Zero(); Ualphadot->Zero(); Ualphadotdot->Zero();
    }
    operatorsBuilt = false;

    // Seed motion vectors from committed domain state.
    AnalysisModel *theModel = this->getAnalysisModel();
    DOF_GrpIter &theDOFs = theModel->getDOFs();
    DOF_Group *dofPtr;
    while ((dofPtr = theDOFs()) != nullptr) {
        const ID &id = dofPtr->getID();
        const int idSize = id.Size();
        // Copy each vector before the next getter. TransformationDOF_Group
        // writes disp, vel, and accel into the same modUnbalance buffer.
        const Vector &disp = dofPtr->getCommittedDisp();
        for (int i = 0; i < idSize; ++i) {
            const int loc = id(i);
            if (loc >= 0)
                (*U)(loc) = disp(i);
        }
        const Vector &vel = dofPtr->getCommittedVel();
        for (int i = 0; i < idSize; ++i) {
            const int loc = id(i);
            if (loc >= 0)
                (*Udot)(loc) = vel(i);
        }
        const Vector &accel = dofPtr->getCommittedAccel();
        for (int i = 0; i < idSize; ++i) {
            const int loc = id(i);
            if (loc >= 0)
                (*Udotdot)(loc) = accel(i);
        }
    }
    *Ut = *U;
    *Utdot = *Udot;
    *Utdotdot = *Udotdot;
    motionNeedsGather = true;
    deviceMotionStale = true;
    return 0;
}

// -initAccel starting correction (collective in OpenSeesMP): assemble R0 = p - C v0 - f(u0, v0)
// with zero trial accel, merge to root, then a0 = M^{-1} R0 on the root GPU.
int CudaExplicitAlpha::applyStartCorrection(CudaBcsrLinSOE *cudaSOE)
{
    AnalysisModel *theModel = this->getAnalysisModel();
    auto *distSOE = dynamic_cast<DistributedCudaBcsrLinSOE *>(this->getLinearSOE());
    Ualphadotdot->Zero();
    // Elements that update from the trial-displacement increment (forceBeamColumn) skip their update
    // when the increment is zero, so after setNodeDisp -commit they still hold the previous state and
    // R0 would miss the imposed displacement. A tiny non-committing trial excursion makes them iterate
    // to the committed configuration before R0 is formed.
    {
        Vector Up(*U);
        for (int i = 0; i < Up.Size(); i++)
            Up(i) += 1.0e-9 * (1.0 + fabs(Up(i)));
        theModel->setResponse(Up, *Udot, *Ualphadotdot);
        if (theModel->updateDomain(theModel->getCurrentDomainTime(), deltaT) < 0)
            return -2;
    }
    theModel->setResponse(*U, *Udot, *Ualphadotdot);
    if (theModel->updateDomain(theModel->getCurrentDomainTime(), deltaT) < 0)
        return -1;
    if (TransientIntegrator::formUnbalance() < 0)
        return -2;

    int rc = 0;
    if (distSOE != nullptr) {
        rc = distSOE->mergeBToRoot();
        if (rc == 0)
            distSOE->zeroB();
        Vector status(1);
        if (distSOE->getProcessID() != 0) {
            if (distSOE->broadcastFromRoot(status) < 0)
                return -3;
            return (status(0) < 0.0) ? -4 : 0;
        }
        if (rc == 0)
            rc = (m_impl != nullptr) ? m_impl->applyStart(this, cudaSOE) : -5;
        status(0) = (rc == 0) ? 1.0 : -1.0;
        if (distSOE->broadcastFromRoot(status) < 0)
            return -3;
        return rc;
    }
    if (m_impl == nullptr)
        return -5;
    return m_impl->applyStart(this, cudaSOE);
}

// Per-step flow: GPU predictor -> setResponse at alpha level -> updateDomain at t + alphaF*dt.
// Linear::solveCurrentStep then formUnbalance (equilibrium + GPU RHS) and update (full kinematics).
int CudaExplicitAlpha::newStep(double _deltaT)
{
    ops_phase::mark(ops_phase::StepBegin);  // PHASETIMERS
    updateCount = 0;
    if (alphaF < 0.5 || alphaF > 1.0 || beta <= 0.0 || gamma <= 0.0 || _deltaT <= 0.0) {
        return -1;
    }
    AnalysisModel *theModel = this->getAnalysisModel();
    if (theModel == nullptr) {
        opserr << "WARNING CudaExplicitAlpha::newStep() - no AnalysisModel set\n";
        return -2;
    }
    CudaBcsrLinSOE *cudaSOE = nullptr;
    if (validateCudaSOE(cudaSOE) != 0) {
        return -3;
    }
    const bool deviceOn = cudaSOE->isCudaDeviceEnabled();
    if (deviceOn) {
        ensureDeviceImpl(cudaSOE);
        if (m_impl == nullptr) {
            opserr << "ERROR CudaExplicitAlpha::newStep() - GPU state not initialized; "
                   << "rebuild analysis with `system CuDSS`.\n";
            return -2;
        }
        cudaSOE->setXSyncMode(false);
    } else if (dynamic_cast<DistributedCudaBcsrLinSOE *>(this->getLinearSOE()) == nullptr) {
        opserr << "ERROR CudaExplicitAlpha::newStep() - GPU state not initialized; "
               << "rebuild analysis with `system CuDSS`.\n";
        return -2;
    }

    auto *distSOE = dynamic_cast<DistributedCudaBcsrLinSOE *>(this->getLinearSOE());
    ops_phase::setRank(distSOE != nullptr ? distSOE->getProcessID() : 0);  // PHASETIMERS
    // Drop any leftover B-skip flag from a prior formUnbalance that never reached solve().
    if (distSOE != nullptr)
        distSOE->setGlobalRhsOnDevice(false);

    // P0's integrator vectors only contain locally seeded DOFs after domainChanged.
    // Gather once, then skip on steady EQ steps (P0 already owns global GPU kinematics).
    if (distSOE != nullptr && motionNeedsGather) {
        if (distSOE->gatherOwnedToRoot(*U) < 0 ||
            distSOE->gatherOwnedToRoot(*Udot) < 0 ||
            distSOE->gatherOwnedToRoot(*Udotdot) < 0) {
            opserr << "ERROR CudaExplicitAlpha::newStep() - motion gather to root failed\n";
            return -5;
        }
        motionNeedsGather = false;
        deviceMotionStale = true;  // host motion may have gained remote DOFs
        ++stateEpoch;
    }

    *Ut = *U;
    *Utdot = *Udot;
    *Utdotdot = *Udotdot;
    if (_deltaT != deltaT) {
        deltaT = _deltaT;
        operatorsBuilt = false;
    }
    if (!operatorsBuilt) {
        if (deviceOn && m_impl == nullptr) {
            return -4;
        }
        // Workers still enter formOperators for collective assembly (deviceOn==false path).
        if (formOperators(cudaSOE) != 0) {
            opserr << "ERROR CudaExplicitAlpha::newStep() - formOperators failed\n";
            return -4;
        }
        operatorsBuilt = true;
    }

    if (initAccel && startPending) {
        if (applyStartCorrection(cudaSOE) != 0) {
            opserr << "ERROR CudaExplicitAlpha::newStep() - starting correction (-initAccel) failed\n";
            return -7;
        }
        startPending = false;
        ++stateEpoch;
        *Ut = *U;
        *Utdot = *Udot;
        *Utdotdot = *Udotdot;
    }

    if (deviceOn) {
        // Use the predictor launched at the end of the previous update() if nothing changed since.
        bool predicted = false;
        if (m_impl->predictorInFlight()) {
            if (predictorEpoch == stateEpoch && predictorDt == deltaT && !deviceMotionStale) {
                predicted = m_impl->finishPredictor() == 0;
            } else {
                m_impl->discardPredictor();
                deviceMotionStale = true;  // device U/Udot were advanced by the dropped predictor
            }
        }
        if (!predicted && m_impl->newStepPredictor(this) != 0) {
            opserr << "ERROR CudaExplicitAlpha::newStep() - newStepPredictor failed\n";
            return -5;
        }
    }
    // Send the predicted kinematics so workers share P0's GPU predictor result: each worker
    // receives only the entries of its own DOFs (all it reads), in one message.
    // On failure paths above, workers may already be waiting here — keep success path collective.
    if (distSOE != nullptr) {
        Vector *motion[6] = {U, Udot, Udotdot, Ualpha, Ualphadot, Ualphadotdot};
        if (distSOE->scatterLocalFromRoot(motion, 6) < 0) {
            opserr << "ERROR CudaExplicitAlpha::newStep() - motion broadcast failed\n";
            return -5;
        }
    } else if (!deviceOn) {
        opserr << "ERROR CudaExplicitAlpha::newStep() - GPU device disabled without DistributedCuDSS\n";
        return -5;
    }

    theModel->setResponse(*Ualpha, *Ualphadot, *Ualphadotdot);
    // Domain::update(newTime, dT) ignores dT: it sets ops_Dt = newTime - committedTime = alphaF*dt,
    // while element states were committed at the previous alpha level, a full dt earlier. Materials
    // that integrate over ops_Dt (e.g. ViscousDamper) then run on a slowed clock. Shift the domain's
    // committed time so ops_Dt = dt at the alpha-level evaluation (Domain::commit resets it).
    // (-updateElemDisp commits at t_{n+1}, so ops_Dt = alphaF*dt is already right there.)
    Domain *theDomain = updElemDisp ? 0 : theModel->getDomainPtr();
    if (theDomain != 0) {
        tStepStart = theModel->getCurrentDomainTime();
        theDomain->setCommittedTime(tStepStart + alphaF * deltaT - deltaT);
    }
    ops_phase::mark(ops_phase::PredictDone);  // PHASETIMERS
    const int opsPhaseRc = theModel->updateDomain(theModel->getCurrentDomainTime() + alphaF * deltaT, deltaT);  // PHASETIMERS
    ops_phase::mark(ops_phase::StateDetDone);  // PHASETIMERS
    if (opsPhaseRc < 0) {
        opserr << "ERROR CudaExplicitAlpha::newStep() - updateDomain failed at t="
               << theModel->getCurrentDomainTime()
               << " (alphaF*dt trial), |Ualpha|=" << Ualpha->Norm()
               << " |Ualphadot|=" << Ualphadot->Norm()
               << " |Ualphadotdot|=" << Ualphadotdot->Norm() << "\n";
        return -6;
    }
    return 0;
}

int CudaExplicitAlpha::formUnbalance()
{
    ops_phase::mark(ops_phase::UnbalBegin);  // PHASETIMERS
    struct OpsPhaseGuard_UnbalDone { ~OpsPhaseGuard_UnbalDone() { ops_phase::mark(ops_phase::UnbalDone); } } opsPhaseGuard_UnbalDone;  // PHASETIMERS
    auto *distSOE = dynamic_cast<DistributedCudaBcsrLinSOE *>(this->getLinearSOE());
    if (distSOE != nullptr)
        distSOE->setGlobalRhsOnDevice(false);

    if (TransientIntegrator::formUnbalance() < 0) {
        return -1;
    }
    ops_phase::mark(ops_phase::AssembleDone);  // PHASETIMERS
    CudaBcsrLinSOE *cudaSOE = nullptr;
    if (validateCudaSOE(cudaSOE) != 0) {
        return -2;
    }

    if (distSOE != nullptr) {
        // Merge Phat to root, clear local myB (anti-double-count), then either
        // upload Phat (alphaM~=alphaF) or transform on GPU. Status broadcast keeps
        // every rank's globalRhsOnDevice flag matched so DistCuDSS::solve collectives
        // cannot diverge on a root-only GPU failure.
        int rc = distSOE->mergeBToRoot();
        ops_phase::mark(ops_phase::MergeDone);  // PHASETIMERS
        if (rc == 0)
            distSOE->zeroB();

        Vector status(1);
        if (distSOE->getProcessID() != 0) {
            if (distSOE->broadcastFromRoot(status) < 0)
                return -2;
            if (status(0) < 0.0)
                return -2;
            distSOE->setGlobalRhsOnDevice(true);
            distSOE->setLocalSolution(true);  // update() reads X only at this rank's DOFs
            return 0;
        }

        if (rc == 0) {
            if (m_impl == nullptr || !cudaSOE->isCudaDeviceEnabled()) {
                opserr << "ERROR CudaExplicitAlpha::formUnbalance() - rank 0 has no CUDA device\n";
                rc = -2;
            } else if (areAlphaMFClose()) {
                // A = alphaM*M; device B is the merged Phat (no Atilde*M^{-1} transform).
                cudaSOE->setBPrimaryLocation(CudaBcsrLinSOE::DataLocation::Host);
                cudaSOE->syncBToDevice();
                rc = 0;
            } else {
                cudaSOE->setBPrimaryLocation(CudaBcsrLinSOE::DataLocation::Host);
                rc = m_impl->formUnbalance(cudaSOE);
            }
            if (rc == 0 && m_impl != nullptr) {
                m_impl->armSingleFactorSolve(cudaSOE, alphaM, areAlphaMFClose());
            }
        }

        status(0) = (rc == 0) ? 1.0 : -1.0;
        if (distSOE->broadcastFromRoot(status) < 0)
            return -2;
        if (rc == 0) {
            distSOE->setGlobalRhsOnDevice(true);
            distSOE->setLocalSolution(true);
        }
        return rc;
    }

    if (areAlphaMFClose()) {
        // serial: B already holds Phat; primary SOE has A = alphaM*M
        if (singleFactor && m_impl != nullptr) {
            cudaSOE->setBPrimaryLocation(CudaBcsrLinSOE::DataLocation::Host);
            cudaSOE->syncBToDevice();
            m_impl->armSingleFactorSolve(cudaSOE, alphaM, true);
        }
        return 0;
    }
    if (m_impl == nullptr)
        return -1;
    const int rc = m_impl->formUnbalance(cudaSOE);
    if (rc == 0) {
        m_impl->armSingleFactorSolve(cudaSOE, alphaM, false);
    }
    return rc;
}

int CudaExplicitAlpha::update(const Vector &aiPlusOne)
{
    ops_phase::mark(ops_phase::UpdateBegin);  // PHASETIMERS
    struct OpsPhaseGuard_UpdateDone { ~OpsPhaseGuard_UpdateDone() { ops_phase::mark(ops_phase::UpdateDone); } } opsPhaseGuard_UpdateDone;  // PHASETIMERS
    updateCount++;
    if (updateCount > 1) {
        opserr << "ERROR CudaExplicitAlpha::update() - called " << updateCount
               << " times in one step (Linear algorithm only)\n";
        return -1;  // linear algorithm only
    }
    AnalysisModel *theModel = this->getAnalysisModel();
    if (theModel == nullptr || U->Size() <= 0 || aiPlusOne.Size() != U->Size()) {
        return -2;
    }
    CudaBcsrLinSOE *cudaSOE = nullptr;
    if (validateCudaSOE(cudaSOE) != 0) {
        return -4;
    }

    if (cudaSOE->isCudaDeviceEnabled()) {
        if (m_impl == nullptr || m_impl->updateState(cudaSOE, incrementalAccel) != 0) {
            return -4;
        }
        // Start the next step's predictor now (it needs only the new motion and the operators), so the
        // GPU runs it while the host finishes this step; newStep checks that nothing changed since.
        if (!noPredictorOverlap && !m_deviceUsesFloat && operatorsBuilt &&
            m_impl->launchPredictor(this) == 0) {
            predictorEpoch = stateEpoch;
            predictorDt = deltaT;
        }
    } else {
        // Worker: X already broadcast on host by DistributedCudaBcsrLinSOE::solve.
        if (incrementalAccel) {
            Udotdot->addVector(1.0, aiPlusOne, 1.0);
        } else {
            *Udotdot = aiPlusOne;
        }
    }

    // -noSecondPass: skip the element update in update() (OpenSees' second pass at (u_{n+alpha}, v_{n+1}));
    // the alpha-level evaluation of newStep is then the committing one: the method as published.
    theModel->setVel(*Udot);
    theModel->setAccel(*Udotdot);
    if (!noSecondPass && theModel->updateDomain() < 0) {
        opserr << "ERROR CudaExplicitAlpha::update() - updateDomain failed"
               << " |U|=" << U->Norm()
               << " |Udot|=" << Udot->Norm()
               << " |Udotdot|=" << Udotdot->Norm()
               << " updateCount=" << updateCount << "\n";
        return -3;
    }
    theModel->setDisp(*U);
    return 0;
}

int CudaExplicitAlpha::commit()
{
    ops_phase::mark(ops_phase::CommitBegin);  // PHASETIMERS
    struct OpsPhaseGuard_CommitDone { ~OpsPhaseGuard_CommitDone() { ops_phase::mark(ops_phase::CommitDone); } } opsPhaseGuard_CommitDone;  // PHASETIMERS
    AnalysisModel *theModel = this->getAnalysisModel();
    if (theModel == nullptr) {
        return -1;
    }
    // Domain was left at t + alphaF*dt after newStep; advance to t + dt.
    theModel->setCurrentDomainTime(theModel->getCurrentDomainTime() + (1.0 - alphaF) * deltaT);
    if (updElemDisp) {
        theModel->updateDomain();
    }
    return theModel->commitDomain();
}

int CudaExplicitAlpha::revertToLastStep()
{
    // undo the committed-time shift of newStep (Domain::revertToLastCommit used the shifted time)
    if (tStepStart >= 0.0) {
        if (Domain *theDomain = this->getAnalysisModel() ? this->getAnalysisModel()->getDomainPtr() : 0) {
            theDomain->setCurrentTime(tStepStart);
            theDomain->setCommittedTime(tStepStart);
        }
    }
    CudaBcsrLinSOE *cudaSOE = nullptr;
    if (validateCudaSOE(cudaSOE) == 0) {
        cudaSOE->setXSyncMode(true);
    }
    if (U->Size() > 0) {
        *U = *Ut;
        *Udot = *Utdot;
        *Udotdot = *Utdotdot;
    }
    motionNeedsGather = true;
    deviceMotionStale = true;
    ++stateEpoch;
    return 0;
}

double CudaExplicitAlpha::getCFactor() { return c2; }

const Vector &CudaExplicitAlpha::getVel() { return *Ualphadot; }  // alpha-level velocity

int CudaExplicitAlpha::sendSelf(int cTag, Channel &theChannel)
{
    Vector data(8);
    data(0) = alphaM;
    data(1) = alphaF;
    data(2) = beta;
    data(3) = gamma;
    data(4) = updElemDisp ? 1.0 : 0.0;
    data(5) = incrementalAccel ? 1.0 : 0.0;
    data(6) = useAlphaCloseCheck ? 1.0 : 0.0;
    data(7) = initAccel ? 1.0 : 0.0;
    return theChannel.sendVector(this->getDbTag(), cTag, data);
}

int CudaExplicitAlpha::recvSelf(int cTag, Channel &theChannel, FEM_ObjectBroker &theBroker)
{
    Vector data(8);
    if (theChannel.recvVector(this->getDbTag(), cTag, data) < 0) {
        return -1;
    }
    alphaM = data(0);
    alphaF = data(1);
    beta = data(2);
    gamma = data(3);
    updElemDisp = data(4) > 0.5;
    incrementalAccel = data(5) > 0.5;
    useAlphaCloseCheck = data(6) > 0.5;
    initAccel = data(7) > 0.5;
    operatorsBuilt = false;
    return 0;
}

void CudaExplicitAlpha::Print(OPS_Stream &s, int flag)
{
    (void)flag;
    s << "CudaExplicitAlpha alphaF=" << alphaF << " alphaM=" << alphaM
      << " initAccel=" << (initAccel ? 1 : 0) << " noSecondPass=" << (noSecondPass ? 1 : 0)
      << " tangentAtStart=" << (tangentAtStart ? 1 : 0) << " stiffnessFactor=" << stiffnessFactor;
    s << endln;
}

int CudaExplicitAlpha::revertToStart()
{
    CudaBcsrLinSOE *cudaSOE = nullptr;
    if (validateCudaSOE(cudaSOE) == 0) {
        cudaSOE->setXSyncMode(true);
    }
    if (U->Size() > 0) {
        Ut->Zero();
        Utdot->Zero();
        Utdotdot->Zero();
        U->Zero();
        Udot->Zero();
        Udotdot->Zero();
        if (m_impl != nullptr && m_impl->getSize() > 0) {
            m_impl->zeroState();
        }
    }
    startPending = true;
    deviceMotionStale = true;
    ++stateEpoch;
    return 0;
}
