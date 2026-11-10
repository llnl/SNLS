#pragma once
/**
 * @file SNLS_TrDLDenseG_Lanes.h
 * @brief SNLSTrDlDenseG for a value type R that holds several points
 * solved in lockstep (see SNLS_value_type.h).
 *
 * Every point runs exactly the iteration of SNLSTrDlDenseG::solveInit() /
 * solveStep(): the same dogleg step, trust-region update and Newton LU
 * (the kernels are shared: doglegV, updateDeltaV, SNLS_LUP_SolveV). A
 * point that has converged or failed keeps its state while the others
 * continue; the solve ends when no point is still iterating, as a warp of
 * GPU threads does. With R = double this is one point and matches
 * SNLSTrDlDenseG.
 *
 * The problem class provides
 *   static constexpr int nDimSys;
 *   mask computeRJ(R* r, R* J, const R* x);   // mask_t<R> or bool
 */

#include "SNLS_base.h"
#include "SNLS_value_type.h"
#include "SNLS_linalg.h"
#include "SNLS_lup_solve.h"
#include "SNLS_TrDelta.h"
#include "SNLS_kernels.h"

namespace snls {

template<class CRJ, class R>
class SNLSTrDlDenseG_Lanes
{
   public:
      static constexpr int nDim = CRJ::nDimSys;
      static constexpr int nLanes = lanes_of<R>();
      using M = mask_t<R>;

      /// solution (in: initial guess, out: solution)
      R _x[nDim];
      /// points that converged / that stopped without converging
      M converged, failed;
      /// computeRJ evaluations per point while it was iterating
      int fevals[nLanes];

      __snls_hdev__ SNLSTrDlDenseG_Lanes(CRJ& crj) : m_crj(crj) {}

      __snls_hdev__ void setupSolver(int maxIter, double tolerance, const TrDeltaControl* deltaControl)
      {
         m_maxIter = maxIter;
         m_tolerance = tolerance;
         m_deltaControl = deltaControl;
      }

      /// Solve for the points in active (the others are left alone).
      __snls_hdev__ void solve(const M& active0)
      {
         R residual[nDim], Jacobian[nDim * nDim];
         R grad[nDim], nrStep[nDim], delx[nDim];
         for (int i = 0; i < nDim; ++i) { grad[i] = 0.0; nrStep[i] = 0.0; delx[i] = 0.0; }
         M active = active0;
         converged = no_lanes<R>();
         failed = no_lanes<R>();
         for (int l = 0; l < nLanes; ++l) { fevals[l] = 0; }

         // solveInit
         R delta = m_deltaControl->getDeltaInit();
         {
            const M rjSuccess = computeRJ(residual, Jacobian, active);
            failed = failed || (active && !rjSuccess);   // initEvalFailure
            active = active && rjSuccess;
         }
         R res = linalg::norm<nDim>(residual);
         R res_0 = res;
         R Jg_2 = 0.0;
         R rhoLast = 0.0;
         M reject_prev = no_lanes<R>();

         // solveStep, while any point is still iterating
         for (int iter = 0; iter < m_maxIter && any(active); ++iter) {
            const M fresh = active && !reject_prev;
            if (any(fresh)) {
               R g[nDim], ntemp[nDim];
               linalg::matTVecMult<nDim, nDim>(Jacobian, residual, g);
               linalg::matVecMult<nDim, nDim>(Jacobian, g, ntemp);
               const R jg2 = linalg::dotProd<nDim>(ntemp, ntemp);
               // Newton step (computeNewtonStep)
               R newton[nDim];
               const M luOk = ::SNLS_LUP_SolveV<nDim>(Jacobian, newton, residual);
               for (int i = 0; i < nDim; ++i) {
                  set_where(fresh, grad[i], g[i]);
                  set_where(fresh, nrStep[i], R(-newton[i]));
               }
               set_where(fresh, Jg_2, jg2);
               failed = failed || (fresh && !luOk);       // linearSolveFailure
               active = active && !(fresh && !luOk);
            }

            const R nr_norm = linalg::norm<nDim>(nrStep);
            R pred_resid = 0.0;
            M use_nr = no_lanes<R>();
            doglegV<nDim, R>(active, delta, res_0, nr_norm, Jg_2, grad, nrStep, delx, _x, pred_resid, use_nr, nullptr);
            reject_prev = no_lanes<R>();

            const M rjSuccess = computeRJ(residual, Jacobian, active);
            M conv = no_lanes<R>(), fail = no_lanes<R>();
            updateDeltaV<nDim, true, R>(active, m_deltaControl, residual, res_0, pred_resid, nr_norm, m_tolerance,
                                        use_nr, rjSuccess, delta, res, rhoLast, reject_prev, conv, fail, nullptr);
            converged = converged || conv;
            failed = failed || fail;
            const M rejected = active && !conv && !fail && reject_prev;
            if (any(rejected)) {
               set_where(rejected, res, res_0);
               for (int i = 0; i < nDim; ++i) { set_where(rejected, _x[i], R(_x[i] - delx[i])); } // reject(delx)
            }
            reject_prev = rejected;
            active = active && !conv && !fail;
            set_where(active, res_0, res);
         }
         failed = failed || active; // hit the iteration limit
      }

   private:
      __snls_hdev__ M computeRJ(R* const r, R* const J, const M& active)
      {
         for (int l = 0; l < nLanes; ++l) { fevals[l] += mask_lane(active, l) ? 1 : 0; }
         return M(m_crj.computeRJ(r, J, _x));
      }

      CRJ& m_crj;
      int m_maxIter = 200;
      double m_tolerance = 1e-10;
      const TrDeltaControl* m_deltaControl = nullptr;
};

} // namespace snls
