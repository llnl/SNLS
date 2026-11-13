#pragma once

#include "SNLS_base.h"
#include "SNLS_TrDelta.h"
#include "SNLS_linalg.h"

#include <stdlib.h>
#include <iostream>
#ifdef __snls_host_only__
#include <string>
#include <sstream>
#include <iomanip>
#endif

namespace snls {

/** Helper templates to ensure compliant CRJ implementations */
template<typename CRJ, typename = void>
struct has_valid_computeRJ : std::false_type { static constexpr bool value = false;};

template<typename CRJ>
struct has_valid_computeRJ <
   CRJ,typename std::enable_if<
       std::is_same<
           decltype(std::declval<CRJ>().computeRJ(std::declval<double* const>(), std::declval<double* const>(),std::declval<const double *>())),
           bool  
       >::value
       ,
       void
   >::type
>: std::true_type { static constexpr bool value = true;};

template<typename CRJ, typename = void>
struct has_valid_computeRJ_lambda : std::false_type { static constexpr bool value = false;};

template<typename CRJ>
struct has_valid_computeRJ_lambda <
   CRJ,typename std::enable_if<
       std::is_same<
           decltype(std::declval<CRJ>().operator()(std::declval<double* const>(), std::declval<double* const>(),std::declval<const double *>())),
           bool  
       >::value
       ,
       void
   >::type
>: std::true_type { static constexpr bool value = true;};

template<typename CRJ, typename = void>
struct has_ndim : std::false_type { static constexpr bool value = false;};

template<typename CRJ>
struct has_ndim <
   CRJ,typename std::enable_if<
       std::is_same<
           decltype(CRJ::nDimSys),
           const int  
       >::value
       ,
       void
   >::type
>: std::true_type { static constexpr bool value = true;};


/** Helper templates to ensure compliant CFJ implementations */
// Note these are not always perfect as the compiler will automatically convert between types if it can
// so if you don't have a reference on your type or have something like an int/char/etc the compiler
// would be quite happy to accept.
// We could further restrict things if we had access to c++20 and could just use concepts
// as seen in this example code:
// https://stackoverflow.com/a/70954691
template<typename CFJ, typename = void>
struct has_valid_computeFJ : std::false_type { static constexpr bool value = false;};

template<typename CFJ>
struct has_valid_computeFJ <
   CFJ,typename std::enable_if_t<
       std::is_same_v<
           decltype(std::declval<CFJ>().computeFJ(std::declval<double&>(), std::declval<double&>(),std::declval<double>())),
           bool
       >
   >
>: std::true_type { static constexpr bool value = true;};

template<typename CFJ, typename = void>
struct has_valid_computeFJ_lamb : std::false_type { static constexpr bool value = false;};

template<typename CFJ>
struct has_valid_computeFJ_lamb <
   CFJ,typename std::enable_if_t<
       std::is_same_v<
           decltype(std::declval<CFJ>().operator()(std::declval<double&>(), std::declval<double&>(),std::declval<double>())),
           bool
       >
   >
>: std::true_type { static constexpr bool value = true;};

/// Value-type form of the dogleg step (see SNLS_value_type.h): x moves by
/// delx for the points in active; use_nr, delx and pred_resid are set for
/// them. For one point (double) these are the original operations.
template<int nDim, class R>
__snls_hdev__
inline
void doglegV(const snls::mask_t<R>& active,
             const R& delta,
             const R& res_0,
             const R& nr_norm,
             const R& Jg_2,
             const R* const grad,
             const R* const nrStep,
             R* const delx,
             R* const x,
             R &pred_resid,
             snls::mask_t<R> &use_nr,
#ifdef __snls_host_only__
             std::ostream* _os
#else
             [[maybe_unused]] char* _os
#endif
             ) {
   using snls::any; using snls::select; using snls::set_where;
   // No need to do any other calculations if this condition is true
   use_nr = ( nr_norm <= delta );
   const auto newton = active && use_nr;
   if ( any(newton) ) {
      // the Newton step is inside the trust region
      for (int iX = 0; iX < nDim; ++iX) {
         set_where(newton, delx[iX], nrStep[iX]);
      }
      set_where(newton, pred_resid, 0e0);
#ifdef __snls_host_only__
      if constexpr (snls::is_scalar_value<R>()) {
         if ( _os != nullptr ) {
            *_os << "trying newton step" << std::endl ;
         }
      }
#endif
   }
   const auto other = active && !use_nr;
   if ( any(other) ) {
      // step along the steepest descent direction (first leg) or between
      // the Cauchy point and the Newton step (second leg)
      const R norm2_grad = snls::linalg::dotProd<nDim>(grad, grad);
      const R norm_grad = sqrt( norm2_grad );
      const auto jg_pos = ( Jg_2 > 0.0 );
      const auto ng_pos = ( norm_grad > 0.0 );
      const R alpha = select(jg_pos, R(norm2_grad / select(jg_pos, Jg_2, R(1.0))), R(1.0));
      const R norm_grad_inv = select(ng_pos, R(1.0 / select(ng_pos, norm_grad, R(1.0))), R(1.0));
      const R norm_s_sd_opt = alpha * norm_grad;

      const auto leg1 = other && ( norm_s_sd_opt >= delta );
      if ( any(leg1) ) {
         // use step along steapest descent direction
         {
            const R factor = -delta * norm_grad_inv;
            for (int iX = 0; iX < nDim; ++iX) {
               set_where(leg1, delx[iX], factor * grad[iX]);
            }
         }
         {
            const R val = -(delta * norm_grad) + 0.5 * delta * delta * Jg_2 * (norm_grad_inv * norm_grad_inv);
            set_where(leg1, pred_resid, sqrt(fmax(2.0 * val + res_0 * res_0, R(0.0))));
         }
#ifdef __snls_host_only__
         if constexpr (snls::is_scalar_value<R>()) {
            if ( _os != nullptr ) {
               *_os << "trying step along first leg" << std::endl ;
            }
         }
#endif
      }
      const auto leg2 = other && !( norm_s_sd_opt >= delta );
      if ( any(leg2) ) {
         R beta;
         {
            R qb = 0.0;
            R qa = 0.0;
            for (int iX = 0; iX < nDim; ++iX) {
               R p_iX = nrStep[iX] + alpha * grad[iX];
               qa += p_iX * p_iX;
               qb += p_iX * grad[iX];
            }
            // Previously qb = (-p^t g / ||g||) * alpha * ||g|| * 2.0
            // However, we can see that this simplifies a bit and also with the beta term
            // down below we there's a common factor of 2.0 that we can eliminate from everything
            qb *= alpha;
            // qc and beta depend on delta
            //
            const R qc = norm_s_sd_opt * norm_s_sd_opt - delta * delta;
            beta = (qb + sqrt(qb * qb - qa * qc)) / qa;
         }
#if defined(SNLS_DEBUG) && defined(SNLS_EXTRA_DEBUG_CHECKS)
         if ( any(leg2 && (beta > 1.0 || beta < 0.0)) ) {
            SNLS_FAIL(__func__, "beta not in [0,1]") ;
         }
#endif
         beta = fmax(R(0.0), fmin(R(1.0), beta)) ; // to deal with any roundoff

         // delx[iX] = alpha*ngrad[iX] + beta*p[iX] = beta*nrStep[iX] - (1.0-beta)*alpha*grad[iX]
         //
         {
            const R omb  = 1.0 - beta;
            const R omba = omb * alpha;
            for (int iX = 0; iX < nDim; ++iX) {
               set_where(leg2, delx[iX], beta * nrStep[iX] - omba * grad[iX]);
            }
            const R res_cauchy = select(jg_pos, R(sqrt(fmax(res_0 * res_0 - alpha * norm2_grad, R(0.0)))), res_0);
            set_where(leg2, pred_resid, omb * res_cauchy);
         }
#ifdef __snls_host_only__
         if constexpr (snls::is_scalar_value<R>()) {
            if ( _os != nullptr ) {
               *_os << "trying step along second leg" << std::endl ;
            }
         }
#endif
      }
   }
   // update x here to keep in line with batch version
   for (int iX = 0; iX < nDim; iX++) {
      set_where(active, x[iX], x[iX] + delx[iX]);
   }
}

template<int nDim>
__snls_hdev__
inline
void dogleg(const double delta,
            const double res_0,
            const double nr_norm,
            const double Jg_2,
            const double* const grad,
            const double* const nrStep,
            double* const delx,
            double* const x,
            double &pred_resid,
            bool &use_nr,
#ifdef __snls_host_only__
            std::ostream* _os
#else
            [[maybe_unused]] char* _os
#endif
            ) {
   doglegV<nDim, double>(true, delta, res_0, nr_norm, Jg_2, grad, nrStep, delx, x, pred_resid, use_nr, _os);
}// end non-batch dogleg

// Add a simple swap function for our swapping values
// if we weren't using these functions on the GPU we could just use
// std::swap
template<class T>
__snls_hdev__
inline
void snls_swap(T& v1, T& v2) {
   const T v3(v1); v1 = v2; v2 = v3;
}

/**
 * @brief Value-type form of updateDelta for the points in m (see
 * SNLS_value_type.h): converged and failed (deltaFailure) are set for the
 * points that converge or fail here; for one point (double) these are the
 * original operations.
 * @tparam IdenticalRetry true for solvers whose retry after a rejection reuses
 * the same Newton step (SNLSTrDlDenseG). Then a rejected full Newton step is
 * followed by enough delta decreases that the retry actually differs (see
 * TrDeltaControl::decrDeltaPastFullStep). False keeps the original behavior,
 * which SNLSHybrdTrDLDenseG needs.
 */
template<int nDim, bool IdenticalRetry, class R>
__snls_hdev__
inline
void updateDeltaV(const snls::mask_t<R>& m,
                  const TrDeltaControl* const deltaControl,
                  const R* const residual,
                  const R& res_0,
                  const R& pred_resid,
                  const R& nr_norm,
                  const double tolerance,
                  const snls::mask_t<R>& use_nr,
                  const snls::mask_t<R>& rjSuccess,
                  R& delta,
                  R& res,
                  R& rhoLast,
                  snls::mask_t<R>& reject_prev,
                  snls::mask_t<R>& converged,
                  snls::mask_t<R>& failed,
#ifdef __snls_host_only__
                 std::ostream* os
#else
                 char* os
#endif
                  )
{
   using snls::any; using snls::set_where; using snls::merge_mask;
   const auto evalFailed = m && !rjSuccess;
   if ( any(evalFailed) ) {
      // the evaluation failed: decrease delta and retry
      auto deltaSuccess = deltaControl->decrDeltaV<R>(evalFailed, os, delta, nr_norm, use_nr );
      if constexpr (IdenticalRetry) {
         const auto again = evalFailed && deltaSuccess;
         if ( any(again) ) {
            deltaSuccess = merge_mask(again, deltaControl->decrDeltaPastFullStepV<R>(again, os, delta, nr_norm, use_nr), deltaSuccess);
         }
      }
      failed = failed || (evalFailed && !deltaSuccess);
      reject_prev = reject_prev || (evalFailed && deltaSuccess);
   }
   const auto evalOk = m && rjSuccess;
   if ( any(evalOk) ) {
      set_where(evalOk, res, snls::linalg::norm<nDim>(residual));
#ifdef __snls_host_only__
      if constexpr (snls::is_scalar_value<R>()) {
         if ( os != nullptr ) {
            *os << "res = " << res << std::endl ;
         }
      }
#endif
      // could also check other things here, e.g. the gradient
      //
      // allow to exit now, may have forced one iteration anyway, in which
      // case the delta update can do funny things if the residual was
      // already very small
      const auto conv = evalOk && ( res < tolerance );
      if ( any(conv) ) {
#ifdef __snls_host_only__
         if constexpr (snls::is_scalar_value<R>()) {
            if ( os != nullptr ) {
               *os << "converged" << std::endl ;
            }
         }
#endif
         converged = converged || conv;
      }
      const auto upd = evalOk && !conv;
      if ( any(upd) ) {
         auto deltaSuccess = deltaControl->updateDeltaV<R>(upd, os, delta, res, res_0, pred_resid,
                                                           reject_prev, use_nr, nr_norm, rhoLast) ;
         if constexpr (IdenticalRetry) {
            const auto again = upd && deltaSuccess && reject_prev;
            if ( any(again) ) {
               deltaSuccess = merge_mask(again, deltaControl->decrDeltaPastFullStepV<R>(again, os, delta, nr_norm, use_nr), deltaSuccess);
            }
         }
         failed = failed || (upd && !deltaSuccess);
      }
   }
}

/// One system (double): updateDeltaV without the identical-retry decrease
/// (SNLSHybrdTrDLDenseG: its retry uses an updated Jacobian)
template<int nDim>
__snls_hdev__
inline
void updateDelta(const TrDeltaControl* const deltaControl,
                 const double* const residual,
                 const double res_0,
                 const double pred_resid,
                 const double nr_norm,
                 const double tolerance,
                 const bool use_nr,
                 const bool rjSuccess,
                 double& delta,
                 double& res,
                 double& rhoLast,
                 bool& reject_prev,
                 SNLSStatus_t& status,
#ifdef __snls_host_only__
                 std::ostream* os
#else
                 char* os
#endif
                 )
{
   bool isConverged = false, isFailed = false;
   updateDeltaV<nDim, false, double>(true, deltaControl, residual, res_0, pred_resid, nr_norm, tolerance,
                                     use_nr, rjSuccess, delta, res, rhoLast, reject_prev, isConverged, isFailed, os);
   if ( isFailed ) { status = SNLSStatus_t::deltaFailure; }
   else if ( isConverged ) { status = SNLSStatus_t::converged; }
} // end update delta

} // end snls namespace