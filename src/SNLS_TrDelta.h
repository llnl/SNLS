#pragma once

#include "SNLS_base.h"
#include "SNLS_value_type.h"

#include <stdlib.h>
#include <iostream>
#ifdef __snls_host_only__
#include <string>
#include <sstream>
#include <iomanip>
#endif

namespace snls {

struct TrDeltaInput {
   double xiLG = 0.75;
   double xiUG = 1.4;
   double xiIncDelta = 1.5;
   double xiLO = 0.35;
   double xiUO = 5.0;
   double xiDecDelta = 0.25;
   double xiForcedIncDelta = 1.2;
   double deltaInit = 1.0;
   double deltaMin = 1e-12;
   double deltaMax = 1e4;
};

class TrDeltaControl
{
public:
   __snls_hdev__
   TrDeltaControl() :
      _xiLG(0.75),
      _xiUG(1.4),
      _xiIncDelta(1.5),
      _xiLO(0.35),
      _xiUO(5.0),
      _xiDecDelta(0.25),
      _xiForcedIncDelta(1.2),
      _deltaInit(1.0),
      _deltaMin(1e-12),
      _deltaMax(1e4),
      _rejectResIncrease(true)
   {
      this->checkParams() ;
   }

   __snls_hdev__
   TrDeltaControl(const TrDeltaInput* tdi) :
      _xiLG(tdi->xiLG),
      _xiUG(tdi->xiUG),
      _xiIncDelta(tdi->xiIncDelta),
      _xiLO(tdi->xiLO),
      _xiUO(tdi->xiUO),
      _xiDecDelta(tdi->xiDecDelta),
      _xiForcedIncDelta(tdi->xiForcedIncDelta),
      _deltaInit(tdi->deltaInit),
      _deltaMin(tdi->deltaMin),
      _deltaMax(tdi->deltaMax),
      _rejectResIncrease(true)
   {
      this->checkParams() ;
   }

   __snls_hdev__ double getDeltaInit() const { return _deltaInit;} ;

   /// Value-type form of decrDelta for the points in m; returns the points
   /// that stayed above deltaMin (points outside m count as successful).
   template<class R>
   __snls_hdev__
   snls::mask_t<R> decrDeltaV(const snls::mask_t<R>& m, [[maybe_unused]] void *strm, R &delta, const R& normfull,
                              const snls::mask_t<R>& took_full) const
   {
      using snls::any; using snls::set_where;
      const auto fullStep = m && took_full;
      if ( any(fullStep) )
      {
         R tempa = delta    * _xiDecDelta ;
         R tempb = normfull * _xiDecDelta ;
         set_where(fullStep, delta, sqrt( tempa*tempb ));
      }
      const auto partialStep = m && !took_full;
      if ( any(partialStep) )
         set_where(partialStep, delta, delta * _xiDecDelta);

      const auto low = m && (delta < _deltaMin);
      if ( any(low) )
      {
         set_where(low, delta, _deltaMin);
#ifdef __snls_host_only__
         if constexpr (snls::is_scalar_value<R>()) {
            if (strm) { *((std::ostream *) strm) << "delta now at min " << delta << std::endl ; }
         }
#endif
      }
#ifdef __snls_host_only__
      else if constexpr (snls::is_scalar_value<R>()) {
         if (strm) { *((std::ostream *) strm) << "decr delta to " << delta << std::endl ; }
      }
#endif
      return !low;
   }

   __snls_hdev__   
   bool decrDelta([[maybe_unused]] void *strm, double &delta, double normfull, bool took_full) const
   {
      return decrDeltaV<double>(true, strm, delta, normfull, took_full);
   }

   /// Value-type form of decrDeltaPastFullStep for the points in m; returns
   /// the points that stayed above deltaMin.
   template<class R>
   __snls_hdev__
   snls::mask_t<R> decrDeltaPastFullStepV(const snls::mask_t<R>& m, void* strm, R& delta, const R& normfull,
                                          const snls::mask_t<R>& took_full) const
   {
      snls::mask_t<R> success = snls::all_lanes<R>();
      snls::mask_t<R> loop = m && took_full;
      while (true) {
         loop = loop && success && (delta >= normfull);
         if (!snls::any(loop)) { break; }
         success = snls::merge_mask(loop, this->decrDeltaV<R>(loop, strm, delta, normfull, took_full), success);
      }
      return success;
   }

   /**
    * @brief Decrease delta after a rejected step so that the retried step differs.
    *
    * A rejected step is retried from the same x with the same Newton step. If
    * the rejected step was the full Newton step (took_full) and delta is still
    * >= normfull afterwards, the full Newton step still fits in the trust
    * region and the retry would be the identical step: same residual, same
    * rejection, one wasted residual/Jacobian evaluation. decrDelta's took_full
    * branch uses the geometric mean of delta and normfull, so one call does
    * not guarantee delta < normfull. This keeps decreasing until it does (or
    * deltaMin is reached), which lands on the same delta the wasted retries
    * would have produced. The loop terminates: repeated took_full decreases
    * converge to xiDecDelta^2 * normfull < normfull.
    *
    * Only valid for solvers whose retry reuses the same Newton step (the
    * Jacobian is unchanged by a rejection), e.g. SNLSTrDlDenseG and its batch
    * version. Not for SNLSHybrdTrDLDenseG, which updates its Jacobian
    * approximation from the rejected trial, so its retry is a different step.
    *
    * Ported from ExaConstit's trust-region solver (TrDeltaControl::UpdateDelta).
    */
   __snls_hdev__
   bool decrDeltaPastFullStep(void* strm, double& delta, double normfull, bool took_full) const
   {
      return decrDeltaPastFullStepV<double>(true, strm, delta, normfull, took_full);
   }

   /// Value-type form of incrDelta for the points in m
   template<class R>
   __snls_hdev__
   void incrDeltaV(const snls::mask_t<R>& m, [[maybe_unused]] void* strm, R &delta) const
   {
      using snls::any; using snls::set_where;
      set_where(m, delta, delta * _xiIncDelta);
      const auto high = m && (delta > _deltaMax);
      if ( any(high) )
      {
         set_where(high, delta, _deltaMax);
#ifdef __snls_host_only__
         if constexpr (snls::is_scalar_value<R>()) {
            if (strm) { *((std::ostream *) strm) << "delta now at max " << delta << std::endl ; }
         }
#endif
      }
#ifdef __snls_host_only__
      else if constexpr (snls::is_scalar_value<R>()) {
         if (strm) { *((std::ostream *) strm) << "incr delta to "    << delta << std::endl ; }
      }
#endif
   }

   __snls_hdev__
   void incrDelta([[maybe_unused]] void* strm, double  &delta) const
   {
      incrDeltaV<double>(true, strm, delta);
   }

   /// Value-type form of updateDelta for the points in m: the trust-region
   /// update from the actual and predicted residual change. Returns the
   /// points whose update succeeded (points outside m count as successful);
   /// reject and rho change only for the points in m.
   template<class R>
   __snls_hdev__ snls::mask_t<R> updateDeltaV
   (
      const snls::mask_t<R>& m ,
      void    * strm      ,
      R       & delta     ,
      const R & res       ,
      const R & res_0     ,
      const R & pred_resid,
      snls::mask_t<R> & reject    , // reject_prev
      const snls::mask_t<R>& took_full , // use_nr
      const R & normfull  , // nr2norm
      R       & rho       ) const
   {
      using snls::any; using snls::select; using snls::set_where; using snls::merge_mask;
      snls::mask_t<R> success = snls::all_lanes<R>();
      const R actual_change = res - res_0;
      const R pred_change   = pred_resid - res_0;

      const auto zeroPred = m && (pred_change == 0e0);
      if ( any(zeroPred) )
      {
         const auto atMax = zeroPred && (delta >= _deltaMax);
         if ( any(atMax) ) {
            // things are going badly enough that the solver should probably stop
#ifdef __snls_host_only__
            if constexpr (snls::is_scalar_value<R>()) {
               if (strm) { *((std::ostream *) strm) << "predicted change is zero and delta at max" << std::endl; }
            }
#endif
            success = success && !atMax ;
         }
         const auto forceIncrease = zeroPred && !atMax;
         if ( any(forceIncrease) ) {
#ifdef __snls_host_only__
            if constexpr (snls::is_scalar_value<R>()) {
               if (strm) { *((std::ostream *) strm) << "predicted change is zero, forcing delta larger" << std::endl; }
            }
#endif
            set_where(forceIncrease, delta, fmin( delta * _xiForcedIncDelta, R(_deltaMax) ));
            // ierr = IERR_UPD_DELTA_PRZ_p; // do not report this as a failure
         }
      }
      const auto nonzeroPred = m && !(pred_change == 0e0);
      if ( any(nonzeroPred) )
      {
         set_where(nonzeroPred, rho, actual_change / select(nonzeroPred, pred_change, R(1.0)));
#ifdef __snls_host_only__
         if constexpr (snls::is_scalar_value<R>()) {
            if (strm) { *((std::ostream *) strm) << "rho = " << rho << std::endl; }
         }
#endif
         const auto good = nonzeroPred && ( rho > _xiLG ) &&
                           ( actual_change < 0e0 ) &&
                           ( rho < _xiUG );
         const auto incr = good && !took_full;
         if ( any(incr) ) {
            this->incrDeltaV<R>(incr, strm, delta);
         }
         const auto decr = nonzeroPred && !good && ( ( rho < _xiLO ) ||
                                                     ( rho > _xiUO ) );
         if ( any(decr) )
         { 
            success = merge_mask(decr, this->decrDeltaV<R>(decr, strm, delta, normfull, took_full), success);
         }
      } // pred_change == 0

      // residual increasing, need to reject solution
      // (have already decreased delta, rho < 0); do not make this >= , may
      // have res and res_0 both zero and that is ok
      const snls::mask_t<R> increased = _rejectResIncrease ? snls::mask_t<R>( actual_change > 0e0 ) : snls::no_lanes<R>();
      reject = merge_mask(m, increased, reject);

      return success;
   }

   __snls_hdev__ bool updateDelta
   (
      void    * strm      ,
      double  & delta     ,
      double    res       ,
      double    res_0     ,
      double    pred_resid,
      bool    & reject    , // reject_prev
      bool      took_full , // use_nr
      double    normfull  , // nr2norm
      double  & rho       ) const
   {
      return updateDeltaV<double>(true, strm, delta, res, res_0, pred_resid, reject, took_full, normfull, rho);
   }

   __snls_hdev__ bool updateDelta
   (
      void    * strm      ,
      double  & delta     ,
      double    res       ,
      double    res_0     ,
      double    pred_resid,
      bool    & reject    , // reject_prev
      bool      took_full , // use_nr
      double    normfull   // nr2norm
      ) const
   {
      double rho = 0.0;
      return updateDeltaV<double>(true, strm, delta, res, res_0, pred_resid, reject, took_full, normfull, rho);
   }


private:
   
   __snls_hdev__ void checkParams() const
   {
      if ( ( _deltaMin <= 0 ) ||
         ( _deltaMax <= _deltaMin ) ||
         ( _xiLG <= _xiLO ) ||
         ( _xiUG >= _xiUO ) ||
         ( _xiIncDelta <= 1 ) ||
         ( ( _xiDecDelta >= 1 ) || ( _xiDecDelta <= 0 ) ) ||
         ( _xiForcedIncDelta <= 1 ) 
         ) {
         SNLS_FAIL("TrDeltaControl::checkParams", "bad setting") ;
      }
   }

public:
   double _xiLG, _xiUG, _xiIncDelta, _xiLO, _xiUO, _xiDecDelta, _xiForcedIncDelta, _deltaInit, _deltaMin, _deltaMax;
   bool  _rejectResIncrease ;
};

} // end snls namespace