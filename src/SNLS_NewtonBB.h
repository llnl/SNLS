// -*-c++-*-

#ifndef SNLS_NEWTONBB_H
#define SNLS_NEWTONBB_H

#include "SNLS_base.h"
#include "SNLS_kernels.h"
#include "SNLS_value_type.h"

#include <stdlib.h>
#include <iostream>
#ifdef __snls_host_only__
#include <string>
#include <sstream>
#include <iomanip>
#endif

//////////////////////////////////////////////////////////////////////

namespace snls {

const double mulTolXDefault = 1e-4 ;

/// CFJ provides computeFJ(R& f, R& J, const R& x) for value type R (see NewtonBB)
template<typename CFJ, class R, typename = void>
struct has_computeFJ_value_type : std::false_type {};
template<typename CFJ, class R>
struct has_computeFJ_value_type<CFJ, R, std::void_t<decltype(std::declval<CFJ&>().computeFJ(
   std::declval<R&>(), std::declval<R&>(), std::declval<const R&>()))>> : std::true_type {};

/// CFJ also takes the lanes that need a value: computeFJ(f, J, x, active)
/// (lets a pack CFJ evaluate expensive functions only for those lanes, e.g.
/// with exp_where; the other lanes' f and J are not used)
template<typename CFJ, class R, typename = void>
struct has_computeFJ_masked : std::false_type {};
template<typename CFJ, class R>
struct has_computeFJ_masked<CFJ, R, std::void_t<decltype(std::declval<CFJ&>().computeFJ(
   std::declval<R&>(), std::declval<R&>(), std::declval<const R&>(), std::declval<const mask_t<R>&>()))>> : std::true_type {};

/// The iteration NewtonBB uses inside the bracket.
///  - safeguarded (default): the classic safeguarded Newton (as in Numerical
///    Recipes' rtsafe): bisect when the Newton step leaves the bracket or
///    does not halve the step of two iterations ago.
///  - newtonFirst: take the Newton step whenever it stays strictly inside the
///    bracket, bisect otherwise. Less work per iteration (one lane reduction),
///    which matters most for packs. It drops the step-halving safeguard, so a
///    function whose Newton steps creep (e.g. near a multiple root) can need
///    more iterations; meant for smooth monotone functions.
enum class NewtonBBStep { safeguarded, newtonFirst };

// 1D Newton solver, with bounding/bisection checks
//
// Value type R (see SNLS_value_type.h): with R = double (the default) this
// solves one equation. With a pack type, R holds several independent
// equations (lanes) solved in lockstep: every lane runs exactly the
// one-equation iteration, a lane that has converged or failed keeps its x
// while the others continue, and the per-lane results are read with
// getStatus(l), getNFEvals(l) and getConverged(). For a pack the CFJ
// provides
//    mask_t<R> computeFJ( R& f, R& J, const R& x ) ;
// or, to be told which lanes need a value (the others' results are not
// used, so expensive functions can be evaluated for those lanes only),
//    mask_t<R> computeFJ( R& f, R& J, const R& x, const mask_t<R>& active ) ;
//

template< typename CFJ, class R = double, NewtonBBStep Step = NewtonBBStep::safeguarded >
class NewtonBB
{
public:
   // Note this is not perfect and might fail as seen in the notes for these helper functions
   // However, the compiler can help to identify some of these issues
   static_assert(!is_scalar_value<R>() || has_valid_computeFJ<CFJ>::value || has_valid_computeFJ_lamb<CFJ>::value, "The CFJ implementation in SNLSNewtonBB needs to implement bool computeFJ( double &f, double &J, double x ) or a lambda function with same types");

   using mask = mask_t<R>;
   /// number of equations solved together (1 for double)
   static constexpr int nLanes = lanes_of<R>();

   // constructor
   __snls_hdev__ NewtonBB( CFJ &cfj, bool unbounded) :
      _cfj(cfj),
      _unbounded(unbounded),
      _boundStepGrowthFactor(1.2),
      _boundOvershootFactor(1.2),
      _tol(1e-8),
      _maxIter(40),
      _outputLevel(0),
      _os(nullptr),
      _converged(no_lanes<R>())
      {
         _tolx = _tol * mulTolXDefault ;
         for (int l = 0; l < nLanes; ++l) { _fevals[l] = 0; _status[l] = unset; }
      }

   // destructor
   __snls_hdev__ SNLS_VT_INLINE ~NewtonBB() {
#ifdef __snls_host_only__
      if ( _outputLevel > 1 && _os != nullptr ) {
         *_os << "NewtonBB Function evaluations : " << _fevals[0] << std::endl;
      }
#endif
   }

   /**
    * This call is optional 
    */
   __snls_hdev__
   void
   setupSolver(int       maxIter,
               double    tolerance,
               double    mulTolX=mulTolXDefault,
               int       outputLevel=0 ) {
      _maxIter = maxIter ;
      _tol     = tolerance ;
      _tolx    = _tol * mulTolX;
      this->setOutputlevel( outputLevel ) ;
   }

   /// per-equation results; l is the lane (0 for double)
   __snls_hdev__
   SNLS_VT_INLINE
   int
   getNFEvals(int l = 0) const { return(_fevals[l]); }
   /// the status of lane l's last solve (lane 0 for double)
   __snls_hdev__ inline SNLSStatus_t getStatus(int l = 0) const { return(_status[l]); }
   /// the lanes that converged in the last solve (converged or convByBracket)
   __snls_hdev__ inline mask getConverged() const { return(_converged); }

   /// f and J at x, for the lanes in active (counted in getNFEvals)
   __snls_hdev__
   SNLS_VT_INLINE
   mask
   computeFJ(R& fh, R& Jh, const R& xh, const mask& active = all_lanes<R>()) {
      for (int l = 0; l < nLanes; ++l) { _fevals[l] += mask_lane(active, l) ? 1 : 0; }
      if constexpr(!is_scalar_value<R>() && has_computeFJ_masked<CFJ, R>::value) {
         return mask(_cfj.computeFJ(fh, Jh, xh, active));
      }
      else if constexpr(has_valid_computeFJ<CFJ>::value || (!is_scalar_value<R>() && has_computeFJ_value_type<CFJ, R>::value)) {
         return mask(_cfj.computeFJ(fh, Jh, xh));
      }
      else {
         return mask(_cfj(fh, Jh, xh));
      }
   }

   /** find bounds for zero of a function for which x does not have limits ;
    *
    * xl and xh need to be set as inputs, fl and fh do not
    *
    * on exit value of true, fl and fh are consistent with xl and xh
    *
    * For a pack: the lanes in m only (all by default); returns the lanes
    * that were bracketed.
    */
   __snls_hdev__
   SNLS_VT_INLINE
   mask
   doBoundA( R &xl,
             R &xh,
             R &fl,
             R &fh,
             const mask& m = all_lanes<R>() ) {

      {
         const mask swapBounds = m && (xl > xh);
         if (any(swapBounds)) {
            const R t = xl;
            set_where(swapBounds, xl, xh);
            set_where(swapBounds, xh, t);
         }
      }

      R delH = 0.2*fmax(xh-xl,fmax(fabs(xl), R(1.0))) ;
      R delL = delH ;

      mask found = no_lanes<R>();
      mask done = !m;
      R dxhi, dxli ;
      {
         R Jh ;
         const mask okh = computeFJ(fh, Jh, xh, m) ;
         done = done || !okh ;          // evaluation failure: not bracketed
         if ( all(done) ) {
            return found ;
         }
         R Jl ;
         const mask okl = computeFJ(fl, Jl, xl, !done) ;
         done = done || !okl ;
         if ( all(done) ) {
            return found ;
         }

         const mask br = !done && (fabs(fh) < _tol || fabs(fl) < _tol || fl*fh < 0.0) ;
         found = found || br ;
         done = done || br ;
         if ( all(done) ) {
            return found ;
         }
         dxhi = -Jh / select(done, R(1.0), fh);
         dxli = -Jl / select(done, R(1.0), fl);
      }

      mask newH = no_lanes<R>();
      R xhPrev = xh ;
      R xlPrev = xl ;
      //
      for ( int iBracket = 0; iBracket < _maxIter; ++iBracket ){

         const mask act = !done;
         // the ordering here biases the search toward exploring smaller x values
         //
         const mask early = mask(iBracket < 10);
         const mask mL = act && early && (dxli < 0.0);
         const mask mH = act && !mL && early && (dxhi > 0.0);
         // otherwise take turns
         const mask mT = act && !mL && !mH;
         const mask mTL = mT && newH;
         const mask mTH = mT && !newH;
         const mask moveL = mL || mTL;
         const mask moveH = mH || mTH;
         if (any(moveL)) {
            set_where(moveL, xlPrev, xl);
            set_where(mL,  xl, xl + fmax(-delL, _boundOvershootFactor / select(mL, dxli, R(-1.0))));
            set_where(mTL, xl, xl - delL);
         }
         if (any(moveH)) {
            set_where(moveH, xhPrev, xh);
            set_where(mH,  xh, xh + fmin( delH, _boundOvershootFactor / select(mH, dxhi, R(1.0))));
            set_where(mTH, xh, xh + delH);
         }
         newH = (newH && !moveL) || moveH;

         // evaluate at the bound each lane moved, then apply the same update to each side
         const R xEval = select(moveH, xh, xl);
         R fEval, JEval;
         const mask okEval = computeFJ(fEval, JEval, xEval, act);
#ifdef __snls_host_only__
         if constexpr (is_scalar_value<R>()) {
            if (this->_os) { *this->_os << "NewtonBB in bounding, have x, f, J : "
                            << xEval << " " <<  fEval << " "  << JEval << std::endl ; }
         }
#endif
         auto updateSide = [&](const mask& mv, R& func, R& x_val, R& x_prev, R& delta, R& delta_x, R& x_other, R& func_other) {
            // evaluation failure: try a smaller step (delta_x is as was before)
            const mask bad = mv && !okEval;
            if (any(bad)) {
               set_where(bad, x_val, x_prev);
               set_where(bad, delta, delta * 0.1);
#ifdef __snls_host_only__
               if constexpr (is_scalar_value<R>()) {
                  if (this->_os) { *this->_os << "NewtonBB trouble in bounding, cut delta back to = " << delta << std::endl ; }
               }
#endif
            }
            const mask good = mv && okEval;
            if (any(good)) {
               const R func_prev = func;
               set_where(good, func, fEval);
               const mask conv = good && (fabs(fEval) < this->_tol);
               const mask bracketed = good && !conv && (func_prev * fEval < 0.0);
               // bracketed
               set_where(bracketed, x_other, x_prev);
               set_where(bracketed, func_other, func_prev);
               const mask keepSearching = good && !conv && !bracketed;
               set_where(keepSearching, delta_x, -JEval / select(keepSearching, fEval, R(1.0)));
               set_where(keepSearching, delta, delta * this->_boundStepGrowthFactor);
               found = found || conv || bracketed;
               done = done || conv || bracketed;
            }
         };
         updateSide(moveH, fh, xh, xhPrev, delH, dxhi, xl, fl);
         updateSide(moveL, fl, xl, xlPrev, delL, dxli, xh, fh);
         if ( all(done) ) {
            return found ;
         }

      } // iBracket

      return found ;

   }

   __snls_hdev__ void   setOutputlevel( int    outputLevel ) {
      _outputLevel = outputLevel ;
      _os          = nullptr ;
      //
#ifdef __snls_host_only__
      // output is for one equation
      if ( _outputLevel > 0 && is_scalar_value<R>() ) {
         _os = &(std::cout) ;
      }
#endif
   }
      
   // x is an initial guess, must be in [xl,xh]
   //
   // For a pack the return value is converged if every lane converged,
   // otherwise the status of the first lane that did not (see getStatus(l)
   // and getConverged()).
   __snls_hdev__
   SNLS_VT_INLINE
   SNLSStatus_t 
   solve( R       &x,
          R        xl,
          R        xh
          ) {

      for (int l = 0; l < nLanes; ++l) { _status[l] = unset; }
      _converged = no_lanes<R>();
      solveLanes(x, xl, xh);
      return finishSolve();
   }

   /**
    * @brief solve() for a caller that already knows f at the bracket ends
    * (or only their signs), which saves the two evaluations there.
    *
    * fl and fh must be f(xl) and f(xh), or any values of the same sign and
    * at least the same magnitude (e.g. -1 and +1 times a large number when
    * only the signs are known; a lane whose f(xl) or f(xh) is zero should
    * pass the true zero). x, the initial guess, must be in [xl, xh].
    */
   __snls_hdev__
   SNLS_VT_INLINE
   SNLSStatus_t
   solve( R       &x,
          R        xl,
          R        xh,
          R        fl,
          R        fh
          ) {

      for (int l = 0; l < nLanes; ++l) { _status[l] = unset; }
      _converged = no_lanes<R>();
      solveLanes(x, xl, xh, &fl, &fh);
      return finishSolve();
   }

private:
   /// After solveLanes: _converged from the lanes' status; returns converged
   /// if every lane converged, else the status of the first lane that did not
   __snls_hdev__
   SNLS_VT_INLINE
   SNLSStatus_t finishSolve() {
      for (int l = 0; l < nLanes; ++l) {
         if (isConverged(_status[l])) { set_mask_lane(_converged, l, true); }
      }
      for (int l = 0; l < nLanes; ++l) {
         if (!isConverged(_status[l])) { return _status[l]; }
      }
      return _status[0];
   }

   /// newtonFirst iteration (see NewtonBBStep): x in [xl, xh] with
   /// f(xl) <= 0 <= f(xh), fun and J at x, act the lanes still iterating
   __snls_hdev__
   SNLS_VT_INLINE
   void
   iterateNewtonFirst( R &x, R &xl, R &xh, R &fun, R &J, mask act ) {
      mask conv = no_lanes<R>();
      for ( int j = 0; j < _maxIter; ++j ) {
         const R xn = x - fun / select(act, J, R(1.0));
         const R xb = xl + ( xh - xl ) / 2.0;
         // !(inside) also catches a NaN step
         const mask out = !( (xn > xl) && (xn < xh) );
         const R xnew = select(out, xb, xn);
         if ( j > 10 ) {
            const mask convBracket = act && (fabs(xnew - x) < _tolx);
            if ( any(convBracket) ) {
               setStatus(convBracket, convByBracket);
               act = act && !convBracket;
               if ( !any(act) ) { break; }
            }
         }
         set_where(act, x, xnew);
         const mask ok = computeFJ(fun, J, x, act);
         {
            const mask evalFailed = act && !ok;
            if ( any(evalFailed) ) {
               setStatus(evalFailed, evalFailure);
               act = act && ok;
            }
         }
         const mask convNow = act && (fabs(fun) < _tol);
         conv = conv || convNow;
         act = act && !convNow;
         if ( !any(act) ) { break; }
         const mask neg = act && (fun < 0.0);
         set_where(neg, xl, x);
         set_where(act && !neg, xh, x);
      }
      setStatus(conv, converged);
      setStatus(act, unConverged);
   }

   /// _status[l] = st for the lanes in m
   __snls_hdev__ inline void setStatus(const mask& m, SNLSStatus_t st) {
      for (int l = 0; l < nLanes; ++l) { if (mask_lane(m, l)) { _status[l] = st; } }
   }

   __snls_hdev__
   SNLS_VT_INLINE
   void
   solveLanes( R       &x,
               R        xl,
               R        xh,
               const R* const flIn = nullptr,
               const R* const fhIn = nullptr
               ) {

      mask act = all_lanes<R>();

      R fun, J ;
      {
         const mask ok = computeFJ(fun, J, x, act) ;
         const mask convNow = ok && (fabs(fun) < _tol);
         setStatus(!ok, initEvalFailure);
         setStatus(convNow, converged);
         act = ok && !convNow;
         if ( !any(act) ) {
            return ;
         }
      }
      
      R fl, fh ;
      if ( flIn ) {
         // the caller gave f at the bracket ends
         fl = *flIn;
         fh = *fhIn;
      }
      else {
         R tmpJ;
         {
            const mask ok = computeFJ(fl, tmpJ, xl, act) ;
            const mask bad = act && !ok;
            setStatus(bad, initEvalFailure);
            act = act && ok;
            const mask convNow = act && (fabs(fl) < _tol);
            if ( any(convNow) ) {
               set_where(convNow, x, xl);
               setStatus(convNow, converged);
               act = act && !convNow;
            }
            if ( !any(act) ) {
               return ;
            }
         }
         {
            const mask ok = computeFJ(fh, tmpJ, xh, act) ;
            const mask bad = act && !ok;
            setStatus(bad, initEvalFailure);
            act = act && ok;
            const mask convNow = act && (fabs(fh) < _tol);
            if ( any(convNow) ) {
               set_where(convNow, x, xh);
               setStatus(convNow, converged);
               act = act && !convNow;
            }
            if ( !any(act) ) {
               return ;
            }
         }
      }
   
      {
         const mask notBracketed = act && (fl * fh > 0.0);
         if ( any(notBracketed) ) {
            // root is not bracketed
            if ( _unbounded ) {
               const mask okb = doBoundA(xl, xh, fl, fh, notBracketed) ;
               const mask bracketFailed = notBracketed && !okb;
               setStatus(bracketFailed, bracketFailure);
               act = act && !bracketFailed;
            }
            else {
               setStatus(notBracketed, bracketFailure);
               act = act && !notBracketed;
            }
            if ( !any(act) ) {
               return ;
            }
         }
      }

      // make xl point at which fl=f(xl) < 0
      //
      {
         const mask swapBounds = act && (fl > 0.0);
         if ( any(swapBounds) ) {
            const R fTmp = fl;
            set_where(swapBounds, fl, fh);
            set_where(swapBounds, fh, fTmp);
            const R xTmp = xl;
            set_where(swapBounds, xl, xh);
            set_where(swapBounds, xh, xTmp);
         }
      }
   
      if constexpr (Step == NewtonBBStep::newtonFirst) {
         {
            const mask lo = act && (fun < 0.0) && (fun > fl);
            const mask hi = act && !lo && (fun > 0.0) && (fun < fh);
            set_where(lo, xl, x);
            set_where(hi, xh, x);
         }
         iterateNewtonFirst(x, xl, xh, fun, J, act);
         return ;
      }

      R dxold = fabs( xh - xl ) ;
      R dx = dxold ;

      {
         const mask lo = act && (fun < 0.0) && (fun > fl);
         const mask hi = act && !lo && (fun > 0.0) && (fun < fh);
         set_where(lo, xl, x);
         set_where(hi, xh, x);
      }

      //     main loop over a given number of iterations. checks whether
      //     extrapolated value using the gradient for newton iteration 
      //     is beyond the bounds and either uses the Newton estimate of
      //     bisection depending on outcome. convergence is checked on 
      //     the value of the function, closeness of variable to either
      //     limit and change of variable over an iteration.
      //
      for ( int j = 0; j < _maxIter; ++j ) {

         const mask bisect = act && ( ((x - xh) * J - fun) * ((x - xl) * J - fun) >= 0.0
                                   || fabs(2.0 * fun) > fabs(dxold * J) );
         const mask newtonStep = act && !bisect;
         set_where(act, dxold, dx);
         {
            // both candidate steps, then a per-lane choice: no branch on the
            // lanes' data (same values as taking one branch per lane)
            const R dxb = ( xh - xl) / 2.0;
            const R dxn = -fun / select(newtonStep, J, R(1.0));
            const R xb = xl + dxb;
            const R xn = x + dxn;
            set_where(bisect, dx, dxb);
            set_where(newtonStep, dx, dxn);
            set_where(bisect, x, xb);
            set_where(newtonStep, x, xn);
#ifdef __snls_host_only__
            if constexpr (is_scalar_value<R>()) {
               if (_os) {
                  if (bisect) { *_os << "NewtonBB doing bisection with dx : " << fabs(dx) << std::endl ; }
                  else { *_os << "NewtonBB trying newton step with dx : " << dx << std::endl ; }
               }
            }
#endif
         }
  
         {
            const mask convBracket = act && (fabs(dx) < _tolx);
            if ( (j > 10) && any(convBracket) ) {
               //
               // could additionally check (fabs(x) > _tolx) && (fabs(dx) / fabs(x) < _tol) for convergence
               // but that may in some cases be too sloppy
               //
#ifdef __snls_host_only__
               if constexpr (is_scalar_value<R>()) {
                  if ( _os != nullptr ) {
                     *_os << "converged by bracketing" << std::endl ;
                  }
               }
#endif
               setStatus(convBracket, convByBracket);
               act = act && !convBracket;
               if ( !any(act) ) {
                  return ;
               }
            }
         }

         const mask ok = computeFJ(fun, J, x, act) ;
#ifdef __snls_host_only__
         if constexpr (is_scalar_value<R>()) {
            if (_os) { *_os << "NewtonBB evaluation with f, J, x : " 
                            << fun << " " << J << " " << x << std::endl ; }
         }
#endif
         {
            const mask evalFailed = act && !ok;
            if ( any(evalFailed) ) {
               setStatus(evalFailed, evalFailure);
               act = act && ok;
               if ( !any(act) ) {
                  return ;
               }
            }
         }
  
         {
            const mask convNow = act && (fabs(fun) < _tol);
            if ( any(convNow) ) {
#ifdef __snls_host_only__
               if constexpr (is_scalar_value<R>()) {
                  if ( _os != nullptr ) {
                     *_os << "converged" << std::endl ;
                  }
               }
#endif
               setStatus(convNow, converged);
               act = act && !convNow;
               if ( !any(act) ) {
                  return ;
               }
            }
         }
  
         {
            const mask neg = act && (fun < 0.0);
            set_where(neg, xl, x);
            set_where(act && !neg, xh, x);
         }

      } // iteration, j

      setStatus(act, unConverged);
   }

public:
   CFJ     &_cfj ;
   bool    _unbounded;
   double  _boundStepGrowthFactor ;
   double  _boundOvershootFactor ;
   
private:
   double  _tol, _tolx ;
   int     _maxIter ;
   int     _fevals[nLanes] ;
   
   int   _outputLevel;
#ifdef __snls_host_only__
   std::ostream* _os ;
#else
   char* _os ; // do not use
#endif
   SNLSStatus_t _status[nLanes] ;
   mask         _converged ;

}; // class NewtonBB

} // namespace snls

#endif  // SNLS_NEWTONBB_H
