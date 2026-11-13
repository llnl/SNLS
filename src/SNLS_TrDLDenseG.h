// -*-c++-*-

#ifndef SNLS_TRDLDG_H
#define SNLS_TRDLDG_H

#include "SNLS_base.h"
#include "SNLS_value_type.h"
#include "SNLS_linalg.h"
#include "SNLS_lup_solve.h"
#include "SNLS_TrDelta.h"
#include "SNLS_kernels.h"

#if defined(SNLS_RAJA_PORT_SUITE) || defined(SNLS_RAJA_ONLY)
#include "RAJA/RAJA.hpp"
#include "SNLS_device_forall.h"
#endif

#include <stdlib.h>
#include <iostream>
#ifdef __snls_host_only__
#include <string>
#include <sstream>
#include <iomanip>
#endif

#ifndef SNLS_USE_LAPACK
#define SNLS_USE_LAPACK 0
#endif

#if HAVE_LAPACK && SNLS_USE_LAPACK

extern "C" {
   int DGETRF(const int* m, const int* n, double* A, const int* lda, int* ipiv, int* info);
   int DGETRS(const char* trans, const int* n, const int* nrhs, const double* const A, const int* lda,
              const int* const ipiv, double* b, const int* ldb, int* info);
}
#endif

//////////////////////////////////////////////////////////////////////

namespace snls {

// trust region type solver, dogleg approximation
// for dense general Jacobian matrix
//
// CRJ should :
// 	have member function
// 		     __snls_hdev__ bool computeRJ( double* const r, double* const J, const double* const x ) ;
// 		computeRJ function returns true for successful evaluation
// 		TODO ... J becomes a RAJA::View ?
//	have trait nDimSys
//
// Value type R (see SNLS_value_type.h): with R = double (the default) this
// is the solver for one system. With a pack type, R holds several
// independent systems (lanes) solved in lockstep: every lane runs exactly
// the iteration of the one-system solver, a lane that has converged or
// failed keeps its state while the others continue, and the solve ends
// when no lane is still iterating. The CRJ then provides
//    computeRJ( R* const r, R* const J, const R* const x ) ;
// returning mask_t<R> (the lanes whose evaluation succeeded) or bool (applied
// to every lane).
// and the per-lane results are read with the lane arguments of the getters.
//
// TODO ...*** specialize to N=1 case, and N=2 also?
//
template< typename CRJ, int nDimSys = CRJ::nDimSys, class R = double >
class SNLSTrDlDenseG 
{
   public:
      static_assert(!is_scalar_value<R>() || has_valid_computeRJ<CRJ>::value || has_valid_computeRJ_lambda<CRJ>::value, "The CRJ implementation in SNLSTrDlDenseG needs to implement bool computeRJ( double* const r, double* const J, const double* const x ) or be a lambda function that takes in the same arguments");
      // static_assert(has_ndim<CRJ>::value, "The CRJ Implementation must define the const int 'nDimSys' to represent the number of dimensions");

      using mask = mask_t<R>;
      /// number of systems solved together (1 for double)
      static constexpr int nLanes = lanes_of<R>();

   public:
   // constructor
   __snls_hdev__ SNLSTrDlDenseG(CRJ &crj) :
               _crj(crj),
               _delta(1e8), _res(1e20),
               _deltaControl(nullptr),
               _outputLevel(0),
               _rhoLast(0.0),
               _os(nullptr),
               _converged(no_lanes<R>())
               {
                  for (int l = 0; l < nLanes; ++l) {
                     _fevals[l] = 0; _nIters[l] = 0; _nJFact[l] = 0; _status[l] = unConverged;
                  }
               }
   // destructor
   __snls_hdev__ ~SNLSTrDlDenseG() {
#ifdef __snls_host_only__
      if ( _outputLevel > 1 && _os != nullptr ) {
         *_os << "Function and Jacobian factorizations: " << _fevals[0] << " " << _nJFact[0] << std::endl;
      }
#endif
   }

   public:
      CRJ &_crj ;
      static constexpr int _nDim = nDimSys;

      /// The per-system results; l is the lane (0 for double).
      __snls_hdev__ int     getNDim   () const { return(_nDim   ); }
      __snls_hdev__ int     getNFEvals(int l = 0) const { return(_fevals[l] ); }
      __snls_hdev__ int     getNJEvals(int l = 0) const { return(_fevals[l] ); }
      __snls_hdev__ R       getRhoLast() const { return(_rhoLast); }
      __snls_hdev__ R       getDelta  () const { return(_delta  ); }
      __snls_hdev__ R       getRes    () const { return(_res    ); }
      __snls_hdev__ int     getNIters (int l = 0) const { return(_nIters[l] ); }
      __snls_hdev__ SNLSStatus_t getStatus (int l = 0) const { return(_status[l] ); }
      /// the lanes that converged in the last solve (for double: converged)
      __snls_hdev__ mask    getConverged() const { return(_converged ); }

      // setX can be used to set the initial guess
      __snls_hdev__ inline void setX( const R* const x ) {
         for (int iX = 0; iX < _nDim; ++iX) {
            _x[iX] = x[iX] ;
         }
      }
   
      __snls_hdev__ inline void getX( R* const x ) const {
         for (int iX = 0; iX < _nDim; ++iX) {
            x[iX] = _x[iX] ;
         }
      } 

      /**
       * Must call setupSolver before calling solve
       */
      __snls_hdev__ void   setupSolver(int              maxIter,
                                       double           tolerance,
                                       TrDeltaControl * deltaControl,
                                       int              outputLevel=0 ) {
   
         for (int l = 0; l < nLanes; ++l) { _status[l] = unConverged ; _fevals[l] = 0 ; }

         _maxIter = maxIter ;
         _tolerance = tolerance ;

         _deltaControl = deltaControl ;

         this->setOutputlevel( outputLevel ) ;

      }

      __snls_hdev__ void   setOutputlevel( int    outputLevel ) {
         _outputLevel = outputLevel ;
         _os          = nullptr ;
         //
#ifdef __snls_host_only__
         // output is for one system
         if ( _outputLevel > 0 && is_scalar_value<R>() ) {
            _os = &(std::cout) ;
         }
#endif
      }

      // solve returns status
      //
      // on exit, _res is consistent with _x
      //
      // For a pack the return value is converged if every lane converged,
      // otherwise the status of the first lane that did not (see
      // getStatus(l) and getConverged()).
      __snls_hdev__ SNLSStatus_t solve() {
         solve(all_lanes<R>());
         for (int l = 0; l < nLanes; ++l) {
            if (_status[l] != converged) { return _status[l]; }
         }
         return converged;
      }

      /**
       * @brief Solve the lanes in active only; the other lanes' _x and
       * results are left alone. Returns the lanes that converged.
       */
      __snls_hdev__ mask solve(const mask& active0) {

         if ( _deltaControl == nullptr ) {
            SNLS_FAIL("solve", "_deltaControl not set") ;
         }

         mask active = active0;
         // the trust-region state as locals, written back at the exits: as
         // members (the solver object lives in local memory on GPUs, since the
         // problem reads _x through a pointer) every iteration loaded and stored
         // them, and the GPU kernels spilled more
         R delta = _delta, res = _res, rhoLast = _rhoLast;
         _converged = no_lanes<R>();
         for (int l = 0; l < nLanes; ++l) {
            if (mask_lane(active, l)) { _status[l] = unConverged ; _fevals[l] = 0 ; _nJFact[l] = 0 ; _nIters[l] = 0 ; }
         }

         set_where(active, delta, R(_deltaControl->getDeltaInit())) ;
#ifdef __snls_host_only__
         if constexpr (is_scalar_value<R>()) {
            if (_os) { *_os << "initial delta = " << delta << std::endl ; }
         }
#endif

         R residual[_nDim], Jacobian[_nXnDim] ;
         //
         {
            const mask rjSuccess = this->computeRJ(residual, Jacobian, active) ; // at _x
            const mask initFail = active && !rjSuccess;
            if (any(initFail)) {
               setStatus(initFail, initEvalFailure);
               active = active && rjSuccess;
               if (!any(active)) {
                  _delta = delta;
                  _res = res;
                  _rhoLast = rhoLast;
                  return _converged;
               }
            }
         }
         set_where(active, res, snls::linalg::norm<_nDim>(residual));
         R res_0 = res ;
#ifdef __snls_host_only__
         if constexpr (is_scalar_value<R>()) {
            if (_os) { *_os << "res = " << res << std::endl ; }
         }
#endif

         mask reject_prev = no_lanes<R>() ;
         //
         // data for sorting out the step
         R nrStep[_nDim];
         R grad[_nDim];
         R delx[_nDim];
         R Jg_2 = 0.0;
         // lanes of a pack skip work they do not need, so these must hold numbers
         for (int iX = 0; iX < _nDim; ++iX) { nrStep[iX] = 0.0; grad[iX] = 0.0; delx[iX] = 0.0; }

         //
         for (int iter = 0; iter < _maxIter; ++iter) {
            //
            for (int l = 0; l < nLanes; ++l) { _nIters[l] += mask_lane(active, l) ? 1 : 0; }

            // This is done outside this step so that these operations can be done with varying solve
            // techniques such as LU/QR or etc...
            const mask fresh = active && !reject_prev;
            if (any(fresh)) {
               // So the LU solve does things in-place which causes issues when calculating the grad term...
               // So, we need to pull this out and perform this operation first
               // one system: fresh is true here, so the results go straight
               // into grad and nrStep (temporaries cost GPU stack); a pack
               // keeps the old values in the lanes that are not fresh
               constexpr bool single_system = is_scalar_value<R>();
               R gTmp[single_system ? 1 : _nDim], newtonTmp[single_system ? 1 : _nDim];
               R* const g = single_system ? grad : gTmp;
               R* const newton = single_system ? nrStep : newtonTmp;
               snls::linalg::matTVecMult<_nDim, _nDim>(Jacobian, residual, g);
               {
                  R ntemp[_nDim] ;
                  snls::linalg::matVecMult<_nDim, _nDim>(Jacobian, g, ntemp);
                  set_where(fresh, Jg_2, snls::linalg::dotProd<_nDim>(ntemp, ntemp));
               }
               const mask sol_stat = this->computeNewtonStep( Jacobian, residual, newton, fresh );
               if constexpr (!single_system) {
                  for (int iX = 0; iX < _nDim; ++iX) {
                     set_where(fresh, grad[iX], g[iX]);
                     set_where(fresh, nrStep[iX], newton[iX]);
                  }
               }
               const mask lsFail = fresh && !sol_stat;
               if (any(lsFail)) {
                  setStatus(lsFail, SNLSStatus_t::linearSolveFailure);
                  active = active && !lsFail;
                  if (!any(active)) { break; }
               }

            }
            //
            R pred_resid = 0.0;
            mask use_nr = no_lanes<R>();

            // If the step was rejected nrStep will be the same value as previously, and so we can just recalculate nr_norm here.
            const R nr_norm = snls::linalg::norm<_nDim>(nrStep);

            // computes the updated delta x, predicated residual error, and whether or not NR method was used.
            snls::doglegV<_nDim, R>(active, delta, res_0, nr_norm, Jg_2, grad, nrStep,
                                    delx, _x, pred_resid, use_nr, _os);
            reject_prev = no_lanes<R>();

            //
            {
               const mask rjSuccess = this->computeRJ(residual, Jacobian, active) ; // at _x
               mask conv = no_lanes<R>(), fail = no_lanes<R>();
               snls::updateDeltaV<_nDim, /*IdenticalRetry=*/true, R>(active, _deltaControl, residual, res_0, pred_resid, nr_norm, _tolerance, use_nr, rjSuccess,
                                                  delta, res, rhoLast, reject_prev, conv, fail, _os);
               if (any(conv || fail)) {
                  setStatus(fail, SNLSStatus_t::deltaFailure);
                  setStatus(conv, SNLSStatus_t::converged);
                  _converged = _converged || conv;
                  active = active && !conv && !fail;
                  if (!any(active)) { break; }
               }
            }

            reject_prev = active && reject_prev;
            if ( any(reject_prev) ) {
#ifdef __snls_host_only__
               if ( _os != nullptr ) {
                  *_os << "rejecting solution" << std::endl ;
               }
#endif
               set_where(reject_prev, res, res_0) ;
               this->reject( delx, reject_prev ) ;
            }
            //
            set_where(active, res_0, res);

         } // iter < _maxIter

         _delta = delta;
         _res = res;
         _rhoLast = rhoLast;
         return _converged ;

      }

      // convenience wrapper, for the current _x
      __snls_hdev__ inline mask computeRJ(R* const r,
                                          R* const J,
                                          const mask& active = all_lanes<R>()) {
         
         for (int l = 0; l < nLanes; ++l) { _fevals[l] += mask_lane(active, l) ? 1 : 0; }
         mask retval;
         if constexpr(!is_scalar_value<R>() || has_valid_computeRJ<CRJ>::value) {
            retval = mask(this->_crj.computeRJ(r, J, _x));
         } else {
            retval = this->_crj(r, J, _x);
         }
         
#ifdef SNLS_DEBUG
#ifdef __snls_host_only__
         if constexpr (is_scalar_value<R>()) {
         if ( _outputLevel > 2 && _os != nullptr ) {
            // do finite differencing
            // assume system is scaled such that perturbation size can be standard

            double r_base[_nDim]; 
            for ( int jX = 0; jX < _nDim ; ++jX ) {
               r_base[jX] = r[jX] ;
            }
            
            const double pert_val     = 1.0e-7 ;
            const double pert_val_inv = 1.0/pert_val ;
            
            double J_FD[_nXnDim] ;
            
            for ( int iX = 0; iX < _nDim ; ++iX ) {
               double r_pert[_nDim];
               double x_pert[_nDim];
               for ( int jX = 0; jX < _nDim ; ++jX ) {
                  x_pert[jX] = _x[jX] ;
               }
               x_pert[iX] = x_pert[iX] + pert_val ;
               bool retvalThis;
               if constexpr(has_valid_computeRJ<CRJ>::value) {
                  retvalThis = this->_crj.computeRJ(r_pert, nullptr, x_pert);
               } else {
                  retvalThis = this->_crj(r_pert, nullptr, x_pert);
               }
               if ( !retvalThis ) {
                  SNLS_FAIL(__func__, "Problem while finite-differencing");
               }
               for ( int iR = 0; iR < _nDim ; iR++ ) {
                  J_FD[SNLS_NN_INDX(iR,iX,_nDim)] = pert_val_inv * ( r_pert[iR] - r_base[iR] ) ;
               }
            }
            
            *_os << "J_an = " << std::endl ; snls::linalg::printMat<_nDim>( J,    *_os ) ;
            *_os << "J_fd = " << std::endl ; snls::linalg::printMat<_nDim>( J_FD, *_os ) ;

            // put things back the way they were ;
            if constexpr(has_valid_computeRJ<CRJ>::value) {
               retval = this->_crj.computeRJ(r, J, _x);
            } else {
               retval = this->_crj(r, J, _x);
            }
            
         } // _os != nullptr
         }
#endif
#endif         
         return retval ;
         
      }
      
   private :

      /// _status[l] = st for the lanes in m
      __snls_hdev__ inline void setStatus(const mask& m, SNLSStatus_t st) {
         for (int l = 0; l < nLanes; ++l) { if (mask_lane(m, l)) { _status[l] = st; } }
      }

      // newton = -J^{-1} r for the lanes in m; returns the lanes that succeeded
      __snls_hdev__ inline mask  computeNewtonStep (R* const       J,
                                                    const R* const r,
                                                    R* const       newton,
                                                    const mask&    m ) {

         for (int l = 0; l < nLanes; ++l) { _nJFact[l] += mask_lane(m, l) ? 1 : 0; }

#if HAVE_LAPACK && SNLS_USE_LAPACK && defined(__snls_host_only__)
         if constexpr (is_scalar_value<R>()) {
// This version of the Newton solver uses the LAPACK solver DGETRF() and DGETRS()
//
// Note that we can replace this with a custom function if there are performance
// specializations (say for a known fixed system size)

         // row-major storage
         const char trans = 'T';

         // LAPack is probably not the most efficient for the system sizes of interest ;
         // even simple linpack dgefa and dgesl would probably be better ;
         // but for now, just go with it

         int info=0;
         int ipiv[_nDim] ;
         DGETRF(&_nDim, &_nDim, J, &_nDim, ipiv, &info) ;

         if ( info != 0 ) {
            SNLS_WARN(__func__, "info non-zero from dgetrf");
            return false;
         }

         // std::copy( r, r + _nDim, newton );
         for (int iX = 0; iX < _nDim; ++iX) {
            newton[iX] = - r[iX] ;
         }

         int nRHS=1; info=0;
         DGETRS(&trans, &_nDim, &nRHS, J, &_nDim, ipiv, newton, &_nDim, &info);

         if ( info != 0 ) {
            SNLS_WARN(__func__, "info non-zero from lapack::dgetrs()");
            return false;
         }
         return true;
         }
#endif
// HAVE_LAPACK && SNLS_USE_LAPACK && defined(__snls_host_only__)

         {
            const int n = _nDim;

            const mask ok = ::SNLS_LUP_SolveV<n>(J, newton, r);
            if constexpr (is_scalar_value<R>()) {
               if (!ok) {
                  SNLS_WARN(__func__," fail return from LUP_Solve()");
                  return false;
               }
            }
            //
            for (int i=0; (i<n); ++i) { newton[i] = -newton[i]; }
            return ok;
         }
      }

      // undo the step delX for the lanes in m
      __snls_hdev__ inline void  reject(const R* const delX, const mask& m ) {
         for (int iX = 0; iX < _nDim; ++iX) {
            set_where(m, _x[iX], R(_x[iX] - delX[iX])) ;
         }
      }

   public:
      R _x[_nDim] ;

   protected:
      static constexpr int _nXnDim = _nDim * _nDim ;

      int _fevals[nLanes], _nIters[nLanes], _nJFact[nLanes] ;
      R _delta, _res ;

   private:
      TrDeltaControl* _deltaControl ;

      int   _maxIter    ;
      double _tolerance  ;
      int   _outputLevel;

      // _rhoLast is not really needed -- but is kept for debug and testing purposes
      R _rhoLast ;

#ifdef __snls_host_only__
      std::ostream* _os ;
#else
      char* _os ; // do not use
#endif

      SNLSStatus_t  _status[nLanes] ;
      mask          _converged ;
};

} // namespace snls

#endif  // SNLS_TRDLDG_H
