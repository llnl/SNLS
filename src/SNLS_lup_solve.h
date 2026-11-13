// -*-c++-*-
#ifndef __SNLS_LUP_SOLVE_H
#define __SNLS_LUP_SOLVE_H

#include <stdio.h>
#include <math.h>

#include "SNLS_gpu_portability.h"
#include "SNLS_port.h"
#include "SNLS_value_type.h"

//-----------------------------------------------------------------------------------------------
// SNLS_lup_solve
//
// This module was created to provide a simple, local solution for solving the stiffness
// matrices within SNLS. It was created to be used for both execution on host and device/gpu
// architectures and was incorporated into SNLS as a placeholder until a more robust solver 
// is available.
//
// -Brett Wayne-  3-Nov-2017
//-----------------------------------------------------------------------------------------------

// SNLS_LUP_Fix_Columns()
//
// One of the idiosyncrasies of the MS stiffness matrices is that one or more column may 
// contain all zeros (or functionally zeros). LUP will fail if the pivot is too small. 
// This routine will check and replace zero columns with 1.0 on the diagonal.
//-----------------------------------------------------------------------------------------------

template<int n> // size of the system (NxN)
__snls_hdev__ 
void SNLS_LUP_Fix_Columns
(
   double ** const a  ,  ///< source matrix (NxN)
   double          tol   ///< error tolerance for degeneracy test
)
{
   if (a && (n>0))
   {
      for(int i=0; (i<n); ++i)
      {
         double cmax = 0.0;
         for(int j=0; (j<n); ++j)
         {
            double absa=fabs(a[j][i]);
            cmax = ( (absa>cmax) ? absa : cmax );
         }

         if (cmax<tol)
         {
            for(int j=0; (j<n); ++j) { a[j][i]=0.0; }
            a[i][i]=1.0;
         }
      }
   }
}

// SNLS_LUP_Decompose()
//
// Performs an in-place, LU decomposition of a matrix.
//
// On exit, the source matrix is deomposed into two matrices :  L-E and U as 
// A=(L-E)+U such that P*A=L*U.  Each element of of the pivot vector contains the 
// column index where the permutation matrix has "1". The last element of the pivot 
// vector, P[N]=S+N, where S is the number of row exchanges needed for determinant 
// computation, det(P)=(-1)^S
//-----------------------------------------------------------------------------------------------

template<int n> // size of the system (NxN)
__snls_hdev__
int SNLS_LUP_Decompose
(
   double** const a  ,  ///< source matrix (NxN)
   int* const     p  ,  ///< pivot vector  (N+1)
   double         tol   ///< error tolerance for degeneracy test
)
{
   if (a && p && (n>0) )
   {
      for(int i=0; (i<=n); ++i) { p[i]=i; }       // initialize the pivot vector
   
      for(int i=0; (i< n); ++i)
      {
         // locate max of remaining rows to pivot...

         int   imax = i;
         double absa = 0.0;
         double maxa = 0.0;
   
         for(int k=i; (k<n); ++k)
            if((absa=fabs(a[k][i]))>maxa){ maxa=absa; imax=k; }

         // if the pivot row/value is less than the provided tolerance, give up.
         // We are essentially trying to avoid a division by zero with the pivot value.
   
         if (maxa<tol) 
         {
            printf("%s::%s() ln=%d - error - pivot value too small (pivot=%0.2le < max=%0.2le)\n", __FILE__, __func__, __LINE__, maxa, tol);
            return(-1);
         } 

         if (imax!=i)  // do we need to pivot?
         {
            { int    tmp=p[i]; p[i]=p[imax]; p[imax]=tmp; } // (swap pivot)
            { double *tmp=a[i]; a[i]=a[imax]; a[imax]=tmp; } // (swap rows )
   
            p[n]++; // update total pivot count (for determinant)
         }
   
         // one reciprocal of the pivot per column, multiplied into each row
         // (one FP64 division per column instead of one per row; same
         // arithmetic as SNLS_LUP_DecomposeDense)
         const double rdi = 1.0 / a[i][i];
         for(int j=(i+1); (j<n); ++j)
         {
            const double l = a[j][i] * rdi;
            a[j][i] = l;
   
            for(int k=(i+1); (k<n); ++k)
               a[j][k] -= l*a[i][k];
         }
      }
   }

   return(0);
}

// SNLS_LUP_Solve()
//
// Will solve the system Ax=b using a matrix that was decomposed using SNLS_LUP_Decompose().
// Inputs are the source decomposed matrix, pivot vector, and the right-hand-side (RHS)
// vector (b). The result is left in x.
//-----------------------------------------------------------------------------------------------

template<int n> // size of the system (NxN)
__snls_hdev__
int SNLS_LUP_Solve
(
         double** const a,  ///< source matrix      (NxN, LUP decomposed)
         int*     const p,  ///< pivot vector       (N, or N+1)
         double*  const x,  ///< computed solution  (N)
   const double*  const b   ///< rhs vector         (N)
)
{
   if (a && p && x && b && (n>0))
   {
      for(int i=0; (i<n); ++i)
      {
         x[i] = b[p[i]];

         for(int k=0; (k<i); ++k)
            x[i] -= a[i][k]*x[k];
      }

      for(int i=(n-1); (i>=0); i--)
      {
         for(int k=(i+1); (k<n); ++k)
            x[i] -= a[i][k]*x[k];

         x[i] = x[i] * (1.0 / a[i][i]);
      }
   }

   return(0); // make return code always-positive, so that can add them
}

// SNLS_LUP_Solve()
//
// Alternate version.  Given a source matrix, performs an LU decomposition on that matrix and
// solves the system.  The original matrix is modified.
//-----------------------------------------------------------------------------------------------

/**
 * @brief In-place LU factorization with partial pivoting of a dense,
 * row-major n x n matrix, without row-pointer arrays.
 *
 * Same algorithm and the same floating-point operations, in the same order,
 * as SNLS_LUP_Decompose(double**, ...) above, so the factors are bitwise
 * identical, but rows are swapped physically and the matrix is indexed
 * directly. All the LU versions in this file use one reciprocal of the pivot
 * per column (multiplied into the multipliers and the back substitution)
 * instead of a division per row. The row-pointer version keeps an array of
 * pointers on the stack and turns every element access into a pointer load
 * plus an indirect load.
 * On GPUs that keeps the matrix out of registers and makes the small
 * per-point Newton solves a significant part of a material kernel; the
 * direct-indexed version is noticeably faster there and no slower on CPUs.
 *
 * @param[in,out] a   n*n row-major matrix, overwritten by its LU factors
 *                    (rows in pivoted order)
 * @param[out]    p   pivot vector (n+1): p[i] is the original row now in
 *                    row i; p[n] counts the row swaps
 * @param[out]    rd  n reciprocals of the U diagonal, so the elimination
 *                    and the substitutions multiply instead of divide
 *                    (one FP64 division per column instead of one per
 *                    row; divisions are slow on CPUs and GPUs alike)
 * @param[in]     tol pivot tolerance
 * @return 0 on success, -1 if a pivot is smaller than tol. Unlike the
 *         row-pointer version this does not print; callers report it.
 */
template<int n, class R>
__snls_hdev__
inline
snls::mask_t<R> SNLS_LUP_DecomposeDenseV
(
   R*                    const a  ,
   snls::index_t<R>*     const p  ,
   R*                    const rd ,
   double                      tol
)
{
   using snls::select; using snls::any; using snls::all;
   using I = snls::index_t<R>;
   snls::mask_t<R> ok = snls::all_lanes<R>();
   for (int i = 0; i <= n; ++i) { p[i] = i; }
   for (int i = 0; i < n; ++i) {
      // pivot search: first row with the largest |a(k,i)|, k >= i
      I imax = i;
      R maxa = 0.0;
      for (int k = i; k < n; ++k) {
         const R absa = fabs(a[k * n + i]);
         const auto bigger = (absa > maxa);
         if constexpr (snls::lanes_of<R>() == 1) {
            if (snls::mask_lane(bigger, 0)) { maxa = absa; imax = k; }
         }
         else {
            maxa = select(bigger, absa, maxa);
            imax = select<I>(bigger, I(k), imax);
         }
      }
      ok = ok && !(maxa < tol);
      if (!any(ok)) {
         return ok;
      }
      // swap rows i and imax
      if constexpr (snls::lanes_of<R>() == 1) {
         // one point: swap with the pivot row directly (a masked loop over
         // the candidate rows, as below, costs a GPU kernel ~600 bytes of
         // stack frame)
         if (imax != i) {
            for (int c = 0; c < n; ++c) {
               const R tmp = a[i * n + c];
               a[i * n + c] = a[imax * n + c];
               a[imax * n + c] = tmp;
            }
            const I tmp = p[i]; p[i] = p[imax]; p[imax] = tmp;
            p[n]++;
         }
      }
      else {
         // a pack: each point has its own pivot row
         for (int k = i + 1; k < n; ++k) {
            const auto sw = (imax == k);
            if (any(sw)) {
               for (int c = 0; c < n; ++c) {
                  const R ti = a[i * n + c];
                  const R tk = a[k * n + c];
                  a[i * n + c] = select(sw, tk, ti);
                  a[k * n + c] = select(sw, ti, tk);
               }
               const I pi = p[i];
               const I pk = p[k];
               p[i] = select<I>(sw, pk, pi);
               p[k] = select<I>(sw, pi, pk);
               p[n] = p[n] + select<I>(sw, I(1), I(0));
            }
         }
      }
      rd[i] = 1.0 / select(ok, a[i * n + i], R(1.0));
      for (int j = i + 1; j < n; ++j) {
         const R l = a[j * n + i] * rd[i];
         a[j * n + i] = l;
         for (int k = i + 1; k < n; ++k) {
            a[j * n + k] -= l * a[i * n + k];
         }
      }
   }
   return ok;
}

/// SNLS_LUP_DecomposeDenseV for one point (double); 0 on success, -1 if a
/// pivot is smaller than tol.
template<int n>
__snls_hdev__
inline
int SNLS_LUP_DecomposeDense
(
   double* const a  ,
   int*    const p  ,
   double* const rd ,
   double        tol
)
{
   return ::SNLS_LUP_DecomposeDenseV<n>(a, p, rd, tol) ? 0 : -1;
}

/**
 * @brief Forward/back substitution with factors from SNLS_LUP_DecomposeDense
 * (a, p and the diagonal reciprocals rd). Bitwise identical to
 * SNLS_LUP_Solve(double**, ...) above. b must not alias x.
 */
template<int n, class R>
__snls_hdev__
inline
void SNLS_LUP_SubstituteDense
(
   const R*                const a,
   const snls::index_t<R>* const p,
   const R*                const rd,
         R*                const x,
   const R*                const b
)
{
   for (int i = 0; i < n; ++i) {
      R s = snls::value_traits<R>::gather(b, p[i]);
      for (int k = 0; k < i; ++k) { s -= a[i * n + k] * x[k]; }
      x[i] = s;
   }
   for (int i = n - 1; i >= 0; i--) {
      R s = x[i];
      for (int k = i + 1; k < n; ++k) { s -= a[i * n + k] * x[k]; }
      x[i] = s * rd[i];
   }
}

/// Solves a x = b (a dense, row-major, overwritten); the points whose
/// pivots were all >= tol.
template<int n, class R>
__snls_hdev__
inline
snls::mask_t<R> SNLS_LUP_SolveV
(
         R* const a  ,
         R* const x  ,
   const R* const b  ,
         double   tol=1e-50
)
{
   snls::index_t<R> piv[n+1];
   R rd[n];
   const snls::mask_t<R> ok = ::SNLS_LUP_DecomposeDenseV<n>(a, piv, rd, tol);
   if (snls::any(ok)) { ::SNLS_LUP_SubstituteDense<n>(a, piv, rd, x, b); }
   return ok;
}

template<int n> // size of the system (NxN)
__snls_hdev__ 
int SNLS_LUP_Solve 
(
         double* const a  ,        ///< NxN source matrix, dense, row-major, modified on output
         double* const x  ,        ///< computed solution vector  (N)
   const double* const b  ,        ///< rhs vector                (N)
         double        tol=1e-50   ///< error tolerance for degeneracy test
)
{
   // Dense (row-pointer-free) path; see SNLS_LUP_DecomposeDense.
   int err = 0;
   if (x && b && (n>0))
   {
      err = ::SNLS_LUP_SolveV<n>(a, x, b, tol) ? 0 : -1;
   }
   return(err);
}

// multi-right-hand-side version of SNLS_LUP_SolveX
// NOTES :
//	() xb is stored with entries in a given RHS indexing fastest
// 	() on entry xb is rhs vectors, on exit it is solutions
template<int n, class R> // size of the system (NxN)
__snls_hdev__ 
snls::mask_t<R> SNLS_LUP_SolveXV
(
   R* const a    ,     ///< NxN source matrix, dense, row-major, modified on output
   R* const xb   ,     ///< rhs and solution vectors  (nRHS x N)
   int      nRHS ,
   double   tol=1e-50  ///< error tolerance for degeneracy test
)
{
   R                wrk[n  ];   // local workspace
   snls::index_t<R> piv[n+1];   // local pivot vector
   R                rd [n  ];   // reciprocals of the U diagonal
   const snls::mask_t<R> ok = ::SNLS_LUP_DecomposeDenseV<n>(a, piv, rd, tol);
   if (snls::any(ok)) {
      for (int iRHS=0; iRHS<nRHS; ++iRHS) {
         R* xThis = &(xb[iRHS*n]);
         for (int iX=0; iX<n; ++iX) {
            wrk[iX] = xThis[iX];
         }
         ::SNLS_LUP_SubstituteDense<n>(a, piv, rd, xThis, wrk);
      }
   }
   return ok;
}

template<int n> // size of the system (NxN)
__snls_hdev__ SNLS_TRIAL_FN_4
int SNLS_LUP_SolveX
(
   double* const a    ,     ///< NxN source matrix, dense, row-major, modified on output
   double* const xb   ,     ///< rhs and solution vectors  (nRHS x N)
   int           nRHS ,
   double        tol=1e-50  ///< error tolerance for degeneracy test
)
{
   // Dense (row-pointer-free) path; see SNLS_LUP_DecomposeDense.
   int err = 0;
   if (xb && (n>0))
   {
      err = ::SNLS_LUP_SolveXV<n>(a, xb, nRHS, tol) ? 0 : -1;
   }
   return(err);
}

// SNLS_LUP_Invert()
//
// Will compute the inverse of a matrix that was decomposed using SNLS_LUP_Decompose().
// Inputs are the source decomposed matrix and pivot vector. Note that only the 
// first N elements of the pivot vector are used. Also note that the source 
// and destination matrices must be different.
//-----------------------------------------------------------------------------------------------

template<int n> // size of the system (NxN)
__snls_hdev__
void SNLS_LUP_Invert
(
   double** const ai,   ///< inverse matrix     (NxN, result)
   double** const a ,   ///< source matrix      (NxN, LUP decomposed)
   int*     const p     ///< pivot vector       (N)
)
{
   if (ai && a && (ai!=a) && p && (n>0))
   {
      for(int j=0; (j<n); ++j)
      {
         for(int i=0; (i<n); ++i)
         {
            ai[i][j] = ( (p[i]==j) ? 1.0 : 0.0 );

            for(int k=0; (k<i); ++k)
               ai[i][j] -= a[i][k]*ai[k][j];
         }

         for(int i=(n-1); (i>=0); i--)
         {
            for(int k=(i+1); (k<n); ++k)
               ai[i][j] -= a[i][k]*ai[k][j];

            ai[i][j] = ai[i][j]/a[i][i];
         }
      }
   }
}

// SNLS_LUP_Determinant()
//
// Will return the determinant of a matrix that was decomposed using SNLS_LUP_Decompose().
// Inputs are the decomposed matrix and pivot vector.  Note that the pivot vector is of 
// length N+1 (not N) where the final entry of the pivot vector contains the number of 
// row exchanges that occurred in the decomposition.
// 
// (note that this routine is mainly provided for debugging the LUP solver).
//-----------------------------------------------------------------------------------------------

template<int n> // size of the system (NxN)
__snls_hdev__
double SNLS_LUP_Determinant
(
   double** const a,  ///< source matrix      (NxN, LUP decomposed)
   int*     const p   ///< pivot vector       (N+1)
)
{
   double det=0.0;

   if (a && p && (n>0))
   {
      det = a[0][0];

      for(int i=1; (i<n); ++i)
         det *= a[i][i];

      det = ( ((p[n]-n)%2==0) ? det : -det );
   }

   return(det);
}

#endif  // __SNLS_LUP_SOLVE_H
