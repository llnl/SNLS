#pragma once
/**
 * @file SNLS_value_type.h
 * @brief Value-type layer: lets the same code run on one point (double) or
 * on a pack of points processed in lockstep (a SIMD vector type).
 *
 * Code templated on a value type R uses these instead of control flow on
 * per-point values:
 * - comparisons on R give a mask_t<R> (bool for double);
 * - select(m, a, b) picks a where m is set, b elsewhere;
 * - any(m) / all(m) reduce a mask (identity for bool).
 *
 * A per-point branch is written as
 *
 *     const auto m = (x > y);
 *     if (any(m)) { ... set_where(m, result, value); ... }
 *
 * For double this is exactly the original `if (x > y) { result = value; }`:
 * the same operations run, so the scalar code (CPU and GPU) is unchanged.
 * For a pack the branch runs when any lane needs it and only those lanes
 * take its results.
 *
 * Only double is defined here. A pack type is added by specializing
 * value_traits and mask_traits before the templates are instantiated with
 * it; SNLS_pack.h does this for snls::simd::pack<N>.
 */

#include "SNLS_gpu_portability.h"
#include <type_traits>
#include <math.h>

/// force-inline the small value-type helpers (on the host they otherwise
/// stay calls for SIMD types)
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#define SNLS_VT_INLINE __forceinline__
#elif defined(__GNUC__)
#define SNLS_VT_INLINE inline __attribute__((always_inline))
#elif defined(_MSC_VER)
#define SNLS_VT_INLINE __forceinline
#else
#define SNLS_VT_INLINE inline
#endif

namespace snls {

/// Per-value-type operations; the primary template is the scalar case.
template<class R>
struct value_traits {
   using mask = bool;
   /// index type for per-point integer data (pivot rows)
   using index = int;
   static constexpr int lanes = 1;
   /// a if m, else b
   __snls_hdev__ static inline R select(bool m, const R& a, const R& b) { return m ? a : b; }
   /// the value (the one lane)
   __snls_hdev__ static inline double get(const R& v, int) { return v; }
   /// set the value (the one lane) to x
   __snls_hdev__ static inline void set(R& v, int, double x) { v = x; }
   /// b[i] where i is a per-point index
   __snls_hdev__ static inline R gather(const R* const b, const index& i) { return b[i]; }
   /// exp/log/pow of the points in m (see exp_where below); one point: the plain call
   __snls_hdev__ static inline R exp_where(bool, const R& x) { return ::exp(x); }
   __snls_hdev__ static inline R log_where(bool, const R& x) { return ::log(x); }
   __snls_hdev__ static inline R pow_where(bool, const R& x, double y) { return ::pow(x, y); }
};

/// Per-mask-type operations; the primary template is bool.
template<class M>
struct mask_traits {
   /// true if any lane is set (for bool: the value)
   __snls_hdev__ static inline bool any(const M& m) { return m; }
   /// true if every lane is set (for bool: the value)
   __snls_hdev__ static inline bool all(const M& m) { return m; }
   /// the flag of the one lane
   __snls_hdev__ static inline bool get(const M& m, int) { return m; }
   /// set the flag of the one lane to x
   __snls_hdev__ static inline void set(M& m, int, bool x) { m = x; }
};

template<class R> using mask_t = typename value_traits<R>::mask;
template<class R> using index_t = typename value_traits<R>::index;
/// number of points in one value of type R
template<class R> constexpr int lanes_of() { return value_traits<R>::lanes; }
/// true for the plain scalar type (double): code that needs a double (I/O,
/// calls into double-only interfaces) tests this, not lanes_of<R>() == 1
/// (a one-lane type can still be a different type, e.g. a GPU warp lane)
template<class R> constexpr bool is_scalar_value() { return std::is_same<R, double>::value; }

template<class R>
__snls_hdev__ SNLS_VT_INLINE R select(const mask_t<R>& m, const R& a, const R& b) { return value_traits<R>::select(m, a, b); }
template<class M>
__snls_hdev__ SNLS_VT_INLINE bool any(const M& m) { return mask_traits<M>::any(m); }
template<class M>
__snls_hdev__ SNLS_VT_INLINE bool all(const M& m) { return mask_traits<M>::all(m); }
/// the type T itself, in a context where it is not deduced (std::type_identity_t in C++20)
template<class T> struct non_deduced { using type = T; };
/// dst = src where m is set. The value type comes from dst only, so src can
/// be an expression or a double constant without an R(...) around it. src
/// is taken by value: nvcc rejects binding a const reference to a host
/// namespace-scope constant (e.g. ecmech::zero) in device code.
template<class R>
__snls_hdev__ SNLS_VT_INLINE void set_where(const mask_t<R>& m, R& dst, const typename non_deduced<R>::type src) { dst = value_traits<R>::select(m, src, dst); }
/// exp(x), log(x), pow(x, y) for the points in m; the other points get an
/// unspecified finite value, which the caller must not use. Use inside an
/// `if (any(m))` branch instead of `exp(x)` or `log(select(m, x, 1.0))`: no
/// guard is needed for the points outside m, and a pack whose math runs one
/// lane at a time evaluates only the points that need it. For double this is
/// the plain call.
template<class R>
__snls_hdev__ SNLS_VT_INLINE R exp_where(const mask_t<R>& m, const R& x) { return value_traits<R>::exp_where(m, x); }
template<class R>
__snls_hdev__ SNLS_VT_INLINE R log_where(const mask_t<R>& m, const R& x) { return value_traits<R>::log_where(m, x); }
template<class R>
__snls_hdev__ SNLS_VT_INLINE R pow_where(const mask_t<R>& m, const R& x, double y) { return value_traits<R>::pow_where(m, x, y); }
/// a where m is set, b elsewhere, for masks
template<class M>
__snls_hdev__ SNLS_VT_INLINE M merge_mask(const M& m, const M& a, const M& b) { return (m && a) || (!m && b); }
/// a mask with every lane set (for double: true)
template<class R>
__snls_hdev__ SNLS_VT_INLINE mask_t<R> all_lanes() { const R z = 0.0; return z == z; }
/// a mask with no lane set
template<class R>
__snls_hdev__ SNLS_VT_INLINE mask_t<R> no_lanes() { const R z = 0.0; return z != z; }

/// lane l of v (as double), and setting it
template<class R>
__snls_hdev__ SNLS_VT_INLINE double lane(const R& v, int l) { return value_traits<R>::get(v, l); }
template<class R>
__snls_hdev__ SNLS_VT_INLINE void set_lane(R& v, int l, double x) { value_traits<R>::set(v, l, x); }
template<class M>
__snls_hdev__ SNLS_VT_INLINE bool mask_lane(const M& m, int l) { return mask_traits<M>::get(m, l); }
template<class M>
__snls_hdev__ SNLS_VT_INLINE void set_mask_lane(M& m, int l, bool x) { mask_traits<M>::set(m, l, x); }

} // namespace snls
