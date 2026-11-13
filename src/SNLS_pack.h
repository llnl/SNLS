#pragma once
/**
 * @file SNLS_pack.h
 * @brief snls::simd::pack<N>: N doubles processed in lockstep, the CPU SIMD
 * value type for code written on the value-type layer (SNLS_value_type.h).
 *
 * Portable by construction: standard C++17, a plain `double v[N]` and
 * element-wise loops with a compile-time trip count. No vector extensions,
 * no intrinsics, no OpenMP. Compilers vectorize the loops on their own
 * (SLP / loop vectorizer) once the operators are inlined; SNLS_VT_INLINE is
 * the only compiler-specific hint and it expands to plain `inline` where the
 * compiler has no force-inline attribute.
 *
 * Masks hold one 64-bit integer per lane (0 or ~0), the same width as a
 * double lane: comparisons then map to one vector compare, select to one
 * blend and any/all to one mask reduction. (A bool per lane costs a widen
 * and a narrow around every blend: 5-15% slower with gcc and clang, S5.)
 *
 * Math functions are the global-namespace C functions (::exp, ::pow, ...)
 * called lane by lane, as in the rest of SNLS/ExaCMech (not std::, which
 * some GPU compilers do not provide in device code). Whether they
 * vectorize is left to the compiler's vector math library, enabled by build
 * flags only (clang: -fveclib=libmvec / -fveclib=SLEEF / -fveclib=ArmPL /
 * -fveclib=Darwin_libsystem_m with -fno-math-errno; gcc: glibc's libmvec,
 * which gcc only uses under -ffast-math; icx: SVML). Without such a flag the
 * calls run one lane at a time and everything else still vectorizes.
 *
 * Host-only in practice: GPU code uses double (one point per thread). The
 * type is still __snls_hdev__ so that nvcc/hipcc device passes, which parse
 * host functions, accept code instantiated with it.
 */

#include <cmath>
#include <cstdint>
#include <cstring>
#include "SNLS_config.h"
#include "SNLS_value_type.h"


/// SNLS_PACK_LANES precedes every loop over the lanes of a pack. For gcc it
/// is `#pragma GCC unroll 1`: gcc's early complete unroller (-O3) otherwise
/// flattens these short loops before vectorization, so that a loop over an
/// array of packs (a matrix-vector product, say) becomes the innermost loop and
/// gcc's loop vectorizer vectorizes across the packs instead of within them
/// (interleaved loads and stores, many permutes). Kept as loops, each lane loop
/// is vectorized on its own into one vector operation. Empty for all other
/// compilers, and in device passes. Also empty under nvcc: its front end
/// defines __GNUC__ but does not recognize the pragma (warning 1675), so a
/// CUDA build's host code does not get this fix.
#if defined(__GNUC__) && !defined(__clang__) && !defined(__INTEL_COMPILER) && !defined(__NVCOMPILER) && \
    !defined(__NVCC__) && !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#define SNLS_PACK_LANES _Pragma("GCC unroll 1")
#else
#define SNLS_PACK_LANES
#endif

namespace snls {
namespace simd {

/// lanes of a full-width double pack, from the ISA macros the compiler
/// defines (all of gcc, clang, icx, MSVC and CCE define __AVX__ etc. or
/// the ARM equivalents when the ISA is enabled); 2 otherwise
constexpr int pack_native_lanes()
{
#if defined(__AVX512F__)
   return 8;
#elif defined(__AVX__)
   return 4;
#else
   return 2; // SSE2, NEON, or unknown
#endif
}

using mask_lane_t = std::int64_t;  // 0 or -1 (all bits set), as wide as a double
#define SNLS_MASK_TRUE std::int64_t(-1)
#define SNLS_MASK_FALSE std::int64_t(0)

/// alignment of a pack: its full size for 2/4/8 lanes, so a pack maps to one
/// vector register and loads/stores of it are aligned. Packs are meant for
/// automatic storage (locals, members of local objects). The compiler emits
/// aligned vector moves for them, so a heap array of packs must come from
/// C++17 new / std::vector (which honor the alignment) or from an allocator
/// that guarantees it (umpire pools default to 16 bytes; use
/// umpire::strategy::AlignedAllocator).
template<int N> constexpr std::size_t pack_align() { return (N == 2 || N == 4 || N == 8) ? sizeof(double) * N : alignof(double); }

/// The mask type of pack<N>: one flag per lane, stored as an integer of the
/// lanes' width (all bits set or clear) so a select is a bitwise blend
template<int N>
struct alignas(pack_align<N>()) pack_mask {
   mask_lane_t v[N];   ///< per lane: SNLS_MASK_TRUE or SNLS_MASK_FALSE
   __snls_hdev__ SNLS_VT_INLINE pack_mask() = default;
   /// every lane set to b
   __snls_hdev__ SNLS_VT_INLINE explicit pack_mask(bool b) { SNLS_PACK_LANES for (int i = 0; i < N; ++i) { v[i] = b ? SNLS_MASK_TRUE : SNLS_MASK_FALSE; } }
   /// lane l's flag
   __snls_hdev__ SNLS_VT_INLINE bool operator[](int l) const { return v[l] != SNLS_MASK_FALSE; }
   /// set lane l's flag to b
   __snls_hdev__ SNLS_VT_INLINE void set(int l, bool b) { v[l] = b ? SNLS_MASK_TRUE : SNLS_MASK_FALSE; }
};

template<int N>
struct alignas(pack_align<N>()) pack {
   double v[N];
   __snls_hdev__ SNLS_VT_INLINE pack() = default;
   /// broadcast (implicit, so double constants mix with packs)
   __snls_hdev__ SNLS_VT_INLINE pack(double x) { SNLS_PACK_LANES for (int i = 0; i < N; ++i) { v[i] = x; } }
   __snls_hdev__ SNLS_VT_INLINE double operator[](int l) const { return v[l]; }
   __snls_hdev__ SNLS_VT_INLINE void set(int l, double x) { v[l] = x; }
   __snls_hdev__ SNLS_VT_INLINE pack& operator+=(const pack& b) { SNLS_PACK_LANES for (int i = 0; i < N; ++i) { v[i] += b.v[i]; } return *this; }
   __snls_hdev__ SNLS_VT_INLINE pack& operator-=(const pack& b) { SNLS_PACK_LANES for (int i = 0; i < N; ++i) { v[i] -= b.v[i]; } return *this; }
   __snls_hdev__ SNLS_VT_INLINE pack& operator*=(const pack& b) { SNLS_PACK_LANES for (int i = 0; i < N; ++i) { v[i] *= b.v[i]; } return *this; }
   __snls_hdev__ SNLS_VT_INLINE pack& operator/=(const pack& b) { SNLS_PACK_LANES for (int i = 0; i < N; ++i) { v[i] /= b.v[i]; } return *this; }
};

// element-wise arithmetic; a double operand is broadcast
#define SNLS_PACK_BINOP(OP) \
   template<int N> __snls_hdev__ SNLS_VT_INLINE pack<N> operator OP(const pack<N>& a, const pack<N>& b) { pack<N> r; SNLS_PACK_LANES for (int i = 0; i < N; ++i) { r.v[i] = a.v[i] OP b.v[i]; } return r; } \
   template<int N> __snls_hdev__ SNLS_VT_INLINE pack<N> operator OP(const pack<N>& a, double b) { pack<N> r; SNLS_PACK_LANES for (int i = 0; i < N; ++i) { r.v[i] = a.v[i] OP b; } return r; } \
   template<int N> __snls_hdev__ SNLS_VT_INLINE pack<N> operator OP(double a, const pack<N>& b) { pack<N> r; SNLS_PACK_LANES for (int i = 0; i < N; ++i) { r.v[i] = a OP b.v[i]; } return r; }
SNLS_PACK_BINOP(+)
SNLS_PACK_BINOP(-)
SNLS_PACK_BINOP(*)
SNLS_PACK_BINOP(/)
#undef SNLS_PACK_BINOP
template<int N> __snls_hdev__ SNLS_VT_INLINE pack<N> operator-(const pack<N>& a) { pack<N> r; SNLS_PACK_LANES for (int i = 0; i < N; ++i) { r.v[i] = -a.v[i]; } return r; }

// comparisons give a lane mask
#define SNLS_PACK_CMP(OP) \
   template<int N> __snls_hdev__ SNLS_VT_INLINE pack_mask<N> operator OP(const pack<N>& a, const pack<N>& b) { pack_mask<N> r; SNLS_PACK_LANES for (int i = 0; i < N; ++i) { r.v[i] = (a.v[i] OP b.v[i]) ? SNLS_MASK_TRUE : SNLS_MASK_FALSE; } return r; } \
   template<int N> __snls_hdev__ SNLS_VT_INLINE pack_mask<N> operator OP(const pack<N>& a, double b) { pack_mask<N> r; SNLS_PACK_LANES for (int i = 0; i < N; ++i) { r.v[i] = (a.v[i] OP b) ? SNLS_MASK_TRUE : SNLS_MASK_FALSE; } return r; } \
   template<int N> __snls_hdev__ SNLS_VT_INLINE pack_mask<N> operator OP(double a, const pack<N>& b) { pack_mask<N> r; SNLS_PACK_LANES for (int i = 0; i < N; ++i) { r.v[i] = (a OP b.v[i]) ? SNLS_MASK_TRUE : SNLS_MASK_FALSE; } return r; }
SNLS_PACK_CMP(<)
SNLS_PACK_CMP(<=)
SNLS_PACK_CMP(>)
SNLS_PACK_CMP(>=)
SNLS_PACK_CMP(==)
SNLS_PACK_CMP(!=)
#undef SNLS_PACK_CMP

// bitwise on the 0 / ~0 lanes (no short-circuit, no branches)
template<int N> __snls_hdev__ SNLS_VT_INLINE pack_mask<N> operator&&(const pack_mask<N>& a, const pack_mask<N>& b) { pack_mask<N> r; SNLS_PACK_LANES for (int i = 0; i < N; ++i) { r.v[i] = a.v[i] & b.v[i]; } return r; }
template<int N> __snls_hdev__ SNLS_VT_INLINE pack_mask<N> operator||(const pack_mask<N>& a, const pack_mask<N>& b) { pack_mask<N> r; SNLS_PACK_LANES for (int i = 0; i < N; ++i) { r.v[i] = a.v[i] | b.v[i]; } return r; }
template<int N> __snls_hdev__ SNLS_VT_INLINE pack_mask<N> operator!(const pack_mask<N>& a) { pack_mask<N> r; SNLS_PACK_LANES for (int i = 0; i < N; ++i) { r.v[i] = ~a.v[i]; } return r; }

/// a where m is set, b elsewhere
template<int N> __snls_hdev__ SNLS_VT_INLINE pack<N> pack_select(const pack_mask<N>& m, const pack<N>& a, const pack<N>& b)
{
   pack<N> r;
   // bitwise blend through the integer representation: gcc keeps this in
   // vector registers where a ?: on the lanes was partly scalarized (S5)
   SNLS_PACK_LANES for (int i = 0; i < N; ++i) {
      std::int64_t ia, ib;
      std::memcpy(&ia, &a.v[i], sizeof(double));
      std::memcpy(&ib, &b.v[i], sizeof(double));
      const std::int64_t ir = (ia & m.v[i]) | (ib & ~m.v[i]);
      std::memcpy(&r.v[i], &ir, sizeof(double));
   }
   return r;
}
template<int N> __snls_hdev__ SNLS_VT_INLINE bool pack_any(const pack_mask<N>& m)
{
   std::int64_t r = 0; for (int l = 0; l < N; ++l) { r |= m.v[l]; } return r != 0;
}
template<int N> __snls_hdev__ SNLS_VT_INLINE bool pack_all(const pack_mask<N>& m)
{
   std::int64_t r = -1; for (int l = 0; l < N; ++l) { r &= m.v[l]; } return r != 0;
}

// element-wise functions. fmin/fmax are written as compare + select (the
// std:: versions' NaN rules block vectorization on some compilers); the rest
// are the global-namespace C functions lane by lane, which vectorize when the compiler
// has a vector version (fabs/copysign always; sqrt with -fno-math-errno;
// exp/log/pow/sin/cos with a vector math library, see the file comment).
template<int N> __snls_hdev__ SNLS_VT_INLINE pack<N> fmax(const pack<N>& a, const pack<N>& b) { pack<N> r; SNLS_PACK_LANES for (int i = 0; i < N; ++i) { r.v[i] = (a.v[i] < b.v[i]) ? b.v[i] : a.v[i]; } return r; }
template<int N> __snls_hdev__ SNLS_VT_INLINE pack<N> fmin(const pack<N>& a, const pack<N>& b) { pack<N> r; SNLS_PACK_LANES for (int i = 0; i < N; ++i) { r.v[i] = (b.v[i] < a.v[i]) ? b.v[i] : a.v[i]; } return r; }
template<int N> __snls_hdev__ SNLS_VT_INLINE pack<N> fmax(const pack<N>& a, double b) { return fmax(a, pack<N>(b)); }
template<int N> __snls_hdev__ SNLS_VT_INLINE pack<N> fmin(const pack<N>& a, double b) { return fmin(a, pack<N>(b)); }
template<int N> __snls_hdev__ SNLS_VT_INLINE pack<N> fmax(double a, const pack<N>& b) { return fmax(pack<N>(a), b); }
template<int N> __snls_hdev__ SNLS_VT_INLINE pack<N> fmin(double a, const pack<N>& b) { return fmin(pack<N>(a), b); }
// (SNLS_PACK_LANES only on loops that vectorize without a vector math
// library: a lane loop around a libm call is left to the normal unrolling)
#define SNLS_PACK_FN1(F, LANES) \
   template<int N> __snls_hdev__ SNLS_VT_INLINE pack<N> F(const pack<N>& a) { pack<N> r; LANES for (int i = 0; i < N; ++i) { r.v[i] = ::F(a.v[i]); } return r; }
SNLS_PACK_FN1(fabs, SNLS_PACK_LANES)
SNLS_PACK_FN1(sqrt, SNLS_PACK_LANES)
SNLS_PACK_FN1(exp, )
SNLS_PACK_FN1(log, )
SNLS_PACK_FN1(sin, )
SNLS_PACK_FN1(cos, )
SNLS_PACK_FN1(tan, )
SNLS_PACK_FN1(asin, )
SNLS_PACK_FN1(acos, )
SNLS_PACK_FN1(atan, )
SNLS_PACK_FN1(sinh, )
SNLS_PACK_FN1(cosh, )
SNLS_PACK_FN1(tanh, )
SNLS_PACK_FN1(exp2, )
SNLS_PACK_FN1(expm1, )
SNLS_PACK_FN1(log2, )
SNLS_PACK_FN1(log10, )
SNLS_PACK_FN1(log1p, )
SNLS_PACK_FN1(cbrt, )
SNLS_PACK_FN1(floor, SNLS_PACK_LANES)
SNLS_PACK_FN1(ceil, SNLS_PACK_LANES)
SNLS_PACK_FN1(trunc, SNLS_PACK_LANES)
#undef SNLS_PACK_FN1
#define SNLS_PACK_FN2(F) \
   template<int N> __snls_hdev__ SNLS_VT_INLINE pack<N> F(const pack<N>& a, const pack<N>& b) { pack<N> r; for (int i = 0; i < N; ++i) { r.v[i] = ::F(a.v[i], b.v[i]); } return r; } \
   template<int N> __snls_hdev__ SNLS_VT_INLINE pack<N> F(const pack<N>& a, double b) { pack<N> r; for (int i = 0; i < N; ++i) { r.v[i] = ::F(a.v[i], b); } return r; } \
   template<int N> __snls_hdev__ SNLS_VT_INLINE pack<N> F(double a, const pack<N>& b) { pack<N> r; for (int i = 0; i < N; ++i) { r.v[i] = ::F(a, b.v[i]); } return r; }
SNLS_PACK_FN2(atan2)
SNLS_PACK_FN2(hypot)
SNLS_PACK_FN2(fmod)
#undef SNLS_PACK_FN2
template<int N> __snls_hdev__ SNLS_VT_INLINE pack<N> copysign(const pack<N>& a, const pack<N>& b) { pack<N> r; SNLS_PACK_LANES for (int i = 0; i < N; ++i) { r.v[i] = ::copysign(a.v[i], b.v[i]); } return r; }
template<int N> __snls_hdev__ SNLS_VT_INLINE pack<N> pow(const pack<N>& a, const pack<N>& b) { pack<N> r; for (int i = 0; i < N; ++i) { r.v[i] = ::pow(a.v[i], b.v[i]); } return r; }
template<int N> __snls_hdev__ SNLS_VT_INLINE pack<N> pow(const pack<N>& a, double b) { pack<N> r; for (int i = 0; i < N; ++i) { r.v[i] = ::pow(a.v[i], b); } return r; }
template<int N> __snls_hdev__ SNLS_VT_INLINE pack<N> pow(double a, const pack<N>& b) { pack<N> r; for (int i = 0; i < N; ++i) { r.v[i] = ::pow(a, b.v[i]); } return r; }
template<int N> __snls_hdev__ SNLS_VT_INLINE pack<N> copysign(const pack<N>& a, double b) { return copysign(a, pack<N>(b)); }
template<int N> __snls_hdev__ SNLS_VT_INLINE pack<N> copysign(double a, const pack<N>& b) { return copysign(pack<N>(a), b); }

} // namespace simd

/// value-type traits (SNLS_value_type.h)
template<int N>
struct value_traits<simd::pack<N>> {
   using R = simd::pack<N>;
   using mask = simd::pack_mask<N>;
   using index = R; // per-lane pivot rows, held as doubles
   static constexpr int lanes = N;
   /// a in the lanes of m, b elsewhere
   __snls_hdev__ static SNLS_VT_INLINE R select(const mask& m, const R& a, const R& b) { return simd::pack_select(m, a, b); }
   /// lane l of v
   __snls_hdev__ static SNLS_VT_INLINE double get(const R& v, int l) { return v[l]; }
   /// set lane l of v to x
   __snls_hdev__ static SNLS_VT_INLINE void set(R& v, int l, double x) { v.set(l, x); }
   // exp/log/pow for the lanes in m only (one call per needed lane); with
   // SNLS_PACK_VECTOR_MATH (CMake option ENABLE_PACK_VECTOR_MATH: the compiler
   // maps the lane loop's calls to a vector math library) all lanes, on a safe
   // argument outside m
#if defined(SNLS_PACK_VECTOR_MATH)
   __snls_hdev__ static SNLS_VT_INLINE R exp_where(const mask& m, const R& x) { return exp(simd::pack_select(m, x, R(0.0))); }
   __snls_hdev__ static SNLS_VT_INLINE R log_where(const mask& m, const R& x) { return log(simd::pack_select(m, x, R(1.0))); }
   __snls_hdev__ static SNLS_VT_INLINE R pow_where(const mask& m, const R& x, double y) { return pow(simd::pack_select(m, x, R(1.0)), y); }
#else
   __snls_hdev__ static SNLS_VT_INLINE R exp_where(const mask& m, const R& x) { R r(0.0); for (int l = 0; l < N; ++l) { if (m.v[l]) { r.v[l] = ::exp(x.v[l]); } } return r; }
   __snls_hdev__ static SNLS_VT_INLINE R log_where(const mask& m, const R& x) { R r(0.0); for (int l = 0; l < N; ++l) { if (m.v[l]) { r.v[l] = ::log(x.v[l]); } } return r; }
   __snls_hdev__ static SNLS_VT_INLINE R pow_where(const mask& m, const R& x, double y) { R r(1.0); for (int l = 0; l < N; ++l) { if (m.v[l]) { r.v[l] = ::pow(x.v[l], y); } } return r; }
#endif
   /// b[i] where i holds a row per lane: lane l of b[i_l]
   __snls_hdev__ static SNLS_VT_INLINE R gather(const R* const b, const index& i)
   {
      R r;
      for (int l = 0; l < N; ++l) { r.v[l] = b[static_cast<int>(i.v[l])].v[l]; }
      return r;
   }
};
template<int N>
struct mask_traits<simd::pack_mask<N>> {
   using M = simd::pack_mask<N>;
   /// true if any lane is set
   __snls_hdev__ static SNLS_VT_INLINE bool any(const M& m) { return simd::pack_any(m); }
   /// true if every lane is set
   __snls_hdev__ static SNLS_VT_INLINE bool all(const M& m) { return simd::pack_all(m); }
   /// lane l's flag
   __snls_hdev__ static SNLS_VT_INLINE bool get(const M& m, int l) { return m[l]; }
   /// set lane l's flag to x
   __snls_hdev__ static SNLS_VT_INLINE void set(M& m, int l, bool x) { m.set(l, x); }
};

} // namespace snls
