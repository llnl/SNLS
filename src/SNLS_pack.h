#pragma once
/**
 * @file SNLS_pack.h
 * @brief snls::pack<N>: N doubles processed in lockstep, the CPU SIMD value
 * type for code written on the value-type layer (SNLS_value_type.h).
 *
 * In-house (no library beyond C++17 and the compiler): on gcc and clang host
 * code the storage is a GNU vector extension (`vector_size`), which both
 * compilers lower to SSE/AVX/AVX-512/NEON/SVE-fixed instructions; elsewhere
 * (device code, other compilers) a plain array with element loops. A pack is
 * never used in GPU device code: there the value type is double (one point
 * per thread), so this header only has to compile for the host.
 *
 * Math: exp/log/pow/sin/cos call glibc's libmvec vector functions where the
 * ISA has them (x86-64: 2 lanes SSE2, 4 lanes AVX2, 8 lanes AVX-512F; link
 * with -lmvec); otherwise one lane at a time with the scalar libm function.
 * sqrt, fabs, fmin, fmax and copysign are element-wise and vectorize.
 * Results differ from libm by rounding (libmvec is accurate to a few ulp).
 */

#include <cmath>
#include <type_traits>
#include "SNLS_value_type.h"
#if defined(__SSE2__) && !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#include <immintrin.h>
#endif

#if (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(SNLS_PACK_NO_VECTOR_EXT)
#define SNLS_PACK_VECTOR_EXT 1
#endif

namespace snls {
namespace simd {

/// lanes of a full-width double pack for the target ISA
constexpr int pack_native_lanes()
{
#if defined(__AVX512F__)
   return 8;
#elif defined(__AVX__)
   return 4;
#else
   return 2; // SSE2, NEON
#endif
}

template<int N> struct pack;

#if defined(SNLS_PACK_VECTOR_EXT)
/// GNU vector types for N doubles (gcc does not accept a vector_size that
/// depends on a template parameter, so each width is spelled out)
template<int N> struct vec_types;
template<> struct vec_types<2> { typedef double d __attribute__((vector_size(16))); typedef long long m __attribute__((vector_size(16))); };
template<> struct vec_types<4> { typedef double d __attribute__((vector_size(32))); typedef long long m __attribute__((vector_size(32))); };
template<> struct vec_types<8> { typedef double d __attribute__((vector_size(64))); typedef long long m __attribute__((vector_size(64))); };
#endif

/// per-lane mask of a pack<N>: all bits set in a lane = true
template<int N>
struct pack_mask {
#if defined(SNLS_PACK_VECTOR_EXT)
   typedef typename vec_types<N>::m vtype;
   vtype v;
   SNLS_VT_INLINE pack_mask() = default;
   SNLS_VT_INLINE explicit pack_mask(bool b) : v(vtype{} - (long long)(b)) {}
   SNLS_VT_INLINE explicit pack_mask(vtype x) : v(x) {}
   SNLS_VT_INLINE bool operator[](int l) const { return v[l] != 0; }
   SNLS_VT_INLINE void set(int l, bool b) { v[l] = b ? -1LL : 0LL; }
#else
   bool v[N];
   pack_mask() = default;
   explicit pack_mask(bool b) { for (int i = 0; i < N; ++i) { v[i] = b; } }
   bool operator[](int l) const { return v[l]; }
   void set(int l, bool b) { v[l] = b; }
#endif
};

template<int N>
struct pack {
#if defined(SNLS_PACK_VECTOR_EXT)
   typedef typename vec_types<N>::d vtype;
   vtype v;
   SNLS_VT_INLINE pack() = default;
   SNLS_VT_INLINE pack(double x) : v(vtype{} + x) {}
   SNLS_VT_INLINE explicit pack(vtype x) : v(x) {}
   SNLS_VT_INLINE double operator[](int l) const { return v[l]; }
   SNLS_VT_INLINE void set(int l, double x) { v[l] = x; }
   SNLS_VT_INLINE pack& operator+=(const pack& b) { v += b.v; return *this; }
   SNLS_VT_INLINE pack& operator-=(const pack& b) { v -= b.v; return *this; }
   SNLS_VT_INLINE pack& operator*=(const pack& b) { v *= b.v; return *this; }
   SNLS_VT_INLINE pack& operator/=(const pack& b) { v /= b.v; return *this; }
#else
   double v[N];
   pack() = default;
   pack(double x) { for (int i = 0; i < N; ++i) { v[i] = x; } }
   double operator[](int l) const { return v[l]; }
   void set(int l, double x) { v[l] = x; }
   pack& operator+=(const pack& b) { for (int i = 0; i < N; ++i) { v[i] += b.v[i]; } return *this; }
   pack& operator-=(const pack& b) { for (int i = 0; i < N; ++i) { v[i] -= b.v[i]; } return *this; }
   pack& operator*=(const pack& b) { for (int i = 0; i < N; ++i) { v[i] *= b.v[i]; } return *this; }
   pack& operator/=(const pack& b) { for (int i = 0; i < N; ++i) { v[i] /= b.v[i]; } return *this; }
#endif
};

#if defined(SNLS_PACK_VECTOR_EXT)
// element-wise operators; a double operand is broadcast
#define SNLS_PACK_BINOP(OP) \
   template<int N> SNLS_VT_INLINE pack<N> operator OP(const pack<N>& a, const pack<N>& b) { return pack<N>(a.v OP b.v); } \
   template<int N> SNLS_VT_INLINE pack<N> operator OP(const pack<N>& a, double b) { return pack<N>(a.v OP b); } \
   template<int N> SNLS_VT_INLINE pack<N> operator OP(double a, const pack<N>& b) { return pack<N>(a OP b.v); }
#define SNLS_PACK_CMP(OP) \
   template<int N> SNLS_VT_INLINE pack_mask<N> operator OP(const pack<N>& a, const pack<N>& b) { return pack_mask<N>(a.v OP b.v); } \
   template<int N> SNLS_VT_INLINE pack_mask<N> operator OP(const pack<N>& a, double b) { return pack_mask<N>(a.v OP b); } \
   template<int N> SNLS_VT_INLINE pack_mask<N> operator OP(double a, const pack<N>& b) { return pack_mask<N>(a OP b.v); }
template<int N> SNLS_VT_INLINE pack<N> operator-(const pack<N>& a) { return pack<N>(-a.v); }
template<int N> SNLS_VT_INLINE pack_mask<N> operator&&(const pack_mask<N>& a, const pack_mask<N>& b) { return pack_mask<N>(a.v & b.v); }
template<int N> SNLS_VT_INLINE pack_mask<N> operator||(const pack_mask<N>& a, const pack_mask<N>& b) { return pack_mask<N>(a.v | b.v); }
template<int N> SNLS_VT_INLINE pack_mask<N> operator!(const pack_mask<N>& a) { return pack_mask<N>(~a.v); }
/// a where m, b elsewhere (bitwise blend; compilers emit blendv/bsl)
template<int N> SNLS_VT_INLINE pack<N> pack_select(const pack_mask<N>& m, const pack<N>& a, const pack<N>& b)
{
   typedef typename pack_mask<N>::vtype I;
   typedef typename pack<N>::vtype V;
   return pack<N>((V)(((I)a.v & m.v) | ((I)b.v & ~m.v)));
}
template<int N> SNLS_VT_INLINE bool pack_any(const pack_mask<N>& m)
{
   long long r = 0; for (int l = 0; l < N; ++l) { r |= m.v[l]; } return r != 0;
}
template<int N> SNLS_VT_INLINE bool pack_all(const pack_mask<N>& m)
{
   long long r = -1; for (int l = 0; l < N; ++l) { r &= m.v[l]; } return r != 0;
}
#else
#define SNLS_PACK_BINOP(OP) \
   template<int N> pack<N> operator OP(const pack<N>& a, const pack<N>& b) { pack<N> r; for (int i = 0; i < N; ++i) { r.v[i] = a.v[i] OP b.v[i]; } return r; } \
   template<int N> pack<N> operator OP(const pack<N>& a, double b) { pack<N> r; for (int i = 0; i < N; ++i) { r.v[i] = a.v[i] OP b; } return r; } \
   template<int N> pack<N> operator OP(double a, const pack<N>& b) { pack<N> r; for (int i = 0; i < N; ++i) { r.v[i] = a OP b.v[i]; } return r; }
#define SNLS_PACK_CMP(OP) \
   template<int N> pack_mask<N> operator OP(const pack<N>& a, const pack<N>& b) { pack_mask<N> r; for (int i = 0; i < N; ++i) { r.v[i] = a.v[i] OP b.v[i]; } return r; } \
   template<int N> pack_mask<N> operator OP(const pack<N>& a, double b) { pack_mask<N> r; for (int i = 0; i < N; ++i) { r.v[i] = a.v[i] OP b; } return r; } \
   template<int N> pack_mask<N> operator OP(double a, const pack<N>& b) { pack_mask<N> r; for (int i = 0; i < N; ++i) { r.v[i] = a OP b.v[i]; } return r; }
template<int N> pack<N> operator-(const pack<N>& a) { pack<N> r; for (int i = 0; i < N; ++i) { r.v[i] = -a.v[i]; } return r; }
template<int N> pack_mask<N> operator&&(const pack_mask<N>& a, const pack_mask<N>& b) { pack_mask<N> r; for (int i = 0; i < N; ++i) { r.v[i] = a.v[i] && b.v[i]; } return r; }
template<int N> pack_mask<N> operator||(const pack_mask<N>& a, const pack_mask<N>& b) { pack_mask<N> r; for (int i = 0; i < N; ++i) { r.v[i] = a.v[i] || b.v[i]; } return r; }
template<int N> pack_mask<N> operator!(const pack_mask<N>& a) { pack_mask<N> r; for (int i = 0; i < N; ++i) { r.v[i] = !a.v[i]; } return r; }
template<int N> pack<N> pack_select(const pack_mask<N>& m, const pack<N>& a, const pack<N>& b) { pack<N> r; for (int i = 0; i < N; ++i) { r.v[i] = m.v[i] ? a.v[i] : b.v[i]; } return r; }
template<int N> bool pack_any(const pack_mask<N>& m) { bool r = false; for (int l = 0; l < N; ++l) { r = r || m.v[l]; } return r; }
template<int N> bool pack_all(const pack_mask<N>& m) { bool r = true; for (int l = 0; l < N; ++l) { r = r && m.v[l]; } return r; }
#endif
SNLS_PACK_BINOP(+)
SNLS_PACK_BINOP(-)
SNLS_PACK_BINOP(*)
SNLS_PACK_BINOP(/)
SNLS_PACK_CMP(<)
SNLS_PACK_CMP(<=)
SNLS_PACK_CMP(>)
SNLS_PACK_CMP(>=)
SNLS_PACK_CMP(==)
SNLS_PACK_CMP(!=)
#undef SNLS_PACK_BINOP
#undef SNLS_PACK_CMP

// element-wise functions that need no library
template<int N> SNLS_VT_INLINE pack<N> fabs(const pack<N>& a) { return pack_select(a < 0.0, -a, a); }
template<int N> SNLS_VT_INLINE pack<N> fmax(const pack<N>& a, const pack<N>& b) { return pack_select(a < b, b, a); }
template<int N> SNLS_VT_INLINE pack<N> fmin(const pack<N>& a, const pack<N>& b) { return pack_select(b < a, b, a); }
template<int N> SNLS_VT_INLINE pack<N> fmax(const pack<N>& a, double b) { return fmax(a, pack<N>(b)); }
template<int N> SNLS_VT_INLINE pack<N> fmin(const pack<N>& a, double b) { return fmin(a, pack<N>(b)); }
template<int N> SNLS_VT_INLINE pack<N> copysign(const pack<N>& a, const pack<N>& b)
{
   const pack<N> m = fabs(a);
   return pack_select(b < 0.0, -m, m); // (-0.0 treated as +0.0)
}
template<int N> SNLS_VT_INLINE pack<N> sqrt(const pack<N>& a)
{
#if defined(SNLS_PACK_VECTOR_EXT) && defined(__SSE2__)
   // (a lane loop of std::sqrt does not vectorize: it may set errno)
   if constexpr (N == 2) { return pack<N>((typename pack<N>::vtype)_mm_sqrt_pd((__m128d)a.v)); }
#if defined(__AVX__)
   else if constexpr (N == 4) { return pack<N>((typename pack<N>::vtype)_mm256_sqrt_pd((__m256d)a.v)); }
#endif
#if defined(__AVX512F__)
   else if constexpr (N == 8) { return pack<N>((typename pack<N>::vtype)_mm512_sqrt_pd((__m512d)a.v)); }
#endif
   else
#endif
   {
      pack<N> r;
      for (int l = 0; l < N; ++l) { r.set(l, std::sqrt(a[l])); }
      return r;
   }
}

// transcendental functions: libmvec where available, else lane by lane
#define SNLS_PACK_LANEWISE1(F) \
   template<int N> inline pack<N> F##_lanes(const pack<N>& a) { pack<N> r; for (int l = 0; l < N; ++l) { r.v[l] = std::F(a.v[l]); } return r; }
SNLS_PACK_LANEWISE1(exp)
SNLS_PACK_LANEWISE1(log)
SNLS_PACK_LANEWISE1(sin)
SNLS_PACK_LANEWISE1(cos)
#undef SNLS_PACK_LANEWISE1
template<int N> inline pack<N> pow_lanes(const pack<N>& a, const pack<N>& b) { pack<N> r; for (int l = 0; l < N; ++l) { r.v[l] = std::pow(a.v[l], b.v[l]); } return r; }

#if defined(SNLS_PACK_VECTOR_EXT) && defined(__x86_64__) && defined(__GLIBC__) && !defined(SNLS_PACK_NO_MVEC)
typedef double snls_v2d __attribute__((vector_size(16)));
typedef double snls_v4d __attribute__((vector_size(32)));
typedef double snls_v8d __attribute__((vector_size(64)));
extern "C" {
snls_v2d _ZGVbN2v_exp(snls_v2d); snls_v2d _ZGVbN2v_log(snls_v2d); snls_v2d _ZGVbN2v_sin(snls_v2d); snls_v2d _ZGVbN2v_cos(snls_v2d); snls_v2d _ZGVbN2vv_pow(snls_v2d, snls_v2d);
#if defined(__AVX2__)
snls_v4d _ZGVdN4v_exp(snls_v4d); snls_v4d _ZGVdN4v_log(snls_v4d); snls_v4d _ZGVdN4v_sin(snls_v4d); snls_v4d _ZGVdN4v_cos(snls_v4d); snls_v4d _ZGVdN4vv_pow(snls_v4d, snls_v4d);
#endif
#if defined(__AVX512F__)
snls_v8d _ZGVeN8v_exp(snls_v8d); snls_v8d _ZGVeN8v_log(snls_v8d); snls_v8d _ZGVeN8v_sin(snls_v8d); snls_v8d _ZGVeN8v_cos(snls_v8d); snls_v8d _ZGVeN8vv_pow(snls_v8d, snls_v8d);
#endif
}
#define SNLS_PACK_MVEC1(F) \
   template<int N> SNLS_VT_INLINE pack<N> F(const pack<N>& a) { \
      if constexpr (N == 2) { return pack<N>(_ZGVbN2v_##F(a.v)); } \
      else if constexpr (N == 4 && SNLS_PACK_HAVE_AVX2) { return pack<N>(_ZGVdN4v_##F(a.v)); } \
      else if constexpr (N == 8 && SNLS_PACK_HAVE_AVX512) { return pack<N>(_ZGVeN8v_##F(a.v)); } \
      else { return F##_lanes(a); } }
#if defined(__AVX2__)
#define SNLS_PACK_HAVE_AVX2 true
#else
#define SNLS_PACK_HAVE_AVX2 false
#endif
#if defined(__AVX512F__)
#define SNLS_PACK_HAVE_AVX512 true
#else
#define SNLS_PACK_HAVE_AVX512 false
#endif
SNLS_PACK_MVEC1(exp)
SNLS_PACK_MVEC1(log)
SNLS_PACK_MVEC1(sin)
SNLS_PACK_MVEC1(cos)
template<int N> SNLS_VT_INLINE pack<N> pow(const pack<N>& a, const pack<N>& b)
{
   if constexpr (N == 2) { return pack<N>(_ZGVbN2vv_pow(a.v, b.v)); }
   else if constexpr (N == 4 && SNLS_PACK_HAVE_AVX2) { return pack<N>(_ZGVdN4vv_pow(a.v, b.v)); }
   else if constexpr (N == 8 && SNLS_PACK_HAVE_AVX512) { return pack<N>(_ZGVeN8vv_pow(a.v, b.v)); }
   else { return pow_lanes(a, b); }
}
#undef SNLS_PACK_MVEC1
#else
template<int N> inline pack<N> exp(const pack<N>& a) { return exp_lanes(a); }
template<int N> inline pack<N> log(const pack<N>& a) { return log_lanes(a); }
template<int N> inline pack<N> sin(const pack<N>& a) { return sin_lanes(a); }
template<int N> inline pack<N> cos(const pack<N>& a) { return cos_lanes(a); }
template<int N> inline pack<N> pow(const pack<N>& a, const pack<N>& b) { return pow_lanes(a, b); }
#endif
template<int N> SNLS_VT_INLINE pack<N> pow(const pack<N>& a, double b) { return pow(a, pack<N>(b)); }

} // namespace simd

/// value-type traits (SNLS_value_type.h)
template<int N>
struct value_traits<simd::pack<N>> {
   template<int M> using pack = simd::pack<M>;
   using R = pack<N>;
   using mask = simd::pack_mask<N>;
   using index = R; // per-lane pivot rows, held as doubles
   static constexpr int lanes = N;
   static SNLS_VT_INLINE R select(const mask& m, const R& a, const R& b) { return simd::pack_select(m, a, b); }
   static SNLS_VT_INLINE double get(const R& v, int l) { return v[l]; }
   static SNLS_VT_INLINE void set(R& v, int l, double x) { v.set(l, x); }
   /// b[i] where i holds a row per lane: lane l of b[i_l]
   static SNLS_VT_INLINE R gather(const R* const b, const index& i)
   {
      R r;
      for (int l = 0; l < N; ++l) { r.set(l, b[static_cast<int>(i[l])][l]); }
      return r;
   }
};
template<int N>
struct mask_traits<simd::pack_mask<N>> {
   using M = simd::pack_mask<N>;
   static SNLS_VT_INLINE bool any(const M& m) { return simd::pack_any(m); }
   static SNLS_VT_INLINE bool all(const M& m) { return simd::pack_all(m); }
   static SNLS_VT_INLINE bool get(const M& m, int l) { return m[l]; }
   static SNLS_VT_INLINE void set(M& m, int l, bool x) { m.set(l, x); }
};

} // namespace snls
