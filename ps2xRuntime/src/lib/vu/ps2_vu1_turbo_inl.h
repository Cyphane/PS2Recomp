// s3recomp: turbo segments of generated VU1 blocks.
//
// A lean block (see the VU1 program generator) already knows, when it is generated, the cycle at
// which each of its pairs issues. A turbo segment is a run of plain pairs in such a block whose flag
// results are scheduled at generation time too: its FMACs and CLIPs keep their MAC/clip results in
// locals, a MAC/clip read inside the segment takes the result of the latest write that is visible at
// its cycle (four cycles after issue, as in the flag pipeline), and the segment's end publishes the
// results to the core exactly as the flag pipeline would hold them at that cycle. Status results are
// applied once at the end (turbo code runs only in programs that never read the status flag, where
// VU1Fast applies them at issue anyway). The per-pair cycle and commit bookkeeping is gone: only the
// instructions that depend on Q/P commits or issue pipeline entries see the core's cycle.
//
// Values are computed exactly as in VU1Fast::fmacSimdInlT<true> (generated code runs with MXCSR
// denormals-are-zero set), and anything unusual goes to the same exact scalar code, with its flags
// captured (VU1Fast::turboUpperSlow). The VU1 replay benchmark checks the results against the generic
// core bit for bit.
#ifndef PS2_VU1_TURBO_INL_H
#define PS2_VU1_TURBO_INL_H

#include "ps2_vu1_fast_upper_inl.h"

namespace vu1turbo
{
    enum Kind : int { kNone = 0, kAdd, kSub, kMul, kMadd, kMsub };
    enum Src : int { kBc = 0, kQ, kI, kVt, kOp };
    struct FmacInfo
    {
        Kind kind;
        Src src;
    };
    // The same classification as fmacSimdInlT.
    constexpr FmacInfo fmacInfo(uint32_t instr)
    {
        const bool special = (instr & 0x3Cu) == 0x3Cu;
        const uint32_t code = special ? ((instr & 0x3u) | ((instr >> 4) & 0x7Cu)) : (instr & 0x3Fu);
        if (code <= 0x03u) return {kAdd, kBc};
        if (code <= 0x07u) return {kSub, kBc};
        if (code <= 0x0Bu) return {kMadd, kBc};
        if (code <= 0x0Fu) return {kMsub, kBc};
        if (code >= 0x18u && code <= 0x1Bu) return {kMul, kBc};
        switch (code)
        {
        case 0x1Cu: return {kMul, kQ};
        case 0x1Eu: return {kMul, kI};
        case 0x20u: return {kAdd, kQ};
        case 0x21u: return {kMadd, kQ};
        case 0x22u: return {kAdd, kI};
        case 0x23u: return {kMadd, kI};
        case 0x24u: return {kSub, kQ};
        case 0x25u: return {kMsub, kQ};
        case 0x26u: return {kSub, kI};
        case 0x27u: return {kMsub, kI};
        case 0x28u: return {kAdd, kVt};
        case 0x29u: return {kMadd, kVt};
        case 0x2Au: return {kMul, kVt};
        case 0x2Cu: return {kSub, kVt};
        case 0x2Du: return {kMsub, kVt};
        case 0x2Eu: return {special ? kMul : kMsub, kOp};
        default: return {kNone, kVt};
        }
    }
    // FMACs a turbo segment computes itself (OPMULA/OPMSUB with a w destination always take the
    // scalar path in VU1Fast, so they are left out).
    constexpr bool isTurboFmac(uint32_t instr)
    {
        const FmacInfo f = fmacInfo(instr);
        return f.kind != kNone && !(f.src == kOp && (((instr >> 21) & 0xFu) & 1u) != 0u);
    }
    constexpr bool isClip(uint32_t instr)
    {
        return (instr & 0x3Cu) == 0x3Cu && ((instr & 0x3u) | ((instr >> 4) & 0x7Cu)) == 0x1Fu;
    }
    // Upper instructions that set no flags and always finish in miscSimdInl.
    constexpr bool isMiscNoFlags(uint32_t instr)
    {
        const bool special = (instr & 0x3Cu) == 0x3Cu;
        const uint32_t code = special ? ((instr & 0x3u) | ((instr >> 4) & 0x7Cu)) : (instr & 0x3Fu);
        if (!special)
            return (code >= 0x10u && code <= 0x17u) || code == 0x1Du || code == 0x1Fu || code == 0x2Bu || code == 0x2Fu;
        return (code >= 0x10u && code <= 0x17u) || code == 0x1Du;
    }

    // Sticky results of one FMAC taken out of line (written lanes only).
    struct Sticky1
    {
        __m128 zero; // lanes (written ones only) whose result or product was an exact zero
        __m128 sign; // the same for signs (sign bits)
        uint32_t slow; // sticky bits from FMACs that took the exact path
    };
    // s3recomp: a segment's sticky accumulators, one pair per destination mask. Each FMAC ORs its
    // whole-vector zero masks and sign bits into the pair for its (constant) destination, and the
    // segment's end masks each pair once (vu1TurboStickyBits), so the per-FMAC lane masking is gone.
    // Every index is a constant, so the compiler keeps the pairs a segment uses in registers and
    // drops the rest. Pair 15 (all lanes) also takes the out-of-line results, already masked.
    struct Sticky
    {
        __m128 zero[16];
        __m128 sign[16];
        uint32_t slow;
        VU1_FORCEINLINE Sticky(__m128, __m128, uint32_t s)
            : zero{_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(),
                   _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(),
                   _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()},
              sign{_mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(),
                   _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(),
                   _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps(), _mm_setzero_ps()},
              slow(s)
        {
        }
    };
    // The lanes of the same set as vu1inl::unusual4fast (zero/denormal, FLT_MAX, exponent 255) in
    // three operations: the magnitude plus 0x00800001 is, as a signed number, below 0x01000001 exactly
    // for those (it wraps negative from FLT_MAX up). Checked on all 2^32 inputs.
    VU1_FORCEINLINE __m128i unusual3(__m128i b)
    {
        const __m128i t = _mm_add_epi32(_mm_and_si128(b, _mm_set1_epi32(0x7FFFFFFF)), _mm_set1_epi32(0x00800001));
        return _mm_cmpgt_epi32(_mm_set1_epi32(0x01000001), t);
    }
    // Its complement (the plain normal lanes), for code that collects lanes known to be fine.
    VU1_FORCEINLINE __m128i normal3(__m128i b)
    {
        const __m128i t = _mm_add_epi32(_mm_and_si128(b, _mm_set1_epi32(0x7FFFFFFF)), _mm_set1_epi32(0x00800001));
        return _mm_cmpgt_epi32(t, _mm_set1_epi32(0x01000000));
    }
}

// One FMAC of a turbo segment. WantMac: compute its MAC result into mac. WantCur: compute its current
// status bits (Z, S, U, O) into cur. Sticky bits always accumulate into st.
template <uint32_t I, bool WantMac, bool WantCur, bool Cold, class StickyT>
VU1_FORCEINLINE void vu1TurboFmacT(VU1Fast &v, StickyT &st, uint32_t &mac, uint32_t &cur);

// The inline version handles the common case. When a written lane has an unusual operand or result,
// the cold version (out of line) tries again with the operands normalized (an infinity or NaN acts
// as a signed FLT_MAX, as normalizeOperand makes it) and with a multiply-add whose rounded product
// cancelled acc to zero judged exactly; only what that cannot judge goes to the exact scalar code.
template <uint32_t I, bool WantMac, bool WantCur>
VU1_FORCEINLINE void vu1TurboFmac(VU1Fast &v, vu1turbo::Sticky &st, uint32_t &mac, uint32_t &cur)
{
    vu1TurboFmacT<I, WantMac, WantCur, false>(v, st, mac, cur);
}

namespace vu1turbo
{
    struct ColdOut
    {
        Sticky1 st;
        uint32_t mac, cur;
    };
}

// Returns its sticky results (fresh, already masked to the written lanes) and takes and returns
// mac/cur by value, so the hot code's accumulators never have their address taken.
template <uint32_t I, bool WantMac, bool WantCur>
VU1_NOINLINE vu1turbo::ColdOut vu1TurboFmacCold(VU1Fast &v, uint32_t mac, uint32_t cur)
{
    vu1turbo::Sticky1 st{_mm_setzero_ps(), _mm_setzero_ps(), 0u};
    vu1TurboFmacT<I, WantMac, WantCur, true>(v, st, mac, cur);
    return {st, mac, cur};
}

template <uint32_t I, bool WantMac, bool WantCur, bool Cold, class StickyT>
VU1_FORCEINLINE void vu1TurboFmacT(VU1Fast &v, StickyT &st, uint32_t &mac, uint32_t &cur)
{
    using namespace vu1turbo;
    constexpr FmacInfo info = fmacInfo(I);
    static_assert(info.kind != kNone, "not an FMAC");
    constexpr bool special = (I & 0x3Cu) == 0x3Cu;
    constexpr uint32_t dest = (I >> 21) & 0xFu;
    static_assert(dest != 0u, "an FMAC with no destination does nothing");
    static_assert(!(info.src == kOp && (dest & 1u)), "OPMULA/OPMSUB w takes the scalar path");
    constexpr uint32_t moveMask = vu1inl::kRev4[dest];
    constexpr uint32_t fs = (I >> 11) & 0x1Fu, ft = (I >> 16) & 0x1Fu, fd = (I >> 6) & 0x1Fu;
    VU1State &s = v.m_state;

    auto load = [](const float *p) -> __m128 {
        const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
        return _mm_castsi128_ps(Cold ? vu1inl::normalize4(b) : b);
    };
    __m128 vs = load(s.vf[fs]);
    __m128 right;
    if constexpr (info.src == kOp)
    {
        right = load(s.vf[ft]);
        vs = _mm_shuffle_ps(vs, vs, _MM_SHUFFLE(3, 0, 2, 1));
        right = _mm_shuffle_ps(right, right, _MM_SHUFFLE(3, 1, 0, 2));
    }
    else if constexpr (info.src == kQ)
        right = _mm_set1_ps(v.normalizeOperand(s.q));
    else if constexpr (info.src == kI)
        right = _mm_set1_ps(v.normalizeOperand(s.i));
    else
    {
        right = load(s.vf[ft]);
        if constexpr (info.src == kBc)
        {
            constexpr int sh = (I & 3u) == 0u ? 0x00 : (I & 3u) == 1u ? 0x55 : (I & 3u) == 2u ? 0xAA : 0xFF;
            right = _mm_shuffle_ps(right, right, sh);
        }
    }

    // Inline version: no operand checks. An infinity or NaN operand always makes the IEEE product
    // or sum an infinity or NaN in that lane (an infinity times zero is NaN; anything with a NaN is
    // NaN), which the result checks below flag, because a lane counts as an expected zero only where
    // the computed value really is zero. So the inline version flags exactly the lanes it did with
    // operand checks whenever the operands are finite, and every lane with a non-finite operand.
    // The cold version normalizes its operands (never infinities or NaNs) and keeps the old checks.
    __m128 result;
    __m128 zeroLanes;           // exact zero results
    __m128 productZero = _mm_setzero_ps();
    __m128 product = _mm_setzero_ps();
    __m128 signSrc;             // sign bits for the flags: the result's, or a cancelled sum's exact sign
    uint32_t extraMac = 0u, extraCur = 0u; // U/O bits of lanes resolved exactly (cold version)
    if constexpr (!Cold)
    {
        // Lanes known to be fine (a plain normal value, or an expected exact zero); the rest are unusual.
        __m128i ok;
        if constexpr (info.kind == kAdd || info.kind == kSub)
        {
            result = info.kind == kAdd ? _mm_add_ps(vs, right) : _mm_sub_ps(vs, right);
            const __m128i rb = _mm_castps_si128(result);
            const __m128 cancels = info.kind == kAdd ? _mm_cmpeq_ps(vs, _mm_xor_ps(right, _mm_set1_ps(-0.0f))) : _mm_cmpeq_ps(vs, right);
            const __m128i zero = _mm_and_si128(_mm_cmpeq_epi32(_mm_and_si128(rb, _mm_set1_epi32(0x7FFFFFFF)), _mm_setzero_si128()),
                                               _mm_castps_si128(cancels));
            ok = _mm_or_si128(zero, vu1turbo::normal3(rb));
            zeroLanes = _mm_castsi128_ps(zero);
            signSrc = result;
        }
        else
        {
            product = _mm_mul_ps(vs, right);
            // an operand is zero and the product really is zero (not an infinity times zero)
            productZero = _mm_and_ps(_mm_or_ps(_mm_cmpeq_ps(vs, _mm_setzero_ps()), _mm_cmpeq_ps(right, _mm_setzero_ps())),
                                     _mm_cmpeq_ps(product, _mm_setzero_ps()));
            const __m128i productOk = _mm_or_si128(_mm_castps_si128(productZero), vu1turbo::normal3(_mm_castps_si128(product)));
            if constexpr (info.kind == kMul)
            {
                result = product;
                ok = productOk;
                zeroLanes = productZero;
                signSrc = result;
            }
            else
            {
                const __m128 acc = load(s.acc);
                result = info.kind == kMadd ? _mm_add_ps(acc, product) : _mm_sub_ps(acc, product);
                const __m128 resultZero = _mm_and_ps(productZero, _mm_cmpeq_ps(acc, _mm_setzero_ps()));
                ok = _mm_and_si128(_mm_or_si128(_mm_castps_si128(resultZero), vu1turbo::normal3(_mm_castps_si128(result))), productOk);
                zeroLanes = resultZero;
                signSrc = result;
            }
        }
        if (__builtin_expect((static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(ok))) & moveMask) != moveMask, 0))
        {
            const vu1turbo::ColdOut o = vu1TurboFmacCold<I, WantMac, WantCur>(v, mac, cur);
            st.zero[15] = _mm_or_ps(st.zero[15], o.st.zero);
            st.sign[15] = _mm_or_ps(st.sign[15], o.st.sign);
            st.slow |= o.st.slow;
            mac = o.mac;
            cur = o.cur;
            return;
        }
    }
    else
    {
    __m128i unusual;
    if constexpr (info.kind == kAdd || info.kind == kSub)
    {
        result = info.kind == kAdd ? _mm_add_ps(vs, right) : _mm_sub_ps(vs, right);
        const __m128i rb = _mm_castps_si128(result);
        const __m128 cancels = info.kind == kAdd ? _mm_cmpeq_ps(vs, _mm_xor_ps(right, _mm_set1_ps(-0.0f))) : _mm_cmpeq_ps(vs, right);
        const __m128i zero = _mm_and_si128(_mm_cmpeq_epi32(_mm_and_si128(rb, _mm_set1_epi32(0x7FFFFFFF)), _mm_setzero_si128()),
                                           _mm_castps_si128(cancels));
        unusual = _mm_andnot_si128(zero, vu1inl::unusual4fast(rb));
        zeroLanes = _mm_castsi128_ps(zero);
        signSrc = result;
    }
    else
    {
        product = _mm_mul_ps(vs, right);
        productZero = _mm_or_ps(_mm_cmpeq_ps(vs, _mm_setzero_ps()), _mm_cmpeq_ps(right, _mm_setzero_ps()));
        const __m128i productUnusual = _mm_andnot_si128(_mm_castps_si128(productZero), vu1inl::unusual4fast(_mm_castps_si128(product)));
        if constexpr (info.kind == kMul)
        {
            result = product;
            unusual = productUnusual;
            zeroLanes = productZero;
            signSrc = result;
        }
        else
        {
            const __m128 acc = load(s.acc);
            result = info.kind == kMadd ? _mm_add_ps(acc, product) : _mm_sub_ps(acc, product);
            const __m128 resultZero = _mm_and_ps(productZero, _mm_cmpeq_ps(acc, _mm_setzero_ps()));
            unusual = _mm_or_si128(_mm_andnot_si128(_mm_castps_si128(resultZero), vu1inl::unusual4fast(_mm_castps_si128(result))), productUnusual);
            zeroLanes = resultZero;
            signSrc = result;
            if constexpr (Cold)
            {
                // a zero from a normal product cancelling acc: judged exactly (vu1inl::cancelledSumFlags)
                const __m128i cancel = _mm_andnot_si128(
                    _mm_or_si128(_mm_castps_si128(resultZero), productUnusual),
                    _mm_cmpeq_epi32(_mm_and_si128(_mm_castps_si128(result), _mm_set1_epi32(0x7FFFFFFF)), _mm_setzero_si128()));
                const uint32_t cancelBits = static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(cancel))) & moveMask;
                uint32_t cz = 0u, cs = 0u;
                if (cancelBits != 0u && vu1inl::cancelledSumFlags<info.kind == kMadd>(acc, vs, right, cancelBits, cz, cs))
                {
                    unusual = _mm_andnot_si128(cancel, unusual);
                    zeroLanes = _mm_or_ps(zeroLanes, vu1inl::bitsToMask(cz));
                    signSrc = _mm_or_ps(_mm_andnot_ps(vu1inl::bitsToMask(cancelBits), result), vu1inl::bitsToMask(cs));
                }
            }
        }
    }
    if (const uint32_t ub = static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(unusual))) & moveMask; ub != 0u)
    {
        // s3recomp: judge those lanes exactly here (resolveExactLanes) when it can.
        alignas(16) float vsA[4], rA[4], accA[4], pA[4], resA[4];
        _mm_store_ps(vsA, vs);
        _mm_store_ps(rA, right);
        _mm_store_ps(pA, product);
        _mm_store_ps(resA, result);
        if constexpr (info.kind == kMadd || info.kind == kMsub)
            _mm_store_ps(accA, load(s.acc));
        uint32_t fl[4] = {0u, 0u, 0u, 0u};
        uint32_t productSticky = 0u;
        if (vu1inl::resolveExactLanes(info.kind == kAdd ? 0 : info.kind == kSub ? 1 : info.kind == kMul ? 2 : info.kind == kMadd ? 3 : 4, vsA, rA, accA, pA, resA, ub, fl, productSticky))
        {
            const __m128i ubm = _mm_castps_si128(vu1inl::bitsToMask(ub));
            const uint32_t zb = (fl[0] & 1u) | ((fl[1] & 1u) << 1) | ((fl[2] & 1u) << 2) | ((fl[3] & 1u) << 3);
            const uint32_t sb = ((fl[0] >> 1) & 1u) | (((fl[1] >> 1) & 1u) << 1) | (((fl[2] >> 1) & 1u) << 2) | (((fl[3] >> 1) & 1u) << 3);
            const uint32_t uBits = ((fl[0] >> 2) & 1u) | (((fl[1] >> 2) & 1u) << 1) | (((fl[2] >> 2) & 1u) << 2) | (((fl[3] >> 2) & 1u) << 3);
            const uint32_t oBits = ((fl[0] >> 3) & 1u) | (((fl[1] >> 3) & 1u) << 1) | (((fl[2] >> 3) & 1u) << 2) | (((fl[3] >> 3) & 1u) << 3);
            result = _mm_load_ps(resA);
            zeroLanes = _mm_or_ps(_mm_andnot_ps(_mm_castsi128_ps(ubm), zeroLanes), vu1inl::bitsToMask(zb));
            signSrc = _mm_or_ps(_mm_andnot_ps(_mm_castsi128_ps(ubm), signSrc), vu1inl::bitsToMask(sb));
            extraMac = (static_cast<uint32_t>(vu1inl::kRev4[uBits]) << 8) | (static_cast<uint32_t>(vu1inl::kRev4[oBits]) << 12);
            extraCur = (uBits ? 0x4u : 0u) | (oBits ? 0x8u : 0u);
            st.slow |= extraCur | productSticky;
        }
        else
        {
        v.turboUpperSlow(I);
        if (v.m_capValid)
        {
            st.slow |= (v.m_capStatus & 0xFu) | v.m_capSticky;
            if constexpr (WantMac)
                mac = v.m_capMac;
            if constexpr (WantCur)
                cur = v.m_capStatus & 0xFu;
        }
        return;
        }
    }
    }
    float *dst = special ? s.acc : s.vf[fd];
    const __m128 lm = _mm_castsi128_ps(_mm_set_epi32((dest & 1u) ? -1 : 0, (dest & 2u) ? -1 : 0, (dest & 4u) ? -1 : 0, (dest & 8u) ? -1 : 0));
    vu1inl::st4<dest>(dst, result); // typed float stores (see vu1inl::st4)
    if constexpr (Cold)
    {
        st.zero = _mm_or_ps(st.zero, _mm_and_ps(zeroLanes, lm));
        st.sign = _mm_or_ps(st.sign, _mm_and_ps(signSrc, lm));
        if constexpr (info.kind == kMadd || info.kind == kMsub)
        {
            // extra sticky bits: a zero product (Z) and a negative product (S) in a written lane
            st.zero = _mm_or_ps(st.zero, _mm_and_ps(productZero, lm));
            st.sign = _mm_or_ps(st.sign, _mm_and_ps(product, lm));
        }
    }
    else
    {
        // whole vectors into this destination's pair; vu1TurboStickyBits masks each pair once
        if constexpr (info.kind == kMadd || info.kind == kMsub)
        {
            st.zero[dest] = _mm_or_ps(st.zero[dest], productZero); // zeroLanes (resultZero) is a subset of productZero
            st.sign[dest] = _mm_or_ps(st.sign[dest], _mm_or_ps(signSrc, product));
        }
        else
        {
            st.zero[dest] = _mm_or_ps(st.zero[dest], zeroLanes);
            st.sign[dest] = _mm_or_ps(st.sign[dest], signSrc);
        }
    }
    if constexpr (WantMac || WantCur)
    {
        const uint32_t zeros = static_cast<uint32_t>(_mm_movemask_ps(zeroLanes)) & moveMask;
        const uint32_t signs = static_cast<uint32_t>(_mm_movemask_ps(signSrc)) & moveMask;
        if constexpr (WantMac)
            mac = static_cast<uint32_t>(vu1inl::kRev4[zeros]) | (static_cast<uint32_t>(vu1inl::kRev4[signs]) << 4) | (Cold ? extraMac : 0u);
        if constexpr (WantCur)
            cur = (zeros ? 0x1u : 0u) | (signs ? 0x2u : 0u) | (Cold ? extraCur : 0u);
    }
}

// s3recomp: register-cached turbo code. The generator keeps the VF registers and ACC a turbo segment
// uses in locals (host registers) and writes them back at the segment's end and before anything out of
// line that reads them, so the per-FMAC loads and stores of the register file are gone. These helpers
// take and return register values instead of going through v.m_state. The arithmetic and the flag
// results are those of the inline version of vu1TurboFmacT; an unusual lane writes the operands back,
// runs the same out-of-line code (vu1TurboFmacCold, which works on v.m_state) and takes its result.
namespace vu1turbo
{
    template <uint32_t Dest>
    VU1_FORCEINLINE __m128 blendDest(__m128 old, __m128 x)
    {
        if constexpr (Dest == 0xFu)
            return x;
        else
            return _mm_blend_ps(old, x, ((Dest & 8u) ? 1 : 0) | ((Dest & 4u) ? 2 : 0) | ((Dest & 2u) ? 4 : 0) | ((Dest & 1u) ? 8 : 0));
    }
    // LQ/LQI/LQD: the quadword at addr (a multiple of 16 inside VU data memory), as applyDest copies it.
    VU1_FORCEINLINE __m128 lqLoad(const uint8_t *data, uint32_t addr)
    {
        __m128 m;
        std::memcpy(&m, data + addr, 16);
        return m;
    }
    // SQ/SQI/SQD: the same store as execLowerInl (queueStore).
    template <uint32_t Dest>
    VU1_FORCEINLINE void sqStore(VU1Fast &v, uint32_t addr, __m128 x)
    {
        alignas(16) uint32_t words[4];
        _mm_store_si128(reinterpret_cast<__m128i *>(words), _mm_castps_si128(x));
        v.queueStore(addr, words, static_cast<uint8_t>(Dest));
    }
}

template <uint32_t I, bool WantMac, bool WantCur>
VU1_FORCEINLINE void vu1TurboFmacL(VU1Fast &v, vu1turbo::Sticky &st, uint32_t &mac, uint32_t &cur, __m128 &dst,
                                   const __m128 vsIn, const __m128 vtIn, const __m128 accIn)
{
    using namespace vu1turbo;
    constexpr FmacInfo info = fmacInfo(I);
    static_assert(info.kind != kNone, "not an FMAC");
    constexpr bool special = (I & 0x3Cu) == 0x3Cu;
    constexpr uint32_t dest = (I >> 21) & 0xFu;
    static_assert(dest != 0u, "an FMAC with no destination does nothing");
    static_assert(!(info.src == kOp && (dest & 1u)), "OPMULA/OPMSUB w takes the scalar path");
    constexpr uint32_t moveMask = vu1inl::kRev4[dest];
    constexpr uint32_t fs = (I >> 11) & 0x1Fu, ft = (I >> 16) & 0x1Fu, fd = (I >> 6) & 0x1Fu;
    constexpr bool readsVt = info.src == kVt || info.src == kBc || info.src == kOp;
    constexpr bool readsAcc = info.kind == kMadd || info.kind == kMsub;

    __m128 vs = vsIn;
    __m128 right;
    if constexpr (info.src == kOp)
    {
        right = vtIn;
        vs = _mm_shuffle_ps(vs, vs, _MM_SHUFFLE(3, 0, 2, 1));
        right = _mm_shuffle_ps(right, right, _MM_SHUFFLE(3, 1, 0, 2));
    }
    else if constexpr (info.src == kQ)
        right = _mm_set1_ps(v.normalizeOperand(v.m_state.q));
    else if constexpr (info.src == kI)
        right = _mm_set1_ps(v.normalizeOperand(v.m_state.i));
    else
    {
        right = vtIn;
        if constexpr (info.src == kBc)
        {
            constexpr int sh = (I & 3u) == 0u ? 0x00 : (I & 3u) == 1u ? 0x55 : (I & 3u) == 2u ? 0xAA : 0xFF;
            right = _mm_shuffle_ps(right, right, sh);
        }
    }

    __m128 result, zeroLanes, signSrc;
    __m128 productZero = _mm_setzero_ps();
    __m128 product = _mm_setzero_ps();
    __m128i ok;
    if constexpr (info.kind == kAdd || info.kind == kSub)
    {
        result = info.kind == kAdd ? _mm_add_ps(vs, right) : _mm_sub_ps(vs, right);
        const __m128i rb = _mm_castps_si128(result);
        const __m128 cancels = info.kind == kAdd ? _mm_cmpeq_ps(vs, _mm_xor_ps(right, _mm_set1_ps(-0.0f))) : _mm_cmpeq_ps(vs, right);
        const __m128i zero = _mm_and_si128(_mm_cmpeq_epi32(_mm_and_si128(rb, _mm_set1_epi32(0x7FFFFFFF)), _mm_setzero_si128()),
                                           _mm_castps_si128(cancels));
        ok = _mm_or_si128(zero, normal3(rb));
        zeroLanes = _mm_castsi128_ps(zero);
        signSrc = result;
    }
    else
    {
        product = _mm_mul_ps(vs, right);
        productZero = _mm_and_ps(_mm_or_ps(_mm_cmpeq_ps(vs, _mm_setzero_ps()), _mm_cmpeq_ps(right, _mm_setzero_ps())),
                                 _mm_cmpeq_ps(product, _mm_setzero_ps()));
        const __m128i productOk = _mm_or_si128(_mm_castps_si128(productZero), normal3(_mm_castps_si128(product)));
        if constexpr (info.kind == kMul)
        {
            result = product;
            ok = productOk;
            zeroLanes = productZero;
            signSrc = result;
        }
        else
        {
            const __m128 acc = accIn;
            result = info.kind == kMadd ? _mm_add_ps(acc, product) : _mm_sub_ps(acc, product);
            const __m128 resultZero = _mm_and_ps(productZero, _mm_cmpeq_ps(acc, _mm_setzero_ps()));
            ok = _mm_and_si128(_mm_or_si128(_mm_castps_si128(resultZero), normal3(_mm_castps_si128(result))), productOk);
            zeroLanes = resultZero;
            signSrc = result;
        }
    }
    if (__builtin_expect((static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(ok))) & moveMask) != moveMask, 0))
    {
        VU1State &s = v.m_state;
        vu1inl::st4<0xFu>(s.vf[fs], vsIn);
        if constexpr (readsVt)
            vu1inl::st4<0xFu>(s.vf[ft], vtIn);
        if constexpr (readsAcc)
            vu1inl::st4<0xFu>(s.acc, accIn);
        float *const out = special ? s.acc : s.vf[fd];
        if constexpr (dest != 0xFu)
            vu1inl::st4<0xFu>(out, dst);
        const ColdOut o = vu1TurboFmacCold<I, WantMac, WantCur>(v, mac, cur);
        st.zero[15] = _mm_or_ps(st.zero[15], o.st.zero);
        st.sign[15] = _mm_or_ps(st.sign[15], o.st.sign);
        st.slow |= o.st.slow;
        mac = o.mac;
        cur = o.cur;
        dst = vu1inl::ld4(out);
        return;
    }
    dst = blendDest<dest>(dst, result);
    if constexpr (info.kind == kMadd || info.kind == kMsub)
    {
        st.zero[dest] = _mm_or_ps(st.zero[dest], productZero);
        st.sign[dest] = _mm_or_ps(st.sign[dest], _mm_or_ps(signSrc, product));
    }
    else
    {
        st.zero[dest] = _mm_or_ps(st.zero[dest], zeroLanes);
        st.sign[dest] = _mm_or_ps(st.sign[dest], signSrc);
    }
    if constexpr (WantMac || WantCur)
    {
        const uint32_t zeros = static_cast<uint32_t>(_mm_movemask_ps(zeroLanes)) & moveMask;
        const uint32_t signs = static_cast<uint32_t>(_mm_movemask_ps(signSrc)) & moveMask;
        if constexpr (WantMac)
            mac = static_cast<uint32_t>(vu1inl::kRev4[zeros]) | (static_cast<uint32_t>(vu1inl::kRev4[signs]) << 4);
        if constexpr (WantCur)
            cur = (zeros ? 0x1u : 0u) | (signs ? 0x2u : 0u);
    }
}

// CLIP's judgement bits from register values (vu1TurboClipBits on locals).
VU1_FORCEINLINE uint32_t vu1TurboClipBitsL(__m128 fsv, __m128 ftv)
{
    const uint32_t wBits = static_cast<uint32_t>(_mm_extract_ps(ftv, 3));
    const int32_t limit = (wBits & 0x7F800000u) != 0u ? static_cast<int32_t>(wBits & 0x7FFFFFFFu) : 0x007FFFFF;
    const __m128i bits = _mm_castps_si128(fsv);
    const __m128i lim = _mm_set1_epi32(limit);
    const uint32_t pos = static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpgt_epi32(bits, lim))));
    const uint32_t neg = static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(
        _mm_cmpgt_epi32(_mm_xor_si128(bits, _mm_set1_epi32(static_cast<int>(0x80000000u))), lim))));
    return (pos & 1u) | ((neg & 1u) << 1) | ((pos & 2u) << 1) | ((neg & 2u) << 2) | ((pos & 4u) << 2) | ((neg & 4u) << 3);
}

// The sticky bits a segment's FMACs set (bits Z, S, U, O of the status flag before the << 6).
VU1_FORCEINLINE uint32_t vu1TurboStickyBits(const vu1turbo::Sticky &st)
{
    // constant indices only (no loop), so the accumulators can live in registers
    __m128 z = st.zero[15], sg = st.sign[15];
#define VU1_TURBO_STICKY_PAIR(d)                                                                                         \
    {                                                                                                                    \
        const __m128 lm = _mm_castsi128_ps(_mm_set_epi32(((d) & 1) ? -1 : 0, ((d) & 2) ? -1 : 0, ((d) & 4) ? -1 : 0, ((d) & 8) ? -1 : 0)); \
        z = _mm_or_ps(z, _mm_and_ps(st.zero[d], lm));                                                                    \
        sg = _mm_or_ps(sg, _mm_and_ps(st.sign[d], lm));                                                                  \
    }
    VU1_TURBO_STICKY_PAIR(1) VU1_TURBO_STICKY_PAIR(2) VU1_TURBO_STICKY_PAIR(3) VU1_TURBO_STICKY_PAIR(4)
    VU1_TURBO_STICKY_PAIR(5) VU1_TURBO_STICKY_PAIR(6) VU1_TURBO_STICKY_PAIR(7) VU1_TURBO_STICKY_PAIR(8)
    VU1_TURBO_STICKY_PAIR(9) VU1_TURBO_STICKY_PAIR(10) VU1_TURBO_STICKY_PAIR(11) VU1_TURBO_STICKY_PAIR(12)
    VU1_TURBO_STICKY_PAIR(13) VU1_TURBO_STICKY_PAIR(14)
#undef VU1_TURBO_STICKY_PAIR
    return st.slow | (_mm_movemask_ps(z) ? 0x1u : 0u) | (_mm_movemask_ps(sg) ? 0x2u : 0u);
}

// CLIP's six judgement bits, as miscSimdInl computes them.
template <uint32_t I>
VU1_FORCEINLINE uint32_t vu1TurboClipBits(VU1Fast &v)
{
    constexpr uint32_t fs = (I >> 11) & 0x1Fu, ft = (I >> 16) & 0x1Fu;
    uint32_t wBits = 0u;
    std::memcpy(&wBits, &v.m_state.vf[ft][3], sizeof(wBits));
    const int32_t limit = (wBits & 0x7F800000u) != 0u ? static_cast<int32_t>(wBits & 0x7FFFFFFFu) : 0x007FFFFF;
    const __m128i bits = _mm_loadu_si128(reinterpret_cast<const __m128i *>(v.m_state.vf[fs]));
    const __m128i lim = _mm_set1_epi32(limit);
    const uint32_t pos = static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpgt_epi32(bits, lim))));
    const uint32_t neg = static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(
        _mm_cmpgt_epi32(_mm_xor_si128(bits, _mm_set1_epi32(static_cast<int>(0x80000000u))), lim))));
    return (pos & 1u) | ((neg & 1u) << 1) | ((pos & 2u) << 1) | ((neg & 2u) << 2) | ((pos & 4u) << 2) | ((neg & 4u) << 3);
}

#endif
