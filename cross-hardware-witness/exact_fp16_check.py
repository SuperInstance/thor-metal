# exact_fp16_check.py — cross-hardware exact-arithmetic witness for NVFP4 GEMM.
# Pure Python 3 (stdlib only). Reads dump/ (meta.txt, A_packed.bin, A_scale.f32,
# B_packed.bin, B_scale.f32, D_gpu.f16) and computes D EXACTLY with integers:
#   ea=2*e2m1(code) in Z ; sa512=512*ue4m3(scale) in Z (scale f32 is an exact dyadic)
#   a*sa = ea*sa512/2^10 ; product term = (ea*sa512)*(eb*sb512)/2^20 ; D = alpha * S_int / 2^20
# Then correctly rounds to FP16 (round-half-even, exact Fraction math) and bit-compares vs GPU.
import json, math, struct, sys, hashlib, time
from fractions import Fraction
from array import array

EA = [0,1,2,3,4,6,8,12]
def nib2i(b, k):  # low nibble = even k
    c = (b & 0x0f) if (k % 2 == 0) else (b >> 4)
    v = EA[c & 7]
    return -v if (c & 8) else v

def rher(x: Fraction) -> int:  # round half to even integer
    fl = x.numerator // x.denominator
    rem = x - fl
    if rem > Fraction(1,2): return fl+1
    if rem < Fraction(1,2): return fl
    return fl if fl % 2 == 0 else fl+1

def to_fp16_bits(fr: Fraction) -> int:
    if fr == 0: return 0
    sign = 0x8000 if fr < 0 else 0
    f = abs(fr)
    e = f.numerator.bit_length() - f.denominator.bit_length()
    while Fraction(2)**e > f: e -= 1
    while Fraction(2)**(e+1) <= f: e += 1
    if e < -14:
        m = rher(f * (1 << 24))
        if m == 0: return sign
        if m >= 1024: return sign | 0x400
        return sign | m
    m = rher(f / Fraction(2)**e * (1 << 10))
    if m == 2048: m, e = 1024, e+1
    if e > 15: return sign | 0x7C00
    return sign | ((e+15) << 10) | (m - 1024)

def fp16_to_float(bits):
    return struct.unpack('<e', struct.pack('<H', bits))[0]

def ulp_dist(a, b):
    ia = -(a & 0x7fff) if (a & 0x8000) else (0x8000 + a)
    ib = -(b & 0x7fff) if (b & 0x8000) else (0x8000 + b)
    return abs(ia - ib)

def main(machine, d='dump', out='exact_result.json'):
    t0 = time.time()
    M, N, K = (0, 0, 0); gs = 0.0
    with open(d+'/meta.txt') as f:
        p = f.read().split(); M, N, K = int(p[0]), int(p[1]), int(p[2]); gs = float(p[3]); gs_bits = int(p[4],16)
    gsF = Fraction(struct.unpack('<f', struct.pack('<I', gs_bits))[0])
    Ab = open(d+'/A_packed.bin','rb').read()
    Bb = open(d+'/B_packed.bin','rb').read()
    As = array('f'); As.fromfile(open(d+'/A_scale.f32','rb'), M*K//16)
    Bs = array('f'); Bs.fromfile(open(d+'/B_scale.f32','rb'), N*K//16)
    Dg = array('H'); Dg.fromfile(open(d+'/D_gpu.f16','rb'), M*N)
    # combined integer operands a_int = ea * sa512
    def rows(packed, scales, R):
        out = []
        for r in range(R):
            row = [0]*K
            base = r*(K//2)
            for k in range(K):
                sa = int(round(scales[r*(K//16) + (k>>4)] * 512))
                row[k] = nib2i(packed[base + (k>>1)], k) * sa
            out.append(row)
        return out
    AR = rows(Ab, As, M)
    BR = rows(Bb, Bs, N)
    exact_bits = []
    mism = 0; maxu = 0; ulps = []
    witnesses = []
    for n in range(N):
        br = BR[n]
        for m in range(M):
            S = sum(a*b for a, b in zip(AR[m], br))
            E = gsF * Fraction(S, 1 << 20)
            eb = to_fp16_bits(E)
            exact_bits.append(eb)
    # compare vs GPU
    for n in range(N):
        for m in range(M):
            i = m + n*M  # D is (M,N) col-major storage = D[m + n*M]
            gb, xb = Dg[i], exact_bits[i]
            if gb != xb:
                mism += 1
                u = ulp_dist(gb, xb)
                ulps.append(u); maxu = max(maxu, u)
                if len(witnesses) < 10:
                    witnesses.append({"m": m, "n": n, "gpu": fp16_to_float(gb), "exact": fp16_to_float(xb), "ulps": u})
            else:
                ulps.append(0)
    eb_bytes = struct.pack('<%dH' % len(exact_bits), *exact_bits)
    res = {
        "machine": machine, "python": sys.version.split()[0], "M": M, "N": N, "K": K,
        "gscale_bits": hex(gs_bits),
        "sha256_D_gpu": hashlib.sha256(open(d+'/D_gpu.f16','rb').read()).hexdigest(),
        "sha256_D_exact": hashlib.sha256(eb_bytes).hexdigest(),
        "outputs": len(exact_bits), "bit_mismatches": mism, "max_ulp_fp16": maxu,
        "mean_ulp": sum(ulps)/len(ulps),
        "witnesses": witnesses, "wall_s": round(time.time()-t0, 2),
    }
    open(out, 'w').write(json.dumps(res, indent=1)+'\n')
    print(json.dumps(res, indent=1))

if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'unknown',
         sys.argv[2] if len(sys.argv) > 2 else 'dump',
         sys.argv[3] if len(sys.argv) > 3 else 'exact_result.json')
