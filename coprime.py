import numpy as np
import pyopencl as cl
import pyopencl.array as cl_array
from pyvkfft.opencl import VkFFTApp
from math import gcd
import random
import wave
import os
import time
from fractions import Fraction
from collections import defaultdict
import math


# ---------------------------- CONFIG --------------------------------
N = 767189
sample_rate = 778000
num_samples = 16777216
amplitude = 0.8
duration = num_samples / sample_rate
max_trials = 100

phase_scales_to_try = [1225, 2450, 3675, 5000]
# phase_scales_to_try = [1536, 1600, 1680, 1728, 1792, 1875, 1920, 2000, 2048, 2160,
# 2304, 2400, 2688, 3000, 3072, 3200, 3360, 3456, 3600, 3840,
# 4096, 4200, 4320, 4480, 4608, 4752, 4800, 4860, 4900, 4992]
global_r_candidates = []

# ---------------------------- SETUP --------------------------------
try:
    ctx = cl.create_some_context(interactive=False)
    queue = cl.CommandQueue(ctx)
    mf = cl.mem_flags
    global_fft_app = None
except Exception as e:
    print(f"Error setting up OpenCL context: {e}")
    exit(1)

# ---------------------------- GPU KERNEL ---------------------------
kernel_src = """
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#define NUM_LIMBS 4      // 4×64 bit = 256 bits
#define QBITS 64         // extra fixed-point precision bits

// ----------------------------------------------------------------------
//  Utility helpers (unchanged or slightly cleaned)
// ----------------------------------------------------------------------
inline void mp_zero(ulong* a){ for(int i=0;i<NUM_LIMBS;i++) a[i]=0UL; }
inline void mp_copy(ulong* d,const ulong* s){ for(int i=0;i<NUM_LIMBS;i++) d[i]=s[i]; }

// branch-free comparison: returns mask 0 or 0
inline ulong mp_ge_mask(const ulong* a,const ulong* b){
    for(int i=0;i<NUM_LIMBS;i++){
        if(a[i]>b[i]) return (ulong)~0UL;
        if(a[i]<b[i]) return 0UL;
    }
    return (ulong)~0UL;
}

// conditional subtract (branchless)
inline void mp_cond_sub(ulong* x,const ulong* N){
    ulong mask = mp_ge_mask(x,N);
    ulong borrow = 0UL;
    for(int i=NUM_LIMBS-1;i>=0;--i){
        ulong ni = N[i] & mask;
        ulong tmp = x[i] - ni - borrow;
        borrow   = (x[i] < ni + borrow);
        x[i]     = tmp;
    }
}

// ----------------------------------------------------------------------
//  256-bit Montgomery modular multiply
//  res = (a*b*R) mod N,  R = 2256
// ----------------------------------------------------------------------
inline void mont_mul(ulong* res,
                     const ulong* a,
                     const ulong* b,
                     const ulong* N,
                     const ulong Ninv)
{
    ulong t[NUM_LIMBS*2];
    mp_zero(t);

    // schoolbook multiply a*b into t[8]
    for(int i=NUM_LIMBS-1;i>=0;--i){
        ulong carry = 0UL;
        for(int j=NUM_LIMBS-1;j>=0;--j){
            int k = i+j+1;
            ulong lo = a[i]*b[j];
            ulong hi = mul_hi(a[i],b[j]);
            ulong sum = t[k] + lo + carry;
            carry = (sum < lo);
            t[k] = sum;
            t[k-1] += hi + carry;
        }
    }

    // Montgomery reduction
    for(int i=NUM_LIMBS-1;i>=0;--i){
        ulong m = t[NUM_LIMBS+i]*Ninv;
        ulong carry = 0UL;
        for(int j=NUM_LIMBS-1;j>=0;--j){
            int k = i+j+1;
            ulong lo = m*N[j];
            ulong hi = mul_hi(m,N[j]);
            ulong sum = t[k] + lo + carry;
            carry = (sum < lo);
            t[k] = sum;
            t[k-1] += hi + carry;
        }
    }

    // upper half is provisional result
    for(int i=0;i<NUM_LIMBS;i++) res[i] = t[i];
    mp_cond_sub(res,N);
}

// ----------------------------------------------------------------------
//  Modular exponentiation  phase encoding kernel
// ----------------------------------------------------------------------
__kernel void modular_audio_complex_256(
    __global double2 *out,
    __global const ulong *a_limbs,   // SoA layout: limb-major
    __constant const ulong *N_limbs,
    __constant const ulong *Ninv_ptr,
    const double amp,
    const double scale)
{
    const int gid = get_global_id(0);
    const int total = get_global_size(0);

    // Load modulus and constants once
    ulong N[NUM_LIMBS];
    for(int i=0;i<NUM_LIMBS;i++) N[i]=N_limbs[i];
    const ulong Ninv = *Ninv_ptr;

    // Load base (SoA layout)
    ulong base[NUM_LIMBS];
    for(int i=0;i<NUM_LIMBS;i++)
        base[i]=a_limbs[i*total + gid];

    ulong result[NUM_LIMBS]; mp_zero(result); result[NUM_LIMBS-1]=1UL;

    ulong exp = (ulong)gid;
    while(exp>0UL){
        if(exp & 1UL) mont_mul(result,result,base,N,Ninv);
        mont_mul(base,base,base,N,Ninv);
        exp >>= 1;
    }

    // ------------------------------------------------------------------
    // Fixed-point phase encoding (64 bit fraction) using single-precision
    // ------------------------------------------------------------------
    ulong shifted[NUM_LIMBS]; mp_copy(shifted,result);
    for(int s=0;s<QBITS;s++){
        // left-shift by 1 mod N
        ulong carry=0UL;
        for(int i=NUM_LIMBS-1;i>=0;--i){
            ulong next=(shifted[i]>>63)&1UL;
            ulong tmp=(shifted[i]<<1)|carry;
            shifted[i]=tmp; carry=next;
        }
        mp_cond_sub(shifted,N);
    }

    // fractional conversion (float math  double)
    // --- High-precision fractional conversion (double math)
    double hi_r = (double)shifted[NUM_LIMBS-2];
    double lo_r = (double)shifted[NUM_LIMBS-1] / 18446744073709551616.0;
    double hi_N = (double)N[NUM_LIMBS-2];
    double lo_N = (double)N[NUM_LIMBS-1] / 18446744073709551616.0;

    double r_comb = hi_r * 18446744073709551616.0 + shifted[NUM_LIMBS-1];
    double N_comb = hi_N * 18446744073709551616.0 + N[NUM_LIMBS-1];
    double frac = fmod(r_comb / N_comb, 1.0);
    
    double phase = 6.283185307179586 * frac * scale;
    out[gid].x = amp * cos(phase);
    out[gid].y = amp * sin(phase);
}

"""

# -------------------------------------------------------------------
# Correct Ninv computation
Ninv = (-pow(int(N) & 0xFFFFFFFFFFFFFFFF, -1, 1 << 64)) & 0xFFFFFFFFFFFFFFFF
Ninv_np = np.array([Ninv], dtype=np.uint64)
Ninv_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=Ninv_np)

prog = cl.Program(ctx, kernel_src).build()
modular_kernel = cl.Kernel(prog, "modular_audio_complex_256")

# ---------------------------- HELPERS ------------------------------
def to_limbs_64(x, num_limbs=4):
    limbs = np.zeros(num_limbs, dtype=np.uint64)
    for i in range(num_limbs):
        # store most significant limb first
        limbs[num_limbs - 1 - i] = (x >> (64 * i)) & 0xFFFFFFFFFFFFFFFF
    return limbs

def generate_coprime_base(N):
    while True:
        a = random.randrange(2, N - 1)
        if gcd(a, N) == 1:
            return a

def run_gpu_signal(a, phase_scale):
    out_buf = cl_array.empty(queue, num_samples, dtype=np.complex128)

    # pack into 4×64-bit limb arrays
    a_limbs = np.tile(to_limbs_64(a), (num_samples, 1)).T.copy()
    N_limbs = to_limbs_64(N)

    a_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=a_limbs)
    N_buf = cl.Buffer(ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=N_limbs)

    # Correct kernel args
    modular_kernel.set_args(
        out_buf.data,
        a_buf,
        N_buf,
        Ninv_buf,
        np.float64(amplitude),
        np.float64(phase_scale)
    )

    local_size = 64
    global_size = ((num_samples + local_size - 1) // local_size) * local_size
    event = cl.enqueue_nd_range_kernel(queue, modular_kernel, (global_size,), (local_size,))
    return out_buf, event

def try_fft(signal_gpu, kernel_event=None):
    global global_fft_app
    if kernel_event is not None:
        kernel_event.wait()

    if global_fft_app is None:
        global_fft_app = VkFFTApp(signal_gpu.shape, dtype=np.complex128, queue=queue)

    # Fetch data and normalize
    signal_host = signal_gpu.get().astype(np.complex128)
    signal_host /= np.max(np.abs(signal_host))

    # Upload and FFT
    signal_gpu_norm = cl_array.to_device(queue, signal_host)
    fft_result_gpu = global_fft_app.fft(signal_gpu_norm)

    freq_data = np.abs(fft_result_gpu.get())
    return freq_data, True

def parabolic_peak_refine(Mm1, M0, Mp1, f0, df):
    """3-point parabolic interpolation around a magnitude peak.
    Mm1, M0, Mp1 are magnitudes at bins (b-1, b, b+1). f0 is bin-center freq; df is bin spacing."""
    denom = (Mm1 - 2*M0 + Mp1)
    if denom == 0:
        return f0
    delta = 0.5 * (Mm1 - Mp1) / denom  # sub-bin shift (in bins)
    return f0 + delta * df

def cf_best_ratio(x, max_den=500_000_000):
    """Best rational approximation k/r to x with denominator <= max_den."""
    frac = Fraction(x).limit_denominator(max_den)
    return frac.numerator, frac.denominator, frac  # (k, r, k/r)

def phase_diff_freq(x, Fs, assume_complex=False, tapers=1):
    """
    High-precision single-tone frequency estimate.
    x: 1D array (real or complex). If real, we make it analytic via Hilbert.
    Fs: sample rate (Hz)
    assume_complex: set True if x is already complex baseband
    tapers: 1 (default) or 3 (simple multi-taper for leakage robustness)
    """
    x = np.asarray(x)
    if not assume_complex:
        # Analytic signal (fast Hilbert via rfft/irfft); avoids π/2 bias in real tones
        X = np.fft.rfft(x)
        h = np.zeros_like(X, dtype=float)
        h[0] = 1.0
        if len(X) % 2 == 0:  # Nyquist
            h[-1] = 1.0
            h[1:-1] = 2.0
        else:
            h[1:] = 2.0
        xa = np.fft.irfft(X * h, n=len(x))
    else:
        xa = x.astype(np.complex128, copy=False)

    def one_taper(z):
        # core estimator: arg(sum z[n+1] * conj(z[n]))
        s = np.vdot(z[:-1], z[1:])  # conj(z[:-1]) @ z[1:]
        return np.angle(s)

    if tapers == 1:
        omega_hat = one_taper(xa)
    else:
        # simple 3-taper (rect, sin, sin^2) for leakage; weight by power
        n = np.arange(len(xa))
        tap_set = [np.ones_like(xa),
                   np.sin(np.pi*(n+0.5)/len(xa)),
                   np.sin(np.pi*(n+0.5)/len(xa))**2]
        omegas, weights = [], []
        for w in tap_set:
            z = xa * w
            omegas.append(one_taper(z))
            weights.append(np.vdot(z, z).real + 1e-12)
        omega_hat = np.angle(np.sum([w*np.exp(1j*om) for om,w in zip(omegas,weights)]))
    f_hat = omega_hat * Fs / (2*np.pi)
    return f_hat

def r_candidates_from_frequency(f, scale, max_den=50_000_000, harmonics=(1,2,3,4,5)):
    """
    Map a dominant frequency f to a small set of plausible period denominators r,
    assuming f/scale ≈ k/r for small-ish k. Uses CF with a denominator cap.
    Returns a sorted list of unique r values.
    """
    cand = set()

    # Raw ratio
    k, r, _ = cf_best_ratio(f/scale, max_den=max_den)
    cand.add(r)

    # Consider that FFT often shows harmonics or subharmonics.
    # If f corresponds to k/r, try dividing/multiplying by small k and rationalizing again.
    for k in harmonics:
        kk, rr, _ = cf_best_ratio((f/scale)/k, max_den=max_den)
        cand.add(rr)
    for k in harmonics[1:]:
        kk, rr, _ = cf_best_ratio((f/scale)*k, max_den=max_den)
        cand.add(rr)

    # Light pruning: remove trivially huge powers of two if they dominate
    def looks_like_power_of_two(x):
        return x & (x - 1) == 0
    big_pow2 = [x for x in cand if looks_like_power_of_two(x) and x > (1<<34)]
    if len(big_pow2) >= 3:
        for x in big_pow2:
            cand.discard(x)

    return sorted(cand)




# def extract_r_candidates(dom_freq, scale, max_candidates=8):
#     candidates = []
#     if not np.isfinite(dom_freq):
#         return []
#     MAX_R_CAP = 2*N
#     target = dom_freq * scale / sample_rate
#     if not np.isfinite(target):
#         return []
#     frac = Fraction(target).limit_denominator(MAX_R_CAP)
#     candidates.append(frac.denominator)
#     a_float = target
#     for _ in range(max_candidates):
#         if a_float == 0:
#             break
#         a_int = int(a_float)
#         if a_int > MAX_R_CAP:
#             break
#         candidates.append(a_int)
#         a_float -= a_int
#         if a_float == 0:
#             break
#         a_float = 1.0 / a_float
#     return sorted(list(set(c for c in candidates if c > 1 and c <= MAX_R_CAP)))[:max_candidates]
def _cf_convergents(x, max_terms=40):
    """Convergents (k, r) via continued fractions."""
    convs = []
    y = x
    a_prev, b_prev = 1, 0
    a, b = int(math.floor(y)), 1
    convs.append((a, b))
    for _ in range(max_terms-1):
        frac = y - math.floor(y)
        if abs(frac) < 1e-18:
            break
        y = 1.0/frac
        ai = int(math.floor(y))
        a_prev, a = a, ai*a + a_prev
        b_prev, b = b, ai*b + b_prev
        convs.append((a, b))
    return convs

def extract_r_candidates(dom_freq, scale, max_den=10_000_000, tol_bins=2, use_fractional_part=True):
    """
    Map one dominant frequency to a compact list of plausible r's.
    Keeps only those (k/r) whose modeled frequency matches within tol_bins * (Fs/num_samples).
    """
    if not np.isfinite(dom_freq):
        return []

    # Module-level globals already exist in your file:
    #   sample_rate, num_samples
    Fs = sample_rate
    bin_width = Fs / num_samples

    x = dom_freq * scale / Fs
    z = x - math.floor(x) if use_fractional_part else x

    convs = _cf_convergents(z, max_terms=40)

    # also scan near integers in case x ~ integer
    near_ints = [math.floor(x) + d for d in range(-3, 4)]

    pairs = []
    for k, r in convs:
        if r <= 0 or r > max_den:
            continue
        if use_fractional_part:
            m = math.floor(x)
            k_eff, r_eff = m*r + k, r
        else:
            k_eff, r_eff = k, r
        pairs.append((int(k_eff), int(r_eff)))

    pairs += [(int(k), 1) for k in near_ints]  # trivial convergents

    # keep only r that model the measured freq within a few FFT bins
    best_by_r = {}
    for k_eff, r_eff in pairs:
        f_model = (k_eff / r_eff) * (Fs / scale)
        err = abs(dom_freq - f_model)
        if err <= tol_bins * bin_width:
            row = {"r": r_eff, "k": k_eff, "f_model": f_model, "abs_error_hz": err}
            if (r_eff not in best_by_r) or (err < best_by_r[r_eff]["abs_error_hz"]):
                best_by_r[r_eff] = row

    # return a sorted r list (small r first; they’re usually more stable)
    return [rec["r"] for rec in sorted(best_by_r.values(), key=lambda d: (d["r"], d["abs_error_hz"]))]

def try_harmonics(a, r_list, max_harmonics=256):
    tried = set()
    for r_est in r_list:
        for k in range(1, max_harmonics + 1):
            r_tries = [r_est * k]
            if r_est % k == 0:
                r_tries.append(r_est // k)
            for r_try in r_tries:
                if r_try < 2 or r_try in tried:
                    continue
                tried.add(r_try)
                if r_try % 2 != 0:
                    continue
                x = pow(a, r_try // 2, N)
                if x == 1 or x == N - 1:
                    continue
                p = gcd(x - 1, N)
                q = gcd(x + 1, N)
                if 1 < p < N and N % p == 0:
                    return r_try, p, N // p
                elif 1 < q < N and N % q == 0:
                    return r_try, N // q, q
    return None, None, None

def triangulate_period_post_mortem(a, all_r_candidates_by_scale):
    """
    Performs a final check on all collected r candidates from a single failed base 'a'.
    It scores candidates based on their frequency of appearance across different scales.
    """
    print("\n   → Running POST-MORTEM Triangulation Check...")

    r_scores = defaultdict(int)
    total_scales = len(all_r_candidates_by_scale)
    all_unique_r = set()

    for scale_r_lists in all_r_candidates_by_scale:
        for r_list in scale_r_lists:
            for r in r_list:
                r_scores[r] += 1
                all_unique_r.add(r)

    scale_counts = defaultdict(set)
    for i, scale_r_lists in enumerate(all_r_candidates_by_scale):
        scale = phase_scales_to_try[i]
        for r_list in scale_r_lists:
            for r in r_list:
                scale_counts[r].add(scale)

    min_scales = 2
    consistent_even_r = sorted(
        [r for r in all_unique_r if len(scale_counts[r]) >= min_scales and r % 2 == 0],
        key=lambda r: r_scores[r],
        reverse=True
    )

    # package what we found for caller
    result = {
        "consistent_candidates": consistent_even_r,
        "candidate_strengths": dict(r_scores),
        "scales_tested": len(all_r_candidates_by_scale)
    }

    if not consistent_even_r:
        print("     [!] No highly consistent, even r candidates found across different scales.")
        return result  # still return data

    print(f"     → Testing {len(consistent_even_r)} consistent, even candidates (min 3 scales).")
    for r_try in consistent_even_r:
        r_final, p, q = try_harmonics(a, [r_try])
        if r_final:
            print(f"\n🎉 SUCCESS (Post-Mortem): Factors of {N} found:")
            print(f"   → p = {p}, q = {q}, a = {a}, r = {r_final}")
            filename = f"factor_SUCCESS_N{N}_a{a}_r{r_final}_POSTMORTEM.wav"
            signal_gpu = run_gpu_signal(a, phase_scales_to_try[0])
            save_wave(filename, np.real(signal_gpu.get()))
            print(f"   → Audio saved to: {filename}")
            print(f"⏱️  Elapsed time: {time.time() - start_time:.2f} seconds")
            exit(0)

    print("     [!] Post-mortem check failed to find a non-trivial factor.")
    return result

def cross_run_coherence(global_r_candidates, N, tolerance=0.02, min_hits=3):
    """
    Combine r-candidates across bases to detect inter-run coherence.
    """
    from math import gcd
    if not global_r_candidates:
        print("No cross-run data collected.")
        return None

    # Group by approximate similarity in r
    clusters = {}
    for a, r, w in global_r_candidates:
        placed = False
        for center in list(clusters.keys()):
            if abs(r - center) / max(center, 1) < tolerance:
                clusters[center].append((a, r, w))
                placed = True
                break
        if not placed:
            clusters[r] = [(a, r, w)]

    ranked = sorted(clusters.items(), key=lambda kv: sum(w for _, _, w in kv[1]), reverse=True)
    print(f"Cross-run coherence found {len(ranked)} clusters.")

    for center, group in ranked[:10]:
        if len(group) < min_hits:
            continue
        r_est = int(round(center))
        if r_est % 2 != 0:
            r_est *= 2
        for sign in (+1, -1):
            a_sample = group[0][0]
            g = gcd(pow(a_sample, r_est // 2, N) + sign, N)
            if 1 < g < N:
                print(f"✅ Cross-base factor found: {g}")
                return g
    print("Cross-base triangulation did not yield a factor.")
    return None

def estimate_top_frequencies(freq_data, top_n=3):
    freqs = np.fft.fftfreq(num_samples, d=1.0 / sample_rate)
    mags = np.abs(freq_data)
    mags[0] = 0
    positive_mags = mags[:num_samples // 2]
    freqs = freqs[:num_samples // 2]
    top_idxs = np.argpartition(positive_mags, -top_n)[-top_n:]
    top_idxs = top_idxs[np.argsort(-positive_mags[top_idxs])]
    refined_freqs = []
    for idx in top_idxs:
        if 0 < idx < len(positive_mags) - 1:
            # --- IMPROVEMENT: Set a numerical floor ---
            MIN_MAG = 1e-12

            mag_prev = max(positive_mags[idx - 1], MIN_MAG)
            mag_curr = positive_mags[idx]  # Main peak should be non-zero
            mag_next = max(positive_mags[idx + 1], MIN_MAG)

            alpha = 20 * np.log10(mag_prev)
            beta = 20 * np.log10(mag_curr)
            gamma = 20 * np.log10(mag_next)

            denom = (alpha - 2 * beta + gamma)

            if abs(denom) < 1e-12 or mag_curr < MIN_MAG:  # Check for division by zero or a negligible peak
                p = 0.0
            else:
                p = 0.5 * (alpha - gamma) / denom

            refined = freqs[idx] + p * (sample_rate / num_samples)
            if np.isfinite(refined):
                refined_freqs.append(abs(refined))
        else:
            refined_freqs.append(abs(freqs[idx]))
    return sorted(refined_freqs, reverse=True)

def save_wave(filename, signal):
    norm = np.int16(signal / np.max(np.abs(signal)) * 32767)
    with wave.open(filename, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(norm.tobytes())

# ---------------------------- MAIN LOOP ----------------------------


start_time = time.time()
global_r_candidates = []
global_freq_peaks = []

for trial in range(1, max_trials + 1):
    a = generate_coprime_base(N)
    print(f"\n🔁 Trial {trial} — base a = {a}")
    all_r_candidates_by_scale = []
    random_scales = random.sample(phase_scales_to_try, len(phase_scales_to_try))
    real_time_success = False

    for scale in random_scales:
        print(f"   → Trying phase scale = {scale}")
        signal_gpu, kernel_event = run_gpu_signal(a, scale)
        freq_data, _ = try_fft(signal_gpu)
        top_freqs = estimate_top_frequencies(freq_data)
        if not top_freqs:
            print("     [×] No strong frequency peaks detected.")
            continue

        current_scale_r_lists = []
        for dom_freq in top_freqs:
            window = 0.001
            sweep_points = np.linspace(dom_freq * (1 - window),
                                       dom_freq * (1 + window), 7)
            r_tally = defaultdict(int)
            for f in sweep_points:
                for r in extract_r_candidates(f, scale):
                    r_tally[r] += 1
            stable = [(r, c) for r, c in r_tally.items() if c >= 2]
            stable.sort(key=lambda x: (-x[1], x[0]))
            r_candidates = [r for r, _ in stable]
            if not r_candidates:
                continue
            extended = set(r_candidates)
            for r in r_candidates:
                if 64 <= r < N:  # let r explore full valid modular range
                    for k in range(2, 32):  # optionally increase harmonic depth
                        harmonic = r * k
                        if harmonic < N:
                            extended.add(harmonic)
            r_candidates = sorted(extended)
            print(f"     ✓ Dom freq = {dom_freq:.3f} Hz → r candidates = {r_candidates}")
            current_scale_r_lists.append(r_candidates)

            r_final, p, q = try_harmonics(a, r_candidates)
            if r_final:
                print(f"\n🎉 SUCCESS: Factors of {N} found:")
                print(f"   → p = {p}, q = {q}, a = {a}, r = {r_final}")
                print(f"⏱️  Elapsed time: {time.time() - start_time:.2f} seconds")
                exit(0)

        all_r_candidates_by_scale.append(current_scale_r_lists)
        print("     [!] No nontrivial factors found for this r.")

    # --- PHASE 2: Post-Mortem Triangulation ---
    if not real_time_success:
        result = triangulate_period_post_mortem(a, all_r_candidates_by_scale)
        if result and "consistent_candidates" in result:
            for r in result["consistent_candidates"]:
                weight = result["candidate_strengths"].get(r, 1)
                global_r_candidates.append((a, r, weight))

    print("\n[×] All trials completed — no factors found.")
    # --- Global coherence post-mortem after all bases ---
    factors = cross_run_coherence(global_r_candidates, N)
    if factors:
        print(f"\nGlobal coherence success: {factors}")
    else:
        print("\nGlobal coherence found no new factors.")
    # -----------------------------------------------------
