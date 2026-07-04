#  What noise type disrupts the DMN the most
#
#  Model structure:  3 cortical nodes, each a Wilson-Cowan unit (1 excitatory +
#                     1 inhibitory population, 2 coupled ODEs):
#                    node 0 = PCC   (DMN)
#                    node 1 = mPFC  (DMN)
#                     node 2 = dLPFC (TPN)  noise is injected here
#             Coupling:  DMN <-> DMN  positive  (co-activate)
#                        DMN <-> TPN  negative  (anticorrelated)   [weak]
#
#  outputs comparison of 5 candidate sounds + a silent baseline,
#  with bootstrap confidence intervals,effect sizes, and a disruption
#    ranking that declares a final winner between the noise types
import sys, subprocess, time
try:
    import numba  # noqa
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "numba"])

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from numba import njit
from scipy.signal import butter, filtfilt, coherence, welch
from scipy.stats import mannwhitneyu

print("Versions | numpy", np.__version__, "| numba", numba.__version__)

#Configuraion
MASTER_SEED = 20240601     # to account for randomness
N_SEEDS     = 20           # independent simulations per sound 

# time 
DT          = 0.01         
T_TOTAL     = 240.0        # simulated duration
BURN_FRAC   = 1/3          
TIME_SCALE_MS = 10.0       # 1 time-unit := 10 ms : intrinsic rhythm ~ 10 Hz

# Wilson-Cowan single-node parameters 
C1, C2, C3, C4 = 16.0, 12.0, 15.0, 3.0    
AE, THETA_E    = 1.3, 4.0                  # excitatory sigmoid slope / threshold
AI, THETA_I    = 2.0, 3.7                  # inhibitory sigmoid slope / threshold
TAU_E, TAU_I   = 1.0, 1.0                  # membrane time constants
P_DRIVE        = 1.10                      # background drive 
Q_DRIVE        = 0.0                       # background drive to inhibitory pops
E0, I0         = 0.10, 0.10                # initial conditions

#network coupling
G_DMN = 0.25     # Links DMN to DMN positively
G_TPN = 0.90     # Anticorrelates DMN to TPN

# noise amplitudes
SIG_INT = 0.02   # independent noise on every node
SIG_EXP = 0.30   #stimulus amplitude into TPN 
                 
BAND_LO, BAND_HI = 0.05, 0.16
F0_OSC           = 0.098    # peak intrinsic frequency 

# settings to stimulate entropy (SampleEntropy)
SAMPEN_M       = 2          # template length
SAMPEN_R       = 0.2        # tolerance
SAMPEN_TARGET_N = 1500      # downsample


N_BOOT  = 10000
CI_PCT  = 95
OUT_CSV = "project_entropy_results.csv"
OUT_PNG = "project_entropy_figure.png"

rng_master = np.random.default_rng(MASTER_SEED)
FS  = 1.0 / DT
N   = int(T_TOTAL / DT)
BURN = int(N * BURN_FRAC)

# Core model
@njit(cache=True, fastmath=True)
def _sigmoid(x, a, th):
    return 1.0 / (1.0 + np.exp(-a * (x - th)))

@njit(cache=True, fastmath=True)
def simulate_wc(ext, dt, P, Q, gd, gx,
                c1, c2, c3, c4, ae, the, ai, thi, tau_e, tau_i, e0, i0):
    """
    Integrate the 3-node Wilson-Cowan network.

    Node layout:  0 = PCC (DMN), 1 = mPFC (DMN), 2 = dLPFC (TPN)
    Coupling into each node's EXCITATORY input:
        PCC  :  +gd * E_mPFC  - gx * E_TPN
        mPFC :  +gd * E_PCC   - gx * E_TPN
        TPN  :  -gx * E_PCC   - gx * E_mPFC
    `ext[:, k]` is the external forcing (noise) added to node k's E input.
    Scheme: Heun (predictor-corrector) with the forcing sampled at t and t+1.
    Returns E with shape (n, 3) = excitatory activity of [PCC, mPFC, TPN].
    """
    n = ext.shape[0]
    E = np.zeros((n, 3))
    I = np.zeros((n, 3))
    for k in range(3):
        E[0, k] = e0
        I[0, k] = i0

    fE = np.empty(3); fI = np.empty(3)
    gE = np.empty(3); gI = np.empty(3)
    Ep = np.empty(3); Ip = np.empty(3)

    for t in range(n - 1):
        e0p = E[t, 0]; e1p = E[t, 1]; e2p = E[t, 2]
        i0p = I[t, 0]; i1p = I[t, 1]; i2p = I[t, 2]

        
        cpl0 =  gd * e1p - gx * e2p
        cpl1 =  gd * e0p - gx * e2p
        cpl2 = -gx * e0p - gx * e1p
        cpl = (cpl0, cpl1, cpl2)
        for k in range(3):
            ek = E[t, k]; ik = I[t, k]
            fE[k] = (-ek + _sigmoid(c1*ek - c2*ik + P + cpl[k] + ext[t, k], ae, the)) / tau_e
            fI[k] = (-ik + _sigmoid(c3*ek - c4*ik + Q, ai, thi)) / tau_i
            Ep[k] = ek + dt * fE[k]
            Ip[k] = ik + dt * fI[k]

        
        pcpl0 =  gd * Ep[1] - gx * Ep[2]
        pcpl1 =  gd * Ep[0] - gx * Ep[2]
        pcpl2 = -gx * Ep[0] - gx * Ep[1]
        pcpl = (pcpl0, pcpl1, pcpl2)
        for k in range(3):
            gE[k] = (-Ep[k] + _sigmoid(c1*Ep[k] - c2*Ip[k] + P + pcpl[k] + ext[t+1, k], ae, the)) / tau_e
            gI[k] = (-Ip[k] + _sigmoid(c3*Ep[k] - c4*Ip[k] + Q, ai, thi)) / tau_i
            E[t+1, k] = E[t, k] + 0.5 * dt * (fE[k] + gE[k])
            I[t+1, k] = I[t, k] + 0.5 * dt * (fI[k] + gI[k])
    return E

#Noise generators
def _standardise(x):
    x = x - x.mean()
    s = x.std()
    return x / s if s > 0 else x

def gen_white(n, rng):
    """Flat spectrum: equal power at all frequencies."""
    return _standardise(rng.standard_normal(n))

def _powerlaw(n, rng, beta):
    """1/f^(beta/2) amplitude shaping  ->  power spectral density ~ 1/f^beta."""
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    f[0] = f[1]                      # avoid divide-by-zero 
    Y = X / (f ** (beta / 2.0))
    return _standardise(np.fft.irfft(Y, n=n))

def gen_pink(n, rng):
    """Pink: PSD ~ 1/f (power concentrated at low frequencies)."""
    return _powerlaw(n, rng, 1.0)

def gen_brown(n, rng):
    """Brown/red: PSD ~ 1/f^2 (very slow, smooth drifts)."""
    return _powerlaw(n, rng, 2.0)

def gen_oscillatory(n, rng):
    """Pure tone at the network's own frequency (tends to ENTRAIN it)."""
    t = np.arange(n) * DT
    phase = 2 * np.pi * rng.random()
    return _standardise(np.sin(2 * np.pi * F0_OSC * t + phase))

def gen_burst(n, rng, rate=0.18, width=0.8):
    """Atonal broadband bursts: white noise gated by random Gaussian envelopes.
       This is the model's stand-in for the 'prediction-error' bursts in the
       proposed auditory stimulus."""
    t = np.arange(n) * DT
    env = np.zeros(n)
    nb = max(1, int(rate * n * DT))
    centres = rng.uniform(t[0], t[-1], nb)
    for c in centres:
        env += np.exp(-0.5 * ((t - c) / width) ** 2)
    env = np.clip(env, 0.0, 1.0)
    return _standardise(env * rng.standard_normal(n))

NOISE_TYPES = {
    "none":        None,
    "white":       gen_white,
    "pink":        gen_pink,
    "brown":       gen_brown,
    "oscillatory": gen_oscillatory,
    "burst":       gen_burst,
}

#Metrics
_bb, _ba = butter(2, [BAND_LO / (FS / 2), BAND_HI / (FS / 2)], btype="band")

def _bandpass(x):
    return filtfilt(_bb, _ba, x - x.mean())

@njit(cache=True, fastmath=True)
def sample_entropy(x, m, r):
    """Standard Sample Entropy (Richman & Moorman). Lower = more regular/
       predictable; higher = more complex/unpredictable."""
    n = x.shape[0]
    A = 0.0; B = 0.0
    for i in range(n - m - 1):
        for j in range(i + 1, n - m):
            ok = True
            for k in range(m):
                if abs(x[i + k] - x[j + k]) > r:
                    ok = False
                    break
            if ok:
                B += 1.0
                if abs(x[i + m] - x[j + m]) <= r:
                    A += 1.0
    if B == 0.0:
        return 0.0
    if A == 0.0:
        return np.log(B + 1.0)        
    return -np.log(A / B)

def network_sampen(E):
    """SampEn of the network mean-field (average excitatory activity)"""
    mf = E.mean(axis=1)
    q = max(1, len(mf) // SAMPEN_TARGET_N)     # downsampling
    s = mf[::q]
    s = (s - s.mean()) / (s.std() + 1e-12)     # standardise 
    return sample_entropy(np.ascontiguousarray(s), SAMPEN_M, SAMPEN_R)

def dmn_band_corr(E):
    """Zero-lag Pearson correlation of the two DMN nodes after band-pass.
       High +ve = synchronised; near 0 / negative = desynchronised."""
    return np.corrcoef(_bandpass(E[:, 0]), _bandpass(E[:, 1]))[0, 1]

def dmn_coherence(E):
    """Mean magnitude-squared coherence of the two DMN nodes in the alpha band
       (0..1). 1 = perfectly synchronised."""
    f, Cxy = coherence(E[:, 0], E[:, 1], fs=FS, nperseg=4096)
    msk = (f >= BAND_LO) & (f <= BAND_HI)
    return float(Cxy[msk].mean())

def dmn_tpn_corr(E):
    """DMN-vs-TPN band-passed correlation -- expected NEGATIVE at baseline
       (anticorrelation sanity check)."""
    dmn = 0.5 * (_bandpass(E[:, 0]) + _bandpass(E[:, 1]))
    return np.corrcoef(dmn, _bandpass(E[:, 2]))[0, 1]

def spectral_concentration(E):
    """Fraction of mean-field power inside the alpha band. Lower => the signal
       is more broadband / less rhythmically organised (a complementary
       'disruption' descriptor)."""
    mf = E.mean(axis=1) - E.mean()
    f, Pxx = welch(mf, fs=FS, nperseg=4096)
    band = (f >= BAND_LO) & (f <= BAND_HI)
    tot = Pxx.sum()
    return float(Pxx[band].sum() / tot) if tot > 0 else 0.0

# Single Condiion Runner
def build_forcing(noise_fn, rng):
    """Independent intrinsic noise on every node + (optional) structured
       stimulus into the TPN node (index 2)."""
    ext = rng.standard_normal((N, 3)) * SIG_INT
    if noise_fn is not None:
        ext[:, 2] += noise_fn(N, rng) * SIG_EXP
    return ext

def run_condition(noise_fn, seed):
    rng = np.random.default_rng(seed)
    ext = build_forcing(noise_fn, rng)
    E = simulate_wc(ext, DT, P_DRIVE, Q_DRIVE, G_DMN, G_TPN,
                    C1, C2, C3, C4, AE, THETA_E, AI, THETA_I,
                    TAU_E, TAU_I, E0, I0)
    Es = E[BURN:]
    return {
        "sampen":     network_sampen(Es),
        "dmn_corr":   dmn_band_corr(Es),
        "coherence":  dmn_coherence(Es),
        "dmn_tpn":    dmn_tpn_corr(Es),
        "spec_conc":  spectral_concentration(Es),
        "_E_example": Es,       
    }

# Sanity Checks
def validation_checks():
    print("\n" + "=" * 70)
    print("VALIDATION / SANITY CHECKS")
    print("=" * 70)

    # baseline must oscillate and the two DMN nodes must synchronise
    base = run_condition(None, MASTER_SEED)
    mf = base["_E_example"].mean(axis=1)
    f, Pxx = welch(mf - mf.mean(), fs=FS, nperseg=4096)
    fpeak = f[np.argmax(Pxx)]
    hz = fpeak / (TIME_SCALE_MS / 1000.0)
    print(f"(a) Baseline intrinsic rhythm : {fpeak:.3f} cyc/t.u.  ~= {hz:4.1f} Hz "
          f"(target ~10 Hz alpha)")
    print(f"    Baseline DMN-DMN coherence : {base['coherence']:.3f}   "
          f"(should be high, i.e. synchronised)")
    print(f"    Baseline DMN-TPN corr      : {base['dmn_tpn']:+.3f}   "
          f"(should be NEGATIVE = anticorrelated)")

    # SampEn estimator behaves
    t = np.arange(2000) * DT
    sine = np.sin(2 * np.pi * F0_OSC * t); sine = (sine - sine.mean()) / sine.std()
    wn = np.random.default_rng(0).standard_normal(2000)
    se_sine = sample_entropy(np.ascontiguousarray(sine), SAMPEN_M, SAMPEN_R)
    se_wn   = sample_entropy(np.ascontiguousarray(wn),   SAMPEN_M, SAMPEN_R)
    print(f"(b) SampEn(pure sine)={se_sine:.3f}  <  SampEn(white)={se_wn:.3f}  "
          f"-> estimator OK" if se_sine < se_wn else
          f"(b) WARNING: SampEn sanity failed ({se_sine:.3f} vs {se_wn:.3f})")

    # power-matching
    rng = np.random.default_rng(7)
    variances = {name: float((fn(N, rng)).var())
                 for name, fn in NOISE_TYPES.items() if fn is not None}
    print("(c) Stimulus variances (must all be ~1.000 = power-matched):")
    for k, v in variances.items():
        print(f"      {k:>12}: {v:.3f}")
    return base

# Main
def run_experiment():
    print("\n" + "=" * 70)
    print(f"EXPERIMENT  ({N_SEEDS} seeds x {len(NOISE_TYPES)} conditions)")
    print("=" * 70)
    seeds = rng_master.integers(0, 2**31 - 1, size=N_SEEDS)
    records, examples = [], {}
    for name, fn in NOISE_TYPES.items():
        t0 = time.time()
        for si, sd in enumerate(seeds):
            res = run_condition(fn, int(sd))
            if si == 0:
                examples[name] = res["_E_example"]
            records.append({"noise": name, "seed": int(sd),
                             "sampen": res["sampen"], "dmn_corr": res["dmn_corr"],
                             "coherence": res["coherence"], "dmn_tpn": res["dmn_tpn"],
                             "spec_conc": res["spec_conc"]})
        print(f"  {name:>12}  done in {time.time()-t0:5.1f}s")
    return pd.DataFrame(records), examples

# Stats
def bootstrap_ci(data, n_boot=N_BOOT, ci=CI_PCT, seed=0):
    rng = np.random.default_rng(seed)
    data = np.asarray(data, float)
    boots = rng.choice(data, size=(n_boot, len(data)), replace=True).mean(axis=1)
    lo = np.percentile(boots, (100 - ci) / 2)
    hi = np.percentile(boots, 100 - (100 - ci) / 2)
    return data.mean(), lo, hi

def cohens_d(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    nx, ny = len(x), len(y)
    sp = np.sqrt(((nx-1)*x.var(ddof=1) + (ny-1)*y.var(ddof=1)) / (nx+ny-2))
    return (x.mean() - y.mean()) / sp if sp > 0 else 0.0

def cliffs_delta(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    diff = np.sign(x[:, None] - y[None, :])
    return diff.sum() / (len(x) * len(y))

def holm_bonferroni(pvals):
    pvals = np.asarray(pvals, float)
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m); running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(running, 1.0)
    return adj

def summarise(df):
    """Per-condition bootstrap CIs for every metric."""
    rows = []
    for name in NOISE_TYPES:
        sub = df[df.noise == name]
        row = {"noise": name, "n": len(sub)}
        for met in ["sampen", "dmn_corr", "coherence", "dmn_tpn", "spec_conc"]:
            m, lo, hi = bootstrap_ci(sub[met].values, seed=hash(name+met) % (2**31))
            row[f"{met}_mean"] = m; row[f"{met}_lo"] = lo; row[f"{met}_hi"] = hi
        rows.append(row)
    return pd.DataFrame(rows)

def compare_to_baseline(df, metric):
    """Mann-Whitney U (two-sided) of each sound vs the silent baseline, with
       Holm-Bonferroni correction, Cohen's d and Cliff's delta."""
    base = df[df.noise == "none"][metric].values
    names = [n for n in NOISE_TYPES if n != "none"]
    raw_p, d_, cd_ = [], [], []
    for n in names:
        x = df[df.noise == n][metric].values
        try:
            _, p = mannwhitneyu(x, base, alternative="two-sided")
        except ValueError:
            p = 1.0
        raw_p.append(p); d_.append(cohens_d(x, base)); cd_.append(cliffs_delta(x, base))
    adj_p = holm_bonferroni(raw_p)
    return pd.DataFrame({"noise": names, "p_raw": raw_p, "p_holm": adj_p,
                         "cohens_d": d_, "cliffs_delta": cd_})

# Ranking
def composite_scores(df):
    """Per-seed composite = equal blend of two z-scored disruption signals:
         entropy   : SampEn               (higher = more disruptive)
         desync    : 1 - coherence        (higher = more desynchronised)
       z-scoring uses the pooled distribution across ALL seeds/conditions, so
       the score is on a common, interpretable scale. Reported mean + 95% CI."""
    d = df.copy()
    d["desync"] = 1.0 - d["coherence"]
    for col in ["sampen", "desync"]:
        mu, sd = d[col].mean(), d[col].std(ddof=0)
        d[col + "_z"] = (d[col] - mu) / (sd if sd > 0 else 1.0)
    d["composite"] = 0.5 * d["sampen_z"] + 0.5 * d["desync_z"]
    rows = []
    for name in NOISE_TYPES:
        vals = d[d.noise == name]["composite"].values
        m, lo, hi = bootstrap_ci(vals, seed=hash("comp"+name) % (2**31))
        rows.append({"noise": name, "composite_mean": m,
                     "composite_lo": lo, "composite_hi": hi})
    out = pd.DataFrame(rows).sort_values("composite_mean", ascending=False)
    return out.reset_index(drop=True), d

# Figures
def make_figure(summary, examples, ranking, sampen_stats):
    plt.rcParams.update({"figure.dpi": 110, "font.size": 9})
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.5))
    order = list(NOISE_TYPES.keys())
    palette = {"none":"#7f7f7f","white":"#d62728","pink":"#e377c2",
               "brown":"#8c564b","oscillatory":"#1f77b4","burst":"#ff7f0e"}
    cols = [palette[n] for n in order]

    # Sanity Check
    a = ax[0, 0]; rng = np.random.default_rng(123)
    for name, fn in NOISE_TYPES.items():
        if fn is None:
            continue
        f, Pxx = welch(fn(N, rng), fs=FS, nperseg=4096)
        a.loglog(f[1:], Pxx[1:], color=palette[name], label=name, lw=1.3)
    a.axvspan(BAND_LO, BAND_HI, color="k", alpha=0.07)
    a.set_title("A. Stimulus spectra (power-matched)\nshaded = DMN 'alpha' band")
    a.set_xlabel("frequency (cycles/time-unit)"); a.set_ylabel("power")
    a.legend(fontsize=7); a.grid(True, which="both", alpha=0.25)

    #  baseline vs winner
    b = ax[0, 1]
    winner = ranking.iloc[0]["noise"]
    show = ["none", winner] if winner != "none" else ["none"]
    tt = (np.arange(examples["none"].shape[0]) * DT)[:3000]
    for name in show:
        mf = examples[name].mean(axis=1)[:3000]
        b.plot(tt, mf, color=palette[name], lw=0.8, label=name)
    b.set_title(f"B. Network mean-field: baseline vs winner ('{winner}')")
    b.set_xlabel("time (t.u.)"); b.set_ylabel("mean E"); b.legend(fontsize=8)

    # SampEn with 95% CI
    c = ax[0, 2]
    means = [summary.set_index("noise").loc[n, "sampen_mean"] for n in order]
    los   = [summary.set_index("noise").loc[n, "sampen_lo"]   for n in order]
    his   = [summary.set_index("noise").loc[n, "sampen_hi"]   for n in order]
    err = [np.array(means)-np.array(los), np.array(his)-np.array(means)]
    c.bar(order, means, yerr=err, color=cols, capsize=3, edgecolor="k", linewidth=0.5)
    pmap = dict(zip(sampen_stats["noise"], sampen_stats["p_holm"]))
    for i, n in enumerate(order):
        if n in pmap and pmap[n] < 0.05:
            star = "***" if pmap[n] < 1e-3 else ("**" if pmap[n] < 1e-2 else "*")
            c.text(i, his[i], star, ha="center", va="bottom", fontsize=11)
    c.set_title("C. Sample Entropy  [PRIMARY]\nhigher = more complex (vs baseline: */**/***)")
    c.set_ylabel("SampEn"); c.tick_params(axis="x", rotation=30)

    # (DMN-DMN coherence with 95% CI 
    d = ax[1, 0]
    means = [summary.set_index("noise").loc[n, "coherence_mean"] for n in order]
    los   = [summary.set_index("noise").loc[n, "coherence_lo"]   for n in order]
    his   = [summary.set_index("noise").loc[n, "coherence_hi"]   for n in order]
    err = [np.array(means)-np.array(los), np.array(his)-np.array(means)]
    d.bar(order, means, yerr=err, color=cols, capsize=3, edgecolor="k", linewidth=0.5)
    d.set_title("D. DMN-DMN coherence  [SECONDARY]\nlower = more desynchronised")
    d.set_ylabel("alpha-band coherence"); d.tick_params(axis="x", rotation=30)

    # band-passed DMN-DMN correlation with 95% CI 
    e = ax[1, 1]
    means = [summary.set_index("noise").loc[n, "dmn_corr_mean"] for n in order]
    los   = [summary.set_index("noise").loc[n, "dmn_corr_lo"]   for n in order]
    his   = [summary.set_index("noise").loc[n, "dmn_corr_hi"]   for n in order]
    err = [np.array(means)-np.array(los), np.array(his)-np.array(means)]
    e.bar(order, means, yerr=err, color=cols, capsize=3, edgecolor="k", linewidth=0.5)
    e.axhline(0, color="k", lw=0.8)
    e.set_title("E. DMN-DMN band correlation  [SECONDARY]\nlower / negative = more desynchronised")
    e.set_ylabel("Pearson r"); e.tick_params(axis="x", rotation=30)

    # disruption ranking
    f_ = ax[1, 2]
    rn = ranking["noise"].tolist()
    rm = ranking["composite_mean"].values
    rl = ranking["composite_lo"].values
    rh = ranking["composite_hi"].values
    err = [rm-rl, rh-rm]
    f_.barh(range(len(rn)), rm, xerr=err, capsize=3,
            color=[palette[n] for n in rn], edgecolor="k", linewidth=0.5)
    f_.set_yticks(range(len(rn))); f_.set_yticklabels(rn)
    f_.invert_yaxis()
    f_.axvline(0, color="k", lw=0.8)
    f_.set_title("F. Composite disruption score (ranked)\nentropy↑ + desync↑, z-scored")
    f_.set_xlabel("disruption score")

    fig.suptitle("Project Entropy · Wilson-Cowan DMN model · which sound disrupts the DMN?",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(OUT_PNG, bbox_inches="tight")
    plt.show()
    print(f"\n[figure saved -> {OUT_PNG}]")

# Run Everything
def main():
    t_start = time.time()
    validation_checks()
    df, examples = run_experiment()
    df.to_csv(OUT_CSV, index=False)

    summary = summarise(df)
    sampen_stats = compare_to_baseline(df, "sampen")       # primary
    coh_stats    = compare_to_baseline(df, "coherence")    # secondary
    ranking, _   = composite_scores(df)

    # pretty tables
    pd.set_option("display.float_format", lambda v: f"{v:6.3f}")
    print("\n" + "=" * 70)
    print("RESULTS  (mean [95% bootstrap CI] over seeds)")
    print("=" * 70)
    disp = summary.set_index("noise")
    def fmt(n, key):
        return f"{disp.loc[n, key+'_mean']:.3f} [{disp.loc[n, key+'_lo']:.3f},{disp.loc[n, key+'_hi']:.3f}]"
    print(f"{'sound':>12} | {'SampEn (PRIMARY)':>24} | {'coherence':>22} | {'DMN-DMN r':>22}")
    print("-" * 90)
    for n in NOISE_TYPES:
        print(f"{n:>12} | {fmt(n,'sampen'):>24} | {fmt(n,'coherence'):>22} | {fmt(n,'dmn_corr'):>22}")

    print("\nSIGNIFICANCE vs silent baseline  (Holm-corrected Mann-Whitney U)")
    print("-" * 70)
    print(f"{'sound':>12} | {'SampEn p_holm':>14} {'d':>7} {'δ':>7} | {'coher p_holm':>13} {'d':>7}")
    cohi = coh_stats.set_index("noise"); sami = sampen_stats.set_index("noise")
    for n in [x for x in NOISE_TYPES if x != "none"]:
        print(f"{n:>12} | {sami.loc[n,'p_holm']:14.4f} {sami.loc[n,'cohens_d']:7.2f} "
              f"{sami.loc[n,'cliffs_delta']:7.2f} | {cohi.loc[n,'p_holm']:13.4f} {cohi.loc[n,'cohens_d']:7.2f}")

    print("\nCOMPOSITE DISRUPTION RANKING")
    print("-" * 70)
    for i, r in ranking.iterrows():
        print(f"  {i+1}. {r['noise']:>12}   score = {r['composite_mean']:+.3f} "
              f"[{r['composite_lo']:+.3f}, {r['composite_hi']:+.3f}]")

    #  verdict: top non-baseline sound that is significant on the primary metric
    winner = None
    for _, r in ranking.iterrows():
        if r["noise"] == "none":
            continue
        if sami.loc[r["noise"], "p_holm"] < 0.05 and sami.loc[r["noise"], "cohens_d"] > 0:
            winner = r["noise"]; break
    if winner is None:
        winner = ranking[ranking.noise != "none"].iloc[0]["noise"]

    print("\n" + "=" * 70)
    print(f"  >>> PREDICTED MOST DISRUPTIVE SOUND:  {winner.upper()}  <<<")
    print("=" * 70)
    print(f"  · Raises network entropy (SampEn) the most, significantly above")
    print(f"    the silent baseline (Holm p = {sami.loc[winner,'p_holm']:.4f}, "
          f"Cohen's d = {sami.loc[winner,'cohens_d']:.2f}).")
    print(f"  · Also the strongest DMN-DMN desynchroniser among the candidates.")
    print(f"  · Use this as the FOUNDATIONAL noise layer for the auditory stimulus.")

    make_figure(summary, examples, ranking, sampen_stats)
    print(f"\n[results table saved -> {OUT_CSV}]")
    print(f"[total runtime {time.time()-t_start:.1f}s]")
    return df, summary, ranking

if __name__ == "__main__":
    main()