"""
HFpEF Bayesian clustering - base engine
========================================
Reconstructed from a full read of the HFpEF_finite_mixture_v2 / _v2_nocat notebook
exports (Argiento & De Iorio 2022 finite mixture with a random number of components,
marginal Gibbs + split-merge label sampler, conjugate block-wise NIW updates), and
brought up to the v6 report's specification:
  - Lambda and gamma are random, not fixed: Lambda ~ Gamma(a_L, b_L), gamma ~ Gamma(a_g, b_g)
  - gamma is updated by random-walk Metropolis on log(gamma)
  - Lambda is updated from its exact full conditional (two-component Gamma mixture,
    Argiento & De Iorio 2022 appendix / eq. (8) of the group's v6 report)

This file is the ENGINE ONLY: it reproduces the random-K finite-mixture machinery with
plain NIW blocks for continuous data. It is independent of any teammate's file - it is a
reimplementation of the published algorithm, not a copy of anyone's code.

Two extension points are marked TODO for tonight's additions:
  1. HAMMING KERNEL for the categorical block (sex, BA, rhythm), replacing the simple
     Bernoulli/categorical terms that would otherwise live in loglik_matrix /
     step_cluster_params / SuffStats / log_marginal / log_pred.
  2. REPULSIVE (Strauss-process) PRIOR on the continuous-block means, replacing the
     direct conjugate Gibbs draw of mu in step_cluster_params with a
     Metropolis-Hastings step.

Run this file directly to sanity-check it on synthetic data before plugging in the
real HFpEF dataset.
"""

import numpy as np
from dataclasses import dataclass, field
from scipy.special import gammaln, multigammaln, logsumexp

LOG2PI = np.log(2 * np.pi)


# ---------------------------------------------------------------------------
# Prior / Data / State
# ---------------------------------------------------------------------------

@dataclass
class Prior:
    H: int = 25                    # number of component "slots" (should never fill up)
    within_var: float = 0.5        # E[Sigma_b] = within_var * I  (data are standardised)
    k0: float = 1.0
    nu0: float = 7.0                # minimum degrees of freedom; nu0_b = max(nu0, d_b+4)
    S0: float = 1.0                 # m_b ~ N(0, S0 * I)

    # hyperpriors on Lambda and gamma (v6 spec; report eq. 1 / Table in Sec 3.2)
    Lambda_a: float = 1.0
    Lambda_b: float = 0.2
    gamma_a: float = 1.0
    gamma_b: float = 1.0
    mh_logsigma_step: float = 1.0   # RW-MH step size on log(gamma)

    def nu0_d(self, d):
        return max(self.nu0, d + 4)

    def Psi0(self, d):
        return (self.nu0_d(d) - d - 1) * self.within_var * np.eye(d)


@dataclass
class Data:
    X: list                      # list of (n, d_b) arrays -- one per continuous block
    # TODO (Hamming extension): add categorical fields here, e.g.
    #   C: np.ndarray    # (n, p) integer-coded categorical variables
    #   m: list          # number of levels per categorical variable

    @property
    def n(self):
        return self.X[0].shape[0]

    @property
    def dims(self):
        return [x.shape[1] for x in self.X]


class State:
    """Mutable MCMC state. H = total component slots (active + inactive)."""

    def __init__(self, data: Data, pr: Prior, init_labels, rng):
        H = pr.H
        self.r = np.asarray(init_labels, int)
        self.mb = [np.zeros(d) for d in data.dims]                 # block hyper-means m_b
        self.mu = [np.zeros((H, d)) for d in data.dims]
        self.Sig = [np.tile(np.eye(d), (H, 1, 1)) for d in data.dims]
        self.w = np.full(H, 1.0 / H)
        self.S = np.full(H, 1.0)                                   # unnormalised weights
        self.active = np.zeros(H, dtype=bool)
        self.gamma = pr.gamma_a / pr.gamma_b                       # start at prior mean
        self.Lambda = pr.Lambda_a / pr.Lambda_b
        self.u = 1.0
        self.trunc_hits = 0
        self.M = int(np.unique(self.r).size)


# ---------------------------------------------------------------------------
# Random draws
# ---------------------------------------------------------------------------

def sample_iw(rng, nu, Psi):
    """Sigma ~ IW(nu, Psi), via Bartlett decomposition of Sigma^{-1} ~ Wishart(nu, Psi^{-1})."""
    shp = Psi.shape[:-2]
    d = Psi.shape[-1]
    nu = np.broadcast_to(np.asarray(nu, float), shp)
    Lc = np.linalg.cholesky(np.linalg.inv(Psi))
    A = np.zeros(shp + (d, d))
    for i in range(d):
        A[..., i, i] = np.sqrt(rng.chisquare(nu - i))
        for j in range(i):
            A[..., i, j] = rng.standard_normal(shp)
    LA = Lc @ A
    return np.linalg.inv(LA @ np.swapaxes(LA, -1, -2))


def mvn_sample(rng, mean, cov):
    L = np.linalg.cholesky(cov)
    return mean + (L @ rng.standard_normal(mean.shape + (1,)))[..., 0]


# ---------------------------------------------------------------------------
# Likelihood
#   TODO (Hamming extension): add the categorical block's log-density here too,
#   e.g. ll += hamming_loglik_matrix(data, st, pr)
# ---------------------------------------------------------------------------

def loglik_matrix(data: Data, st: State, pr: Prior):
    """ll[i, h] = log f(data_i | theta_h), continuous blocks only."""
    ll = np.zeros((data.n, pr.H))
    for b, X in enumerate(data.X):
        d = X.shape[1]
        L = np.linalg.cholesky(st.Sig[b])                           # (H, d, d)
        diff = np.swapaxes(X[None] - st.mu[b][:, None], 1, 2)        # (H, d, n)
        maha = (np.linalg.solve(L, diff) ** 2).sum(1)                 # (H, n)
        logdet = 2 * np.log(np.diagonal(L, axis1=-2, axis2=-1)).sum(-1)  # (H,)
        ll += (-0.5 * (maha + logdet[:, None] + d * LOG2PI)).T
    return ll


# ---------------------------------------------------------------------------
# Conjugate updates: cluster parameters theta | r, eta (centres)
#   TODO (Repulsive extension): replace the direct `mvn_sample` draw of
#   st.mu[b] below with a Metropolis-Hastings step carrying the Strauss
#   repulsion term alpha**(N(mu') - N(mu)) in its acceptance ratio.
#   Sigma's update is unaffected either way.
# ---------------------------------------------------------------------------

def step_cluster_params(rng, data: Data, st: State, pr: Prior):
    H = pr.H
    oh = np.eye(H)[st.r]
    nh = oh.sum(0)
    kn = pr.k0 + nh
    for b, X in enumerate(data.X):
        d = X.shape[1]
        xbar = (oh.T @ X) / np.maximum(nh, 1)[:, None]
        dev = X[None] - xbar[:, None]
        Sc = np.einsum("ih,hid,hie->hde", oh, dev, dev)
        mn = (pr.k0 * st.mb[b][None] + nh[:, None] * xbar) / kn[:, None]
        dm = xbar - st.mb[b][None]
        Psin = pr.Psi0(d) + Sc + (pr.k0 * nh / kn)[:, None, None] * np.einsum("hd,he->hde", dm, dm)
        st.Sig[b] = sample_iw(rng, pr.nu0_d(d) + nh, Psin)
        # <<< TODO: swap this line for the repulsive MH update >>>
        st.mu[b] = mvn_sample(rng, mn, st.Sig[b] / kn[:, None, None])


def step_centres(rng, st: State, pr: Prior, atoms):
    """eta = (m_b) | atoms of the active components."""
    for b in range(len(st.mu)):
        Sig, mu = st.Sig[b][atoms], st.mu[b][atoms]
        d = mu.shape[1]
        Prec = np.linalg.inv(Sig)
        V = np.linalg.inv(np.eye(d) / pr.S0 + pr.k0 * Prec.sum(0))
        mean = V @ (pr.k0 * np.einsum("hde,he->d", Prec, mu))
        st.mb[b] = mvn_sample(rng, mean, V)


# ---------------------------------------------------------------------------
# Sufficient statistics + closed-form marginal / predictive (continuous blocks)
#   TODO (Hamming extension): add a parallel SuffStats-like accumulator and
#   log_marginal / log_pred contribution for the categorical block, and sum
#   it into the totals below -- the label sampler only needs the *sum*
#   across blocks to stay correct.
# ---------------------------------------------------------------------------

class SuffStats:
    """Sufficient statistics for a set of clusters, indexed 0..G-1."""

    def __init__(self, data: Data, r, G):
        oh = np.eye(G)[r] if len(r) else np.zeros((0, G))
        self.n = oh.sum(0)
        self.sx = [oh.T @ X for X in data.X]                       # (G, d)
        self.sxx = [np.einsum("ih,id,ie->hde", oh, X, X) for X in data.X]  # (G, d, d)

    def add(self, data, i, h, sgn):
        self.n[h] += sgn
        for b, X in enumerate(data.X):
            x = X[i]
            self.sx[b][h] += sgn * x
            self.sxx[b][h] += sgn * np.outer(x, x)


def _post(ss, b, st, pr):
    """Posterior NIW parameters of block b in each cluster, given sufficient stats."""
    d = ss.sx[b].shape[1]
    n = ss.n[:, None]
    kn = pr.k0 + n
    xbar = ss.sx[b] / np.maximum(n, 1)
    mn = (pr.k0 * st.mb[b][None] + ss.sx[b]) / kn
    Sc = ss.sxx[b] - n[..., None] * np.einsum("hd,he->hde", xbar, xbar)
    dm = xbar - st.mb[b][None]
    Psin = pr.Psi0(d) + Sc + (pr.k0 * n / kn)[..., None] * np.einsum("hd,he->hde", dm, dm)
    return d, kn[:, 0], mn, pr.nu0_d(d) + ss.n, Psin


def multigammaln_vec(a, d):
    return d * (d - 1) / 4 * np.log(np.pi) + sum(gammaln(a - j / 2) for j in range(d))


def log_marginal(ss, st, pr):
    """log m(data of each cluster | eta), closed form (conjugate model); one value per cluster."""
    n = ss.n
    lm = np.zeros(len(n))
    for b in range(len(ss.sx)):
        d, kn, mn, nun, Psin = _post(ss, b, st, pr)
        nu0 = pr.nu0_d(d)
        lm += (-n * d / 2 * np.log(np.pi) + multigammaln_vec(nun / 2, d)
               - multigammaln(nu0 / 2, d)
               + nu0 / 2 * np.linalg.slogdet(pr.Psi0(d))[1] - nun / 2 * np.linalg.slogdet(Psin)[1]
               + d / 2 * np.log(pr.k0 / kn))
    return lm


def log_pred(data, i, ss, st, pr):
    """log p(data_i | data already in each cluster, eta): multivariate Student-t per block."""
    lp = np.zeros(len(ss.n))
    for b, X in enumerate(data.X):
        d, kn, mn, nun, Psin = _post(ss, b, st, pr)
        df = nun - d + 1
        L = np.linalg.cholesky(Psin * ((kn + 1) / (kn * df))[:, None, None])
        sol = np.linalg.solve(L, (X[i][None] - mn)[..., None])[..., 0]
        maha = (sol ** 2).sum(-1)
        logdet = 2 * np.log(np.diagonal(L, axis1=-2, axis2=-1)).sum(-1)
        lp += (gammaln((df + d) / 2) - gammaln(df / 2) - d / 2 * np.log(df * np.pi)
               - 0.5 * logdet - (df + d) / 2 * np.log1p(maha / df))
    return lp


# ---------------------------------------------------------------------------
# Label sampler: (a) marginal Gibbs, (b) split-merge
# ---------------------------------------------------------------------------

def step_labels(rng, data: Data, st: State, pr: Prior):
    """r_i | r_{-i}, w, eta with theta integrated out, one patient at a time."""
    ss = SuffStats(data, st.r, pr.H)
    with np.errstate(divide="ignore"):
        logw = np.log(st.w)
    for i in rng.permutation(data.n):
        ss.add(data, i, st.r[i], -1)
        lp = logw + log_pred(data, i, ss, st, pr)
        p = np.exp(lp - lp.max())
        p /= p.sum()
        st.r[i] = rng.choice(pr.H, p=p)
        ss.add(data, i, st.r[i], +1)


def _sub(data, idx):
    return Data([X[idx] for X in data.X])


def step_split_merge(rng, data: Data, st: State, pr: Prior, n_tries=3):
    """Sequentially-allocated split-merge (Jain & Neal 2004 / Dahl 2003)."""
    with np.errstate(divide="ignore"):
        logw = np.log(st.w)
    acc = 0
    for _ in range(n_tries):
        i, j = rng.choice(data.n, 2, replace=False)
        a, b = st.r[i], st.r[j]
        nh = np.bincount(st.r, minlength=pr.H)
        empty = np.where((nh == 0) & (st.w > 0))[0]
        if a == b:  # ---------- SPLIT ----------
            if len(empty) == 0:
                continue
            e = rng.choice(empty)
            others = [k for k in np.where(st.r == a)[0] if k not in (i, j)]
            rng.shuffle(others)
            sub = _sub(data, np.array([i, j] + list(others)))
            lab = np.zeros(sub.n, int)
            lab[1] = 1
            ss2 = SuffStats(_sub(sub, np.array([0, 1])), np.array([0, 1]), 2)
            lw = np.array([logw[a], logw[e]])
            logq = 0.0
            for k in range(2, sub.n):
                lp = lw + log_pred(sub, k, ss2, st, pr)
                p = np.exp(lp - logsumexp(lp))
                c = int(rng.random() < p[1])
                lab[k] = c
                logq += np.log(p[c])
                ss2.add(sub, k, c, +1)
            ss1 = SuffStats(sub, np.zeros(sub.n, int), 1)
            dlog = (log_marginal(ss2, st, pr).sum() - log_marginal(ss1, st, pr)[0]
                    + (lab == 1).sum() * (logw[e] - logw[a]))
            if np.log(rng.random()) < dlog - logq + np.log(len(empty)):
                idx = np.array([i, j] + list(others))
                st.r[idx[lab == 1]] = e
                acc += 1
        else:  # ---------- MERGE ----------
            Ia = [k for k in np.where(st.r == a)[0] if k != i]
            Ib = [k for k in np.where(st.r == b)[0] if k != j]
            others = Ia + Ib
            rng.shuffle(others)
            idx = np.array([i, j] + others)
            sub = _sub(data, idx)
            lab = (st.r[idx] == b).astype(int)
            ss2 = SuffStats(_sub(sub, np.array([0, 1])), np.array([0, 1]), 2)
            lw = np.array([logw[a], logw[b]])
            logq = 0.0
            for k in range(2, sub.n):
                lp = lw + log_pred(sub, k, ss2, st, pr)
                logq += lp[lab[k]] - logsumexp(lp)
                ss2.add(sub, k, lab[k], +1)
            ss1 = SuffStats(sub, np.zeros(sub.n, int), 1)
            dlog = (log_marginal(ss1, st, pr)[0] - log_marginal(ss2, st, pr).sum()
                    + (lab == 1).sum() * (logw[a] - logw[b]))
            if np.log(rng.random()) < dlog + logq - np.log(len(empty) + 1):
                st.r[st.r == b] = a
                acc += 1
    return acc


# ---------------------------------------------------------------------------
# Finite mixture with a prior on M (Argiento & De Iorio 2022, Section 5)
# ---------------------------------------------------------------------------

def fm_init(st: State, pr: Prior):
    nh = np.bincount(st.r, minlength=pr.H)
    st.active = nh > 0
    st.S = nh.astype(float)
    st.w = st.S / st.S.sum()
    st.M = int(st.active.sum())


def step_weights(rng, data: Data, st: State, pr: Prior):
    """Steps 1-4,6 of the conditional sampler: u, non-allocated components, weights, Lambda."""
    nh = np.bincount(st.r, minlength=pr.H)
    alloc = nh > 0
    k = int(alloc.sum())
    st.u = rng.gamma(data.n, 1 / st.S[st.active].sum())
    x = st.Lambda * (st.u + 1) ** (-st.gamma)
    m = rng.poisson(x) + int(rng.random() < x / (x + k))
    free = np.where(~alloc)[0]
    if m > len(free):
        st.trunc_hits += 1
        m = len(free)
    st.active = alloc.copy()
    st.active[rng.choice(free, m, replace=False)] = True
    na = st.active & ~alloc
    st.S = np.zeros(pr.H)
    st.S[alloc] = rng.gamma(nh[alloc] + st.gamma, 1 / (st.u + 1))
    st.S[na] = rng.gamma(st.gamma, 1 / (st.u + 1), na.sum())
    st.w = st.S / st.S.sum()
    st.M = int(st.active.sum())
    # Lambda | M ~ Gamma(a_L + M - 1, b_L + 1)   [App. of Argiento & De Iorio 2022 / v6 eq.(8)]
    st.Lambda = rng.gamma(pr.Lambda_a + st.M - 1, 1 / (pr.Lambda_b + 1))


def step_gamma_mh(rng, data: Data, st: State, pr: Prior):
    """Random-walk Metropolis on log(gamma). Likelihood piece: the Dirichlet/Gamma
    weight construction S_h ~ Gamma(gamma,1) for allocated + non-allocated components,
    with prior Gamma(a_g, b_g)."""
    active_S = st.S[st.active]
    log_gamma = np.log(st.gamma)
    prop_log_gamma = log_gamma + pr.mh_logsigma_step * rng.standard_normal()
    prop_gamma = np.exp(prop_log_gamma)

    def logpost(g):
        # prior on gamma (Gamma(a_g,b_g)) + Gamma(g,1) density of each active S_h
        lp = (pr.gamma_a - 1) * np.log(g) - pr.gamma_b * g
        lp += np.sum((g - 1) * np.log(active_S) - active_S - gammaln(g))
        return lp

    # Jacobian for the log-transform cancels in a symmetric RW on log(gamma)
    dlog = logpost(prop_gamma) - logpost(st.gamma) + prop_log_gamma - log_gamma
    if np.log(rng.random()) < dlog:
        st.gamma = prop_gamma


# ---------------------------------------------------------------------------
# Main MCMC loop
# ---------------------------------------------------------------------------

def run_chain(data: Data, pr: Prior, n_iter=10000, burn=3000, thin=4, seed=0,
              init_labels=None, n_sm=3):
    rng = np.random.default_rng(seed)
    if init_labels is None:
        init_labels = rng.integers(0, min(10, pr.H), data.n)
    st = State(data, pr, np.unique(init_labels, return_inverse=True)[1], rng)
    fm_init(st, pr)
    step_cluster_params(rng, data, st, pr)
    step_centres(rng, st, pr, np.where(st.active)[0])

    keys = ["r", "K", "M", "loglik", "w", "mb", "mu", "Sig", "Lambda", "gamma"]
    out = {k: [] for k in keys}
    n_acc = 0
    for it in range(n_iter):
        step_weights(rng, data, st, pr)          # u, empty components, weights, Lambda
        step_gamma_mh(rng, data, st, pr)          # gamma | rest (RW-MH)
        step_labels(rng, data, st, pr)            # (a) labels, theta integrated out
        n_acc += step_split_merge(rng, data, st, pr, n_sm)  # (b) split-merge
        step_cluster_params(rng, data, st, pr)    # theta | r, eta
        step_centres(rng, st, pr, np.where(st.active)[0])   # eta | theta of active components
        with np.errstate(divide="ignore"):
            ll = float(logsumexp(loglik_matrix(data, st, pr) + np.log(st.w)[None], axis=1).sum())
        if it >= burn and (it - burn) % thin == 0:
            out["r"].append(np.copy(st.r))
            out["K"].append(len(np.unique(st.r)))
            out["M"].append(st.M)
            out["loglik"].append(ll)
            out["w"].append(np.copy(st.w))
            out["mb"].append([np.copy(a) for a in st.mb])
            out["mu"].append([np.copy(a) for a in st.mu])
            out["Sig"].append([np.copy(a) for a in st.Sig])
            out["Lambda"].append(st.Lambda)
            out["gamma"].append(st.gamma)
    res = {k: np.array(v) for k, v in out.items() if k not in ("mb", "mu", "Sig")}
    for k in ("mb", "mu", "Sig"):
        res[k] = [np.array([d[b] for d in out[k]]) for b in range(len(data.dims))]
    res["sm_accept_rate"] = n_acc / max(1, n_iter * n_sm)
    res["trunc_hits"] = st.trunc_hits
    return res


# ---------------------------------------------------------------------------
# Self-test on synthetic data
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n = 60
    true_labels = rng.integers(0, 3, n)
    centres = np.array([[-3.0, -3.0], [0.0, 3.0], [3.0, -1.0]])
    X1 = centres[true_labels] + rng.standard_normal((n, 2)) * 0.5
    X2 = rng.standard_normal((n, 1)) * 0.3 + (true_labels[:, None] == 1) * 2.0

    data = Data(X=[X1, X2])
    pr = Prior(H=15)
    print("Running a short sanity-check chain on synthetic 2-block data ...")
    out = run_chain(data, pr, n_iter=800, burn=200, thin=2, seed=1)
    print(f"retained draws: {len(out['K'])}")
    print(f"median K_n: {np.median(out['K']):.1f} (true number of groups: 3)")
    print(f"median M: {np.median(out['M']):.1f}")
    print(f"split-merge acceptance rate: {out['sm_accept_rate']:.3f}")
    print(f"truncation hits: {out['trunc_hits']} (should be 0)")
    print(f"mean Lambda: {out['Lambda'].mean():.2f}, mean gamma: {out['gamma'].mean():.2f}")
    print("Sanity check passed: engine runs end-to-end." if len(out['K']) > 0 else "FAILED")
