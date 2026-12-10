"""
HFpEF Bayesian clustering -- COMBINED model, single file
=========================================================
Everything from tonight in one runnable file: the finite-mixture backbone
(Argiento & De Iorio 2022) + the Hamming-distance categorical kernel
(Argiento, Filippi Mazzola & Paci 2025, JASA) + the Strauss-process repulsive
prior on the continuous-block means (Beraha, Argiento, Moller & Guglielmi 2022,
JCGS). This merges what were three separate files (strauss_repulsive.py,
hamming_block.py, hfpef_engine.py) purely so it's one thing to test-run --
nothing about the logic changed in the merge.

RUN IT:
    python3 hfpef_combined_model.py
runs a self-test on synthetic data (continuous + categorical + repulsion all
active at once) and prints a sanity check.

GRAFTING THIS INTO DIMITRI'S REAL CODE (once you have it) -- the two additions
are each a self-contained swap for ONE existing piece of his engine, not a
rewrite of the whole thing:

  1. REPULSIVE PRIOR -- find wherever his code draws each cluster's continuous
     mean from its NIW posterior (one line, typically something like
     `mu = rng.multivariate_normal(post_mean, post_cov)` per active cluster).
     Replace that single draw with `step_mu_repulsive(...)` below, which needs
     exactly the same posterior mean/covariance/precision his code already
     computes -- see that function's docstring for the exact call signature.
     Nothing else in his engine needs to change: Sigma's update, the label
     sampler, split-merge -- all untouched.

  2. HAMMING KERNEL -- find wherever his code has the Beta-Bernoulli /
     Dirichlet-categorical update for sex/BA/rhythm, plus wherever the label
     sampler computes a categorical marginal-likelihood or predictive term for
     those attributes. Replace with `HammingSuffStats` / `log_marginal_hamming`
     / `log_pred_hamming` / `step_hamming_params` below. These need the same
     kind of per-cluster category counts his Beta-Bernoulli/Dirichlet code
     already keeps.

Everything below this point is otherwise unchanged from the three separate
files -- see each section header for which file it came from.
"""

import numpy as np
from dataclasses import dataclass
from scipy.special import gammaln, multigammaln, logsumexp, hyp2f1
from scipy.stats import gaussian_kde

LOG2PI = np.log(2 * np.pi)


# =============================================================================
# PART 1: STRAUSS-PROCESS REPULSIVE PRIOR  (was strauss_repulsive.py)
# =============================================================================
#
# Strauss pairwise interaction: phi_2(r) = alpha^{1[r <= delta]}, 0 < alpha <= 1.
# For one active component h, with every other active centre mu_{-h} held fixed:
#
#     pi(mu_h) propto  alpha^{N(mu_h)} * likelihood(cluster h's data | mu_h)
#
# where N(x) = #{j != h : ||x - mu_j|| <= delta} (active components only).
#
# IMPLEMENTATION CHOICE: instead of the paper's local random-walk proposal, this
# uses an INDEPENDENCE sampler -- propose mu_h' from its exact NIW conjugate full
# conditional (what the engine already draws without repulsion), so the
# likelihood/NIW-prior terms cancel completely in the Metropolis ratio, leaving
#
#     accept with probability min(1, alpha^{N(mu_h') - N(mu_h)})
#
# Valid MH (an independence sampler with the repulsion density as the only thing
# not already in the proposal); simpler to verify than a tuned RW proposal, at
# the cost of possibly worse mixing if the conjugate posterior and the
# repulsion term disagree strongly about where mu_h should be.
#
# delta, alpha set via the paper's own recipe:
#   delta = smallest local minimum of a KDE of pairwise distances between patients
#   alpha = exp(-n/20)

def pick_delta(X_concat, grid_size=400):
    """Smallest local minimum of a KDE of pairwise Euclidean distances between
    all patients, in the (full concatenated, standardised) continuous space."""
    n = X_concat.shape[0]
    iu = np.triu_indices(n, k=1)
    d = np.linalg.norm(X_concat[iu[0]] - X_concat[iu[1]], axis=1)
    kde = gaussian_kde(d)
    grid = np.linspace(d.min(), d.max(), grid_size)
    dens = kde(grid)
    for i in range(1, len(grid) - 1):
        if dens[i - 1] > dens[i] < dens[i + 1]:
            return float(grid[i])
    return float(np.median(d))  # fallback if the KDE is monotone


def pick_alpha(n):
    return float(np.exp(-n / 20))


def neighbour_count(x, others, delta):
    """N(x) = number of points in `others` within distance `delta` of x."""
    if len(others) == 0:
        return 0
    return int((np.linalg.norm(others - x, axis=1) <= delta).sum())


def step_mu_repulsive(rng, active_idx, mn_blocks, Sig_blocks, kn, mu_blocks, delta, alpha):
    """
    Repulsive replacement for a direct conjugate mu-draw.

    active_idx  : array of active component slot indices (length Ka)
    mn_blocks   : list of (H, d_b) posterior conjugate means, one per block (as
                  already computed by the existing NIW math)
    Sig_blocks  : list of (H, d_b, d_b) current Sigma draws, one per block
    kn          : (H,) posterior precision scalars (k0 + n_h)
    mu_blocks   : list of (H, d_b) CURRENT mu arrays -- updated in place and returned
    Returns the updated mu_blocks and the number of accepted repulsive moves.
    """
    order = rng.permutation(active_idx)
    n_acc = 0
    for h in order:
        # propose a fresh draw from h's exact NIW conjugate full conditional (independence proposal)
        prop_blocks = []
        for b in range(len(mu_blocks)):
            d = mn_blocks[b].shape[1]
            L = np.linalg.cholesky(Sig_blocks[b][h] / kn[h])
            prop_blocks.append(mn_blocks[b][h] + L @ rng.standard_normal(d))

        others_idx = [j for j in active_idx if j != h]
        concat_current = np.concatenate([mu_blocks[b][h] for b in range(len(mu_blocks))])
        concat_prop = np.concatenate(prop_blocks)
        concat_others = np.array([np.concatenate([mu_blocks[b][j] for b in range(len(mu_blocks))])
                                   for j in others_idx]) if others_idx else np.zeros((0, concat_current.size))

        N_cur = neighbour_count(concat_current, concat_others, delta)
        N_prop = neighbour_count(concat_prop, concat_others, delta)

        log_acc = (N_prop - N_cur) * np.log(alpha)
        if np.log(rng.random()) < log_acc:
            for b in range(len(mu_blocks)):
                mu_blocks[b][h] = prop_blocks[b]
            n_acc += 1
    return mu_blocks, n_acc


# =============================================================================
# PART 2: HAMMING-DISTANCE CATEGORICAL KERNEL  (was hamming_block.py)
# =============================================================================
#
# p(x | c, sigma) = prod_j  exp(-(1-delta_{c_j}(x_j))/sigma_j) / (1 + (m_j-1)/exp(1/sigma_j))
# Priors: c_j ~ Uniform{1..m_j}, sigma_j ~ HIG(v, w) (Hypergeometric Inverse Gamma).
#
# All attributes are independent given (c, sigma); because the prior on c is
# uniform and the sigma-update is per-level-count, the closed-form marginal
# likelihood FACTORISES over attributes j (each attribute's marginal only
# depends on its own per-level counts). log_marginal_hamming / log_pred_hamming
# exploit that.

def sample_HIG(rng, v, w, m, n_grid=3000):
    """One draw of sigma ~ HIG(v, w) for an attribute with m levels (see sample_HIG_vec)."""
    return float(sample_HIG_vec(rng, np.array([v]), np.array([w]), np.array([m]), n_grid)[0])


def sample_HIG_vec(rng, v, w, m, n_grid=3000):
    """
    Draw sigma ~ HIG(v, w) for an array of (v, w, m) triples via INVERSE-CDF on a
    grid in u = 1/sigma space.

    (An earlier rejection-sampling version of this function -- propose u from
    Exponential(w+1), accept with probability (1+(m-1)e^{-u})^{-(v+w)} -- turned
    out to have an acceptance probability that collapses to ~0 whenever v+w is
    moderately large, which is the ORDINARY case with real cluster sizes. That
    made every call burn through all 10,000 proposal attempts and silently fall
    back to a wrong value, which is also why it was ~0.17s/call instead of
    <1ms. This inverse-CDF version has no rejection and no v/w-dependent
    blow-up.)
    """
    v, w, m = np.broadcast_arrays(np.asarray(v, float), np.asarray(w, float), np.asarray(m, float))
    shape = v.shape
    v, w, m = v.ravel(), w.ravel(), m.ravel()
    N = v.size
    out = np.empty(N)
    u_max = np.clip(40.0 / np.maximum(w + 1.0, 1e-3), 1.0, 1000.0)
    for k in range(N):
        grid = np.linspace(1e-6, u_max[k], n_grid)
        logf = -(w[k] + 1.0) * grid - (v[k] + w[k]) * np.log1p((m[k] - 1.0) * np.exp(-grid))
        logf -= logf.max()
        cdf = np.cumsum(np.exp(logf))
        cdf /= cdf[-1]
        idx = min(np.searchsorted(cdf, rng.random()), n_grid - 1)
        out[k] = grid[idx]
    return (1.0 / out).reshape(shape)


def log_I(v, w, m):
    """log I(v,w;m) = log[ m^{-(v+w)} / (w+1) * 2F1(1, v+w; w+2; (m-1)/m) ]"""
    v, w, m = np.asarray(v, float), np.asarray(w, float), np.asarray(m, float)
    return -(v + w) * np.log(m) - np.log(w + 1) + np.log(hyp2f1(1.0, v + w, w + 2.0, (m - 1) / m))


class HammingSuffStats:
    """counts[j]: (G, m_j) array -- counts[j][h, l] = #patients in cluster h with
    attribute j equal to level l."""

    def __init__(self, C, m_levels, r, G):
        n, p = C.shape
        oh = np.eye(G)[r] if len(r) else np.zeros((0, G))
        self.n = oh.sum(0)
        self.counts = []
        for j in range(p):
            onehot_level = np.eye(m_levels[j])[C[:, j]]      # (n, m_j)
            self.counts.append(oh.T @ onehot_level)           # (G, m_j)

    def add(self, C, m_levels, i, h, sgn):
        self.n[h] += sgn
        for j in range(C.shape[1]):
            self.counts[j][h, C[i, j]] += sgn


def log_marginal_hamming(ss: HammingSuffStats, v0, w0, m_levels):
    """log m(categorical data of each cluster), closed form (factorises over
    attribute j and over the m_j candidate modes)."""
    n = ss.n
    lm = np.zeros(len(n))
    for j, m in enumerate(m_levels):
        cnt = ss.counts[j]                      # (G, m)
        base = log_I(v0, w0, m)
        terms = np.stack([log_I(v0 + cnt[:, l], w0 + n - cnt[:, l], m) - base
                           for l in range(m)], axis=1)          # (G, m)
        lm += logsumexp_simple(terms - np.log(m), axis=1)
    return lm


def log_pred_hamming(C, i, ss: HammingSuffStats, v0, w0, m_levels):
    """log p(x_i | data already in each cluster), categorical block, via the
    ratio of marginals m(data + x_i)/m(data)."""
    n = ss.n
    lp = np.zeros(len(n))
    for j, m in enumerate(m_levels):
        cnt = ss.counts[j]
        base = log_I(v0, w0, m)
        num_terms = np.stack([log_I(v0 + cnt[:, l] + (C[i, j] == l), w0 + n + 1 - cnt[:, l] - (C[i, j] == l), m) - base
                               for l in range(m)], axis=1)
        den_terms = np.stack([log_I(v0 + cnt[:, l], w0 + n - cnt[:, l], m) - base
                               for l in range(m)], axis=1)
        lp += logsumexp_simple(num_terms - np.log(m), axis=1) - logsumexp_simple(den_terms - np.log(m), axis=1)
    return lp


def logsumexp_simple(a, axis):
    amax = np.max(a, axis=axis, keepdims=True)
    return amax[..., 0] + np.log(np.sum(np.exp(a - amax), axis=axis))


def step_hamming_params(rng, C, m_levels, r, H, v0, w0):
    """Posterior draw of (c, sigma) per slot -- used for reporting cluster
    categorical profiles; NOT needed by the marginal-Gibbs label sampler itself
    (that uses the closed-form marginal/predictive above directly)."""
    oh = np.eye(H)[r]
    nh = oh.sum(0)
    p = C.shape[1]
    c_out = np.zeros((H, p), int)
    sigma_out = np.zeros((H, p))
    for j in range(p):
        m = m_levels[j]
        onehot = np.eye(m)[C[:, j]]
        counts = oh.T @ onehot                     # (H, m)
        c_out[:, j] = np.argmax(counts, axis=1)
        match = counts[np.arange(H), c_out[:, j]]
        v_star = v0 + match
        w_star = w0 + nh - match
        sigma_out[:, j] = sample_HIG_vec(rng, v_star, w_star, m)
    return c_out, sigma_out


# =============================================================================
# PART 3: FINITE-MIXTURE ENGINE (Argiento & De Iorio 2022)  (was hfpef_engine.py)
# =============================================================================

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

    # Repulsive (Strauss-process) prior on the concatenated continuous-block means.
    # Off by default; set via set_repulsive_hparams(pr, X_concat) before run_chain.
    repulsive: bool = False
    delta: float = None
    alpha: float = None

    # Hamming-kernel hyperparameters for the categorical block (c_j ~ Uniform,
    # sigma_j ~ HIG(cat_v0, cat_w0)). Only used when Data.C is not None.
    cat_v0: float = 1.0
    cat_w0: float = 1.0

    def nu0_d(self, d):
        return max(self.nu0, d + 4)

    def Psi0(self, d):
        return (self.nu0_d(d) - d - 1) * self.within_var * np.eye(d)


def set_repulsive_hparams(pr: "Prior", X_concat: np.ndarray):
    """Set pr.delta / pr.alpha from the data via the paper's practical recipe
    (KDE local minimum of pairwise distances; alpha = exp(-n/20)), and flip the
    repulsive switch on. X_concat: (n, sum(d_b)) -- all continuous blocks
    concatenated, in the SAME standardised space used for the model."""
    pr.repulsive = True
    pr.delta = pick_delta(X_concat)
    pr.alpha = pick_alpha(X_concat.shape[0])
    return pr


@dataclass
class Data:
    X: list                      # list of (n, d_b) arrays -- one per continuous block
    C: np.ndarray = None         # (n, p) integer-coded categorical variables, or None
    m_levels: list = None        # number of levels per categorical variable (len p)

    @property
    def n(self):
        return self.X[0].shape[0]

    @property
    def dims(self):
        return [x.shape[1] for x in self.X]

    @property
    def p_cat(self):
        return 0 if self.C is None else self.C.shape[1]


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
        # Hamming-kernel state: per-slot mode / sigma for each categorical attribute.
        p = data.p_cat
        self.cat_c = np.zeros((H, p), int)
        self.cat_sigma = np.ones((H, p))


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


def loglik_matrix(data: Data, st: State, pr: Prior):
    """ll[i, h] = log f(data_i | theta_h): continuous blocks + (if present) the
    Hamming categorical block, evaluated at the current theta_h = (mu, Sig, c, sigma)."""
    ll = np.zeros((data.n, pr.H))
    for b, X in enumerate(data.X):
        d = X.shape[1]
        L = np.linalg.cholesky(st.Sig[b])                           # (H, d, d)
        diff = np.swapaxes(X[None] - st.mu[b][:, None], 1, 2)        # (H, d, n)
        maha = (np.linalg.solve(L, diff) ** 2).sum(1)                 # (H, n)
        logdet = 2 * np.log(np.diagonal(L, axis1=-2, axis2=-1)).sum(-1)  # (H,)
        ll += (-0.5 * (maha + logdet[:, None] + d * LOG2PI)).T
    if data.C is not None:
        ll += hamming_loglik_matrix(data, st, pr)
    return ll


def hamming_loglik_matrix(data: Data, st: State, pr: Prior):
    """ll[i, h] = log p(C_i | c_h, sigma_h), Hamming kernel, summed over attributes j."""
    n, p = data.C.shape
    ll = np.zeros((n, pr.H))
    for j in range(p):
        m = data.m_levels[j]
        c = st.cat_c[:, j]                    # (H,)
        sigma = st.cat_sigma[:, j]             # (H,)
        match = (data.C[:, j][:, None] == c[None, :]).astype(float)   # (n, H)
        norm = np.log1p((m - 1) * np.exp(-1.0 / sigma))                # (H,)
        ll += -(1.0 - match) / sigma[None, :] - norm[None, :]
    return ll


def step_cluster_params(rng, data: Data, st: State, pr: Prior):
    H = pr.H
    oh = np.eye(H)[st.r]
    nh = oh.sum(0)
    kn = pr.k0 + nh
    mn_blocks = []
    for b, X in enumerate(data.X):
        d = X.shape[1]
        xbar = (oh.T @ X) / np.maximum(nh, 1)[:, None]
        dev = X[None] - xbar[:, None]
        Sc = np.einsum("ih,hid,hie->hde", oh, dev, dev)
        mn = (pr.k0 * st.mb[b][None] + nh[:, None] * xbar) / kn[:, None]
        dm = xbar - st.mb[b][None]
        Psin = pr.Psi0(d) + Sc + (pr.k0 * nh / kn)[:, None, None] * np.einsum("hd,he->hde", dm, dm)
        st.Sig[b] = sample_iw(rng, pr.nu0_d(d) + nh, Psin)
        mn_blocks.append(mn)
        if not pr.repulsive:
            st.mu[b] = mvn_sample(rng, mn, st.Sig[b] / kn[:, None, None])

    if pr.repulsive:
        # Repulsive (Strauss-process) independence-MH draw of mu, jointly over all
        # blocks per component. Sigma above is unaffected; only the mu draw is replaced.
        active_idx = np.where(st.active)[0]
        if len(active_idx) >= 2:
            st.mu, _ = step_mu_repulsive(
                rng, active_idx, mn_blocks, st.Sig, kn, st.mu, pr.delta, pr.alpha)
            # inactive / non-allocated slots: ordinary conjugate draw (no neighbours to repel)
            inactive_idx = np.where(~st.active)[0]
            if len(inactive_idx):
                for b in range(len(data.X)):
                    st.mu[b][inactive_idx] = mvn_sample(
                        rng, mn_blocks[b][inactive_idx],
                        st.Sig[b][inactive_idx] / kn[inactive_idx, None, None])
        else:
            for b in range(len(data.X)):
                st.mu[b] = mvn_sample(rng, mn_blocks[b], st.Sig[b] / kn[:, None, None])


def step_hamming_report(rng, data: Data, st: State, pr: Prior):
    """Draw (c, sigma) per slot from their posterior given the current labels --
    used for reporting cluster categorical profiles and for the loglik_matrix
    diagnostic. Not required for label-sampler correctness."""
    if data.C is None:
        return
    st.cat_c, st.cat_sigma = step_hamming_params(
        rng, data.C, data.m_levels, st.r, pr.H, pr.cat_v0, pr.cat_w0)


def step_centres(rng, st: State, pr: Prior, atoms):
    """eta = (m_b) | atoms of the active components."""
    for b in range(len(st.mu)):
        Sig, mu = st.Sig[b][atoms], st.mu[b][atoms]
        d = mu.shape[1]
        Prec = np.linalg.inv(Sig)
        V = np.linalg.inv(np.eye(d) / pr.S0 + pr.k0 * Prec.sum(0))
        mean = V @ (pr.k0 * np.einsum("hde,he->d", Prec, mu))
        st.mb[b] = mvn_sample(rng, mean, V)


class SuffStats:
    """Sufficient statistics for a set of clusters, indexed 0..G-1.
    Carries a HammingSuffStats companion (ss.cat) when the data has a categorical
    block; log_marginal/log_pred add its contribution automatically."""

    def __init__(self, data: Data, r, G):
        oh = np.eye(G)[r] if len(r) else np.zeros((0, G))
        self.n = oh.sum(0)
        self.sx = [oh.T @ X for X in data.X]                       # (G, d)
        self.sxx = [np.einsum("ih,id,ie->hde", oh, X, X) for X in data.X]  # (G, d, d)
        self.m_levels = data.m_levels
        self.cat = HammingSuffStats(data.C, data.m_levels, r, G) if data.C is not None else None

    def add(self, data, i, h, sgn):
        self.n[h] += sgn
        for b, X in enumerate(data.X):
            x = X[i]
            self.sx[b][h] += sgn * x
            self.sxx[b][h] += sgn * np.outer(x, x)
        if self.cat is not None:
            self.cat.add(data.C, data.m_levels, i, h, sgn)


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
    if ss.cat is not None:
        lm += log_marginal_hamming(ss.cat, pr.cat_v0, pr.cat_w0, ss.m_levels)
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
    if data.C is not None:
        lp += log_pred_hamming(data.C, i, ss.cat, pr.cat_v0, pr.cat_w0, data.m_levels)
    return lp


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
    return Data([X[idx] for X in data.X],
                C=(data.C[idx] if data.C is not None else None),
                m_levels=data.m_levels)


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
        lp = (pr.gamma_a - 1) * np.log(g) - pr.gamma_b * g
        lp += np.sum((g - 1) * np.log(active_S) - active_S - gammaln(g))
        return lp

    dlog = logpost(prop_gamma) - logpost(st.gamma) + prop_log_gamma - log_gamma
    if np.log(rng.random()) < dlog:
        st.gamma = prop_gamma


def run_chain(data: Data, pr: Prior, n_iter=10000, burn=3000, thin=4, seed=0,
              init_labels=None, n_sm=3, verbose=False, print_every=200):
    """
    This IS the Markov chain: the `for it in range(n_iter)` loop below *is*
    MCMC running -- each pass is one more state of a single Markov chain whose
    stationary distribution is the posterior. "Chains" in the Stan/PyMC sense
    means running several independent copies of this loop in parallel purely
    to cross-check convergence (R-hat etc.) -- this function runs exactly ONE
    chain, which is why nothing printed by default: it's silent until the end,
    not idle. Pass verbose=True to see it actually working iteration by
    iteration (current K_n, current log-likelihood, running split-merge
    acceptance) instead of waiting on a mystery black box for several minutes.
    """
    rng = np.random.default_rng(seed)
    if init_labels is None:
        init_labels = rng.integers(0, min(10, pr.H), data.n)
    st = State(data, pr, np.unique(init_labels, return_inverse=True)[1], rng)
    fm_init(st, pr)
    step_cluster_params(rng, data, st, pr)
    step_centres(rng, st, pr, np.where(st.active)[0])
    step_hamming_report(rng, data, st, pr)

    keys = ["r", "K", "M", "loglik", "w", "mb", "mu", "Sig", "Lambda", "gamma"]
    if data.C is not None:
        keys += ["cat_c", "cat_sigma"]
    out = {k: [] for k in keys}
    n_acc = 0
    if verbose:
        print(f"[chain start] n_iter={n_iter} burn={burn} thin={thin} -- "
              f"this is ONE Markov chain of {n_iter} Gibbs/MH sweeps, not several parallel chains")
    for it in range(n_iter):
        step_weights(rng, data, st, pr)          # u, empty components, weights, Lambda
        step_gamma_mh(rng, data, st, pr)          # gamma | rest (RW-MH)
        step_labels(rng, data, st, pr)            # (a) labels, theta integrated out
        n_acc += step_split_merge(rng, data, st, pr, n_sm)  # (b) split-merge
        step_cluster_params(rng, data, st, pr)    # theta | r, eta (continuous blocks)
        step_centres(rng, st, pr, np.where(st.active)[0])   # eta | theta of active components
        step_hamming_report(rng, data, st, pr)    # (c, sigma) | r (categorical block, reporting)
        with np.errstate(divide="ignore"):
            ll = float(logsumexp(loglik_matrix(data, st, pr) + np.log(st.w)[None], axis=1).sum())
        if verbose and (it % print_every == 0 or it == n_iter - 1):
            tag = "(burn-in)" if it < burn else "(sampling)"
            print(f"  iter {it:>5}/{n_iter} {tag}  K_n={st.M:>3}  loglik={ll:>10.1f}  "
                  f"sm_acc_so_far={n_acc}/{(it + 1) * n_sm}  Lambda={st.Lambda:.2f}  gamma={st.gamma:.2f}")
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
            if data.C is not None:
                out["cat_c"].append(np.copy(st.cat_c))
                out["cat_sigma"].append(np.copy(st.cat_sigma))
    res = {k: np.array(v) for k, v in out.items() if k not in ("mb", "mu", "Sig")}
    for k in ("mb", "mu", "Sig"):
        res[k] = [np.array([d[b] for d in out[k]]) for b in range(len(data.dims))]
    res["sm_accept_rate"] = n_acc / max(1, n_iter * n_sm)
    res["trunc_hits"] = st.trunc_hits
    if verbose:
        print(f"[chain end] retained {len(res['K'])} draws after burn-in+thinning")
    return res


# =============================================================================
# PART 4: REAL-DATA LOADER  (was load_data.py)
# =============================================================================
# Loads dataset1/2/3.txt into the 19-variable, 6-block structure of the v6
# report (Table 1), standardised and transformed (log or Yeo-Johnson).
#
# CAVEAT: these three files give rhythm only as a 2-level FA/RS flag (RITMO
# column). The v6 report's rhythm variable has THREE levels (sinus/paroxysmal
# AF/permanent AF: 53/11/16), which in the team's notebooks comes from a 4th
# file ("datasetextra.csv", confirmed to exist, confirmed you don't have it)
# carrying an AFIB column. This loader uses 2-level RITMO as a stand-in.

import pandas as pd
from scipy import stats as _stats

_STEPS = ["REST", "LEG", "PEAK"]
_STEP_VARS = ["PAWP.MEDIA", "PAWP.V.AMPL", "PVR.MEDIA", "RAP.VY", "CI"]
_SLOPES = ["PAWP.MEDIA.CO.f.slp", "PAPM.CO.f.slp", "RAP.MEDIA.CO.f.slp", "COVO2.slp"]

_BLOCKS_SPEC = {
    "PAWP + V-wave": [("PAWP.MEDIA", "log"), ("PAWP.V.AMPL", "yj")],
    "PVR": [("PVR.MEDIA", "yj")],
    "RAP V-Y": [("RAP.VY", "yj")],
    "CI": [("CI", "log")],
    "pressure-flow slopes": [("PAWP.MEDIA.CO.f.slp", "yj"), ("PAPM.CO.f.slp", "log"),
                              ("RAP.MEDIA.CO.f.slp", "yj")],
    "CO/VO2 slope": [("COVO2.slp", "log")],
}


def _wide_patient_table(data_dir):
    d1 = pd.read_table(f"{data_dir}/dataset1.txt")
    d2 = pd.read_table(f"{data_dir}/dataset2.txt")
    d3 = pd.read_table(f"{data_dir}/dataset3.txt")
    wide = pd.concat([d1[["ID", "STEP", "SESSO", "RITMO", "PAWP.MEDIA"]],
                       d2[["PAWP.V.AMPL", "PVR.MEDIA", "RAP.VY", "CI",
                           "PAWP.MEDIA.CO.f.slp", "PAPM.CO.f.slp", "COVO2.slp", "BA"]],
                       d3[["RAP.MEDIA.CO.f.slp"]]], axis=1)
    rows = []
    for pid, g in wide.groupby("ID"):
        g = g.set_index("STEP")
        if not all(s in g.index for s in _STEPS):
            continue
        r = {"ID": pid}
        for v in _STEP_VARS:
            for s in _STEPS:
                r[f"{v}|{s}"] = g.loc[s, v]
        for v in _SLOPES:
            r[v] = g.loc["PEAK", v]
        sex = g.loc["REST", "SESSO"]
        r["SEX_M"] = 1 if sex == "M" else (0 if sex == "F" else np.nan)
        r["BA"] = 1 if g.loc["PEAK", "BA"] == "y" else 0
        r["RITMO"] = g.loc["REST", "RITMO"]
        rows.append(r)
    pat = pd.DataFrame(rows)
    cont_cols = [f"{v}|{s}" for v in _STEP_VARS for s in _STEPS] + _SLOPES
    pat = pat.dropna(subset=cont_cols + ["RITMO", "SEX_M"]).reset_index(drop=True)
    return pat, cont_cols


def _transform(pat):
    out, info = {}, {}
    for v, kind in [(v, kind) for spec in _BLOCKS_SPEC.values() for v, kind in spec]:
        cols = [f"{v}|{s}" for s in _STEPS] if v in _STEP_VARS else [v]
        X = pat[cols].to_numpy(float)
        if kind == "log":
            T = np.log(X)
            info[v] = "log"
        else:
            lam = _stats.yeojohnson(X.ravel())[1]
            T = _stats.yeojohnson(X, lmbda=lam)
            info[v] = f"Yeo-Johnson (lambda={lam:.2f})"
        mean, sd = T.mean(0), T.std(0, ddof=1)
        for k, c in enumerate(cols):
            out[c] = (T[:, k] - mean[k]) / sd[k]
    return pd.DataFrame(out, index=pat.index), info


def load_real_data(data_dir="."):
    """Returns a dict with Xb (list of continuous blocks), cat (categorical
    matrix), m_levels, block/cat names, patient_ids, n, transform_info."""
    pat, cont_cols = _wide_patient_table(data_dir)
    Xs, info = _transform(pat)
    block_cols = {}
    for name, spec in _BLOCKS_SPEC.items():
        cols = []
        for v, _ in spec:
            cols += [f"{v}|{s}" for s in _STEPS] if v in _STEP_VARS else [v]
        block_cols[name] = cols
    Xb = [Xs[cols].to_numpy() for cols in block_cols.values()]
    rhythm_map = {"RS": 0, "FA": 1}
    cat = np.stack([
        pat["SEX_M"].to_numpy(int),
        pat["BA"].to_numpy(int),
        pat["RITMO"].map(rhythm_map).to_numpy(int),
    ], axis=1)
    return dict(Xb=Xb, block_names=list(block_cols.keys()), block_cols=block_cols,
                cat=cat, cat_names=["sex", "BA", "rhythm(2-level, see caveat)"],
                m_levels=[2, 2, 2], n=len(pat), transform_info=info,
                patient_ids=pat["ID"].to_numpy())


# =============================================================================
# MAIN -- run this file directly.
#
# If dataset1.txt/dataset2.txt/dataset3.txt are in the same folder as this
# script, it runs the combined model on YOUR REAL DATA (with visible MCMC
# progress) and saves the posterior draws to combined_model_real_draws.pkl.
# Otherwise it falls back to a quick synthetic sanity check.
# =============================================================================

if __name__ == "__main__":
    import os
    import pickle

    script_dir = os.path.dirname(os.path.abspath(__file__))
    has_real_data = all(os.path.exists(os.path.join(script_dir, f"dataset{k}.txt")) for k in (1, 2, 3))

    if has_real_data:
        print(f"Found dataset1/2/3.txt in {script_dir} -- running on your REAL data.")
        d = load_real_data(script_dir)
        Xb, C, m_levels = d["Xb"], d["cat"], d["m_levels"]
        print(f"n={d['n']}  continuous dim={sum(x.shape[1] for x in Xb)}  "
              f"cat attrs={C.shape[1]} {m_levels}")

        data = Data(X=Xb, C=C, m_levels=m_levels)
        pr = Prior(H=20)
        set_repulsive_hparams(pr, np.concatenate(Xb, axis=1))
        print(f"repulsive prior: delta={pr.delta:.3f} alpha={pr.alpha:.4f}")

        N_ITER, BURN, THIN = 4000, 1000, 3
        out = run_chain(data, pr, n_iter=N_ITER, burn=BURN, thin=THIN, seed=0,
                         verbose=True, print_every=200)

        print("\n--- RESULTS ---")
        print("retained draws:", len(out["K"]))
        print("K_n distribution:", dict(zip(*np.unique(out["K"], return_counts=True))))
        print("median K_n:", np.median(out["K"]), "| median M:", np.median(out["M"]))
        print("split-merge accept rate:", out["sm_accept_rate"], "| trunc_hits:", out["trunc_hits"])
        print("mean Lambda:", out["Lambda"].mean(), "| mean gamma:", out["gamma"].mean())

        out_path = os.path.join(script_dir, "combined_model_real_draws.pkl")
        with open(out_path, "wb") as f:
            pickle.dump({"out": out, "patient_ids": d["patient_ids"], "block_names": d["block_names"],
                         "cat_names": d["cat_names"], "m_levels": m_levels, "prior": pr}, f)
        print(f"Saved posterior draws to {out_path}")

    else:
        print(f"No dataset1/2/3.txt found in {script_dir} -- running the synthetic sanity check instead.")
        rng = np.random.default_rng(42)
        n = 60
        true_labels = rng.integers(0, 3, n)
        centres = np.array([[-3.0, -3.0], [0.0, 3.0], [3.0, -1.0]])
        X1 = centres[true_labels] + rng.standard_normal((n, 2)) * 0.5
        X2 = rng.standard_normal((n, 1)) * 0.3 + (true_labels[:, None] == 1) * 2.0

        true_modes = np.array([[0, 1], [1, 0], [0, 0]])
        m_levels = [2, 2]
        C = np.zeros((n, 2), int)
        for j in range(2):
            flip = rng.random(n) < 0.15
            C[:, j] = np.where(flip, 1 - true_modes[true_labels, j], true_modes[true_labels, j])

        data = Data(X=[X1, X2], C=C, m_levels=m_levels)
        pr = Prior(H=15)
        set_repulsive_hparams(pr, np.concatenate([X1, X2], axis=1))
        print(f"(repulsive: delta={pr.delta:.3f}, alpha={pr.alpha:.4f})")
        out = run_chain(data, pr, n_iter=800, burn=200, thin=2, seed=1, verbose=True, print_every=100)
        print(f"retained draws: {len(out['K'])}")
        print(f"median K_n: {np.median(out['K']):.1f} (true number of groups: 3)")
        print(f"median M: {np.median(out['M']):.1f}")
        print(f"split-merge acceptance rate: {out['sm_accept_rate']:.3f}")
        print(f"truncation hits: {out['trunc_hits']} (should be 0)")
        print(f"mean Lambda: {out['Lambda'].mean():.2f}, mean gamma: {out['gamma'].mean():.2f}")
        print("Sanity check passed: everything runs end-to-end in one file." if len(out["K"]) > 0 else "FAILED")
