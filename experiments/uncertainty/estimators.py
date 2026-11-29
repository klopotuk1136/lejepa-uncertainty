"""
Estimators: the building blocks of the readouts. Each estimator returns one value per probe
state; a readout (evaluate.READOUTS) is a sum of them and estimates log det Sigma*(z), the
true noise, up to a constant.

    residual            log det Sigma_hat            needs many next states of each probe state
    geometry            -2 log|det J|, J = dh/dz     needs the observer (to differentiate z -> x -> h)
    labelled_geometry   2 log|det B|,  B = dz/dh     needs labelled frames (frames with known z)
    step_size           how far h moves per step     needs logged consecutive frames
    density_excess      how much denser h is than a Gaussian    needs logged frames

Why they work. Over one small noise step the encoder is close to linear, so the noise seen in
the embedding is Sigma_hat = J Sigma* J^T, i.e.

    log det Sigma* = log det Sigma_hat - 2 log|det J|      (identity A)

residual + geometry uses J directly; residual + labelled geometry uses B ~ J^-1, fitted from
labelled frames instead. With Gaussian latents, -2 log|det J| also equals 2 log p_h(h) + |z|^2
+ const (identity B, change of variables); density_excess measures this with the Gaussian
fitted to h standing in for |z|.
"""

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.stats import gaussian_kde, multivariate_normal
from torch.func import jacrev, vmap


# =============================================================================
# Embeddings and the Jacobian
# =============================================================================

@torch.no_grad()
def embed_observations(encoder, x, chunk=4096):
    """h = encoder(x), in chunks so large batches fit in memory. Returns a CPU tensor."""
    device = next(encoder.parameters()).device
    return torch.cat([encoder(x[i:i + chunk].to(device)).cpu() for i in range(0, len(x), chunk)])


def embed_states(encoder, observer, z, chunk=4096):
    """h = encoder(observe(z)), observing one chunk at a time (rendering is slow and big)."""
    device = next(encoder.parameters()).device
    return torch.cat([embed_observations(encoder, observer.observe(z[i:i + chunk].to(device)))
                      for i in range(0, len(z), chunk)])


def jacobian(encoder, observer, z, eps=0.1, chunk=4096):
    """J(z) = dh/dz for the whole map z -> x -> h, shape (n, d, d).

    Differentiable observers use autograd. Others use central differences
    (h(z + eps e_j) - h(z - eps e_j)) / 2 eps along each latent direction e_j.
    """
    device = next(encoder.parameters()).device
    z = z.to(device)
    if observer.differentiable:
        def h_of_z(one_z):
            return encoder(observer.observe(one_z.unsqueeze(0))).squeeze(0)
        return torch.cat([vmap(jacrev(h_of_z))(z[i:i + chunk]).detach().cpu()
                          for i in range(0, len(z), chunk)])
    columns = []
    for j in range(z.shape[1]):
        step = torch.zeros_like(z)
        step[:, j] = eps
        h_plus = embed_states(encoder, observer, z + step, chunk)
        h_minus = embed_states(encoder, observer, z - step, chunk)
        columns.append((h_plus - h_minus) / (2 * eps))
    return torch.stack(columns, dim=-1)


def residual_covariance(h_views):
    """Sigma_hat for each probe state: the covariance of the embeddings of its next states.
    h_views: (n_views, n_probe, d)  ->  (n_probe, d, d)."""
    centred = h_views - h_views.mean(0, keepdim=True)
    return torch.einsum("vpi,vpj->pij", centred, centred) / (len(h_views) - 1)


def labelled_jacobian(h_probe, sigma_hat, h_labels, z_labels, min_frames=30, chunk=64):
    """B = dz/dh at each probe state (~ J^-1), from labelled frames: frames whose true state z
    is known, as when physical state is read out of frozen embeddings.

    At each probe embedding h_p, a weighted linear fit z ~ z_hat + B (h - h_p) over the
    labelled frames. The weights are Gaussian in h with covariance Sigma_hat (one noise step,
    the scale the residual is measured on); where fewer than about `min_frames` frames lie that
    close, the window is widened until the min_frames-th nearest frame sits at two window
    widths. The labels are single frames, not transitions: they carry no noise information and
    only fix the units of z.

    h_probe (n, d), sigma_hat (n, d, d), h_labels (m, d), z_labels (m, d)  ->  B (n, d, d), float64.
    """
    hp, S, hl, zl = (torch.as_tensor(a).detach().cpu().double() for a in (h_probe, sigma_hat, h_labels, z_labels))
    ridge = 1e-9 * torch.eye(hp.shape[1] + 1, dtype=torch.float64)
    Bs = []
    for i in range(0, len(hp), chunk):
        diff = hl[None] - hp[i:i + chunk, None]                                         # (c, m, d)
        m2 = torch.einsum("cmi,cij,cmj->cm", diff, torch.linalg.inv(S[i:i + chunk]), diff)  # Mahalanobis^2
        widen = torch.clamp(torch.kthvalue(m2, min_frames, dim=1).values / 4.0, min=1.0)
        w = torch.exp(-0.5 * m2 / widen[:, None])
        X = torch.cat([torch.ones_like(diff[..., :1]), diff], dim=-1)                   # (c, m, 1 + d)
        XtWX = torch.einsum("cm,cmi,cmj->cij", w, X, X)
        XtWz = torch.einsum("cm,cmi,mj->cij", w, X, zl)
        beta = torch.linalg.solve(XtWX + ridge, XtWz)                                   # (c, 1 + d, d)
        Bs.append(beta[:, 1:, :].transpose(1, 2))                                       # B[a, b] = dz_a / dh_b
    return torch.cat(Bs)


# =============================================================================
# Estimators: one estimate per probe state
# =============================================================================

def residual(sigma_hat):
    """log det Sigma_hat: the noise as seen in the embedding. Needs: next states sampled
    from each probe state (a simulator)."""
    return torch.linalg.slogdet(sigma_hat.double())[1]


def geometry(J):
    """-2 log|det J|: large where the encoder squeezes. Needs: J of the full map z -> h.
    float64: where the encoder folds space, det J is so small that float32 rounds it to 0."""
    return -2 * torch.linalg.slogdet(J.double())[1]


def labelled_geometry(B):
    """2 log|det B|, B = dz/dh fitted on labelled frames: the same squeeze as geometry, without
    differentiating through the observer."""
    return 2 * torch.linalg.slogdet(B.double())[1]


def step_size(h_t, h_next, h_probe, k=200):
    """2 log of the mean squared embedding step ||h(x_t+1) - h(x_t)||^2 over the k logged
    frames whose embedding is nearest to each probe embedding. Needs: consecutive frames."""
    squared_steps = ((h_next - h_t) ** 2).sum(1).numpy()
    _, nearest = cKDTree(h_t.numpy()).query(h_probe.numpy(), k=k)
    return torch.from_numpy(2 * np.log(squared_steps[nearest].mean(1)))


def density_excess(h_data, h_probe):
    """2 [log p(h) - log N(h)]: how much denser the embeddings are than the Gaussian fitted
    to them. p is a kernel density estimate of the logged embeddings. Needs: embeddings of
    observed frames, and that the true latents are (close to) Gaussian, which fixes the
    coordinates the noise is measured in."""
    data = h_data.double().numpy()
    probe = h_probe.double().numpy()
    log_p = np.log(gaussian_kde(data.T)(probe.T))
    log_gauss = multivariate_normal(data.mean(0), np.cov(data.T)).logpdf(probe)
    return torch.from_numpy(2 * (log_p - log_gauss))
