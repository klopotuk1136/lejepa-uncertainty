"""
Estimators: the building blocks of the readouts. Each estimator returns one value per probe
state; a readout (evaluate.READOUTS) is a sum of them and estimates log det Sigma*(z), the
true noise, up to a constant.

    residual            log det Sigma_hat            needs many next states of each probe state
    (variance head)     log det Sigma_head           needs two next states of many states: residual()
                                                     of the covariance a head on the frozen encoder predicts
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
    """h = encoder(x)"""
    device = next(encoder.parameters()).device
    return torch.cat([encoder(x[i:i + chunk].to(device)).cpu() for i in range(0, len(x), chunk)])


def embed_states(encoder, observer, z, chunk=4096):
    """h = encoder(observe(z))"""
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


def labelled_jacobian(h_probe, sigma_hat, h_labels, z_labels, min_frames=30):
    """B = dz/dh at each probe state (~ J^-1), from labelled frames: frames whose true state z
    is known, as when physical state is read out of frozen embeddings.

    At each probe embedding h_p, a weighted linear fit z ~ z_hat + B (h - h_p) over the
    labelled frames. The weights are Gaussian in h with covariance Sigma_hat (one noise step,
    the scale the residual is measured on); where fewer than about `min_frames` frames lie that
    close, the window is widened until the min_frames-th nearest frame sits at two window
    widths. The labels are single frames, not transitions: they carry no noise information and
    only fix the units of z.
    """
    
    
    hp = torch.as_tensor(h_probe).detach().cpu().double()
    S = torch.as_tensor(sigma_hat).detach().cpu().double()
    hl = torch.as_tensor(h_labels).detach().cpu().double()
    zl = torch.as_tensor(z_labels).detach().cpu().double()

    ridge = 1e-9 * torch.eye(hp.shape[1] + 1, dtype=torch.float64)
    diff = hl[None] - hp[:, None]                                                       # (n, m, d)
    m2 = torch.einsum("nmi, nij, nmj -> nm", diff, torch.linalg.inv(S), diff)               # Mahalanobis^2
    widen = torch.clamp(torch.kthvalue(m2, min_frames, dim=1).values / 4.0, min=1.0)
    w = torch.exp(-0.5 * m2 / widen[:, None])
    X = torch.cat([torch.ones_like(diff[..., :1]), diff], dim=-1)                       # (n, m, 1 + d)
    XtWX = torch.einsum("nm,nmi,nmj->nij", w, X, X)
    XtWz = torch.einsum("nm,nmi,mj->nij", w, X, zl)
    beta = torch.linalg.solve(XtWX + ridge, XtWz)                                       # (n, 1 + d, d)
    return beta[:, 1:, :].transpose(1, 2)                                               # B[a, b] = dz_a / dh_b


# =============================================================================
# Variance head: Sigma_hat learned on top of the frozen encoder
# =============================================================================

class VarianceHead(torch.nn.Module):
    """Sigma(h): a small MLP on a frozen embedding h that predicts the covariance of the next
    state's embedding, Cov(h(z') | z), at h = h(z).

    The MLP outputs the entries of a lower-triangular L, its diagonal as logs, and
    Sigma = L L^T: always positive definite. Inputs are standardised with the training
    embeddings' mean and std (buffers), so whitened or InfoNCE embeddings work too.
    """

    def __init__(self, d, hidden=128):
        super().__init__()
        self.d = d
        self.net = torch.nn.Sequential(
            torch.nn.Linear(d, hidden), torch.nn.SiLU(),
            torch.nn.Linear(hidden, hidden), torch.nn.SiLU(),
            torch.nn.Linear(hidden, d * (d + 1) // 2))
        rows, cols = torch.tril_indices(d, d)
        self.register_buffer("rows", rows, persistent=False)
        self.register_buffer("cols", cols, persistent=False)
        self.register_buffer("h_mean", torch.zeros(d))
        self.register_buffer("h_std", torch.ones(d))

    def cholesky(self, h):
        out = self.net((h - self.h_mean) / self.h_std)
        L = out.new_zeros(len(h), self.d, self.d)
        L[:, self.rows, self.cols] = out
        return torch.tril(L, -1) + torch.diag_embed(torch.diagonal(L, dim1=1, dim2=2).exp())

    def forward(self, h):
        L = self.cholesky(h)
        return L @ L.transpose(1, 2)


def gaussian_nll(L, y):
    """Mean of -log N(y; 0, L L^T) over the batch, without the constant."""
    white = torch.linalg.solve_triangular(L, y.unsqueeze(-1), upper=False).squeeze(-1)    # L^-1 y
    return (torch.diagonal(L, dim1=1, dim2=2).log().sum(1) + 0.5 * (white ** 2).sum(1)).mean()


def fit_variance_head(h_states, h_next_pair, hidden=128, steps=5000, batch=1024, lr=1e-3):
    """Train a VarianceHead on the frozen embeddings of many states and two next states of each.

    h_states (n, d): h(z) of each state; h_next_pair (2, n, d): h(z'_1), h(z'_2) of two next
    states drawn independently from it (the pairs LeJEPA trains on in 2-D). The two share the
    mean E[h(z') | z], so their difference has mean zero whatever the drift, and covariance
    2 Cov(h(z') | z). The head is therefore trained by Gaussian NLL on
    y = (h(z'_1) - h(z'_2)) / sqrt 2 ~ N(0, Sigma(h(z))), with no mean head.

    It is conditioned on the state's own embedding h(z), not on one of the two next states:
    given z'_1, z'_2 is pulled back towards the mean (E[z'_2 | z'_1] = rho^2 z'_1 for the
    Gaussian step), and the drift would come back.

    Returns the head in eval mode, on the device of h_states.
    """
    y = (h_next_pair[0] - h_next_pair[1]) / 2 ** 0.5
    head = VarianceHead(h_states.shape[1], hidden).to(h_states.device)
    head.h_mean.copy_(h_states.mean(0))
    head.h_std.copy_(h_states.std(0).clamp_min(1e-8))
    last = head.net[-1]                      # start from the best constant diagonal Sigma
    with torch.no_grad():
        last.weight.zero_()
        last.bias.zero_()
        last.bias[head.rows == head.cols] = 0.5 * torch.log((y ** 2).mean(0))

    opt = torch.optim.Adam(head.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    with torch.enable_grad():                # also when evaluate() is called under no_grad
        for _ in range(steps):
            i = torch.randint(len(y), (batch,), device=y.device)
            loss = gaussian_nll(head.cholesky(h_states[i]), y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
            schedule.step()
    return head.eval()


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
