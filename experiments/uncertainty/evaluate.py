"""
Evaluation: compute every readout map for one trained encoder and score it against the
true noise.

    maps, scores = evaluate(encoder, observer, world, settings, logged=None, labelled=None)

maps   one value per probe state (the disc |z| <= 3 of a 40 x 40 grid, 1184 states):
       true_noise (log det Sigma*), every readout, plus z, h, Sigma_hat, J, B, and
       Sigma_head and B_head (the variance head's covariance, and B fitted with it as window)
scores per readout: Spearman rho and R^2 (offset free) against the true noise, on the whole
       probe disc ("rho: <readout>") and on each inner disc ("rho: <readout> [|z|<=2]");
       plus linearization_error, a check of the identity the Jacobian readouts rest on

All sampling inside evaluate() starts from `settings["seed"]`, so evaluating the same
encoder twice gives the same numbers.
"""

import math

import numpy as np
import torch

from . import estimators as est

DEFAULTS = {
    "seed": 0,
    "probe_radius": 3.0,     # probe states: a disc, not the square. The square's corners
    "probe_grid": 40,        # (|z| up to 4.2) were almost never seen in training.
    "inner_radii": [2.0],    # also score on these smaller discs (Reacher: away from the angle wrap)
    "n_views": 256,          # next states per probe state for the residual
    "view_chunk": 1184,      # probe states whose views are embedded together (memory)
    "fd_eps": None,          # finite-difference step (observers without autograd); None = one noise step
    "n_labels": 10_000,      # labelled frames for the labelled readout
    "label_frames": 30,      # labelled frames the readout's window holds at least
    "n_logged": 100_000,     # logged frames for step_size and density_excess
    "k_neighbours": 200,     # logged frames averaged per probe state by step_size
    "n_head_states": 100_000,  # states the variance head trains on, two next states each
    "head_hidden": 128,      # width of the variance head's two hidden layers
    "head_steps": 5000,      # Adam steps (batch 1024) for the variance head
}

# Readouts that get a map and a score. Each is a sum of estimator maps.
READOUTS = {
    "residual": ["residual"],
    "geometry": ["geometry"],
    "residual + geometry": ["residual", "geometry"],
    "labelled geometry": ["labelled_geometry"],
    "residual + labelled geometry": ["residual", "labelled_geometry"],
    "step size": ["step_size"],
    "density excess": ["density_excess"],
    "step size + density excess": ["step_size", "density_excess"],
    # the variance head in place of the residual; its labelled readout uses Sigma_head as window
    "variance head": ["variance_head"],
    "variance head + geometry": ["variance_head", "geometry"],
    "variance head + labelled geometry": ["variance_head", "labelled_geometry_head"],
}


def probe_states(radius=3.0, n_grid=40):
    """The probe states: an n_grid x n_grid grid on [-radius, radius]^2, kept inside the disc."""
    g = torch.linspace(-radius, radius, n_grid)
    z = torch.stack(torch.meshgrid(g, g, indexing="ij"), dim=-1).reshape(-1, 2)
    return z[z.norm(dim=1) <= radius]


def evaluate(encoder, observer, world, settings=None, logged=None, labelled=None):
    """All readout maps and scores for one encoder.

    logged:   optional (x_t, x_next) observations of consecutive frames, for step_size and
              density_excess (Reacher passes its prerendered training pairs).
    labelled: optional (x, z) observations with their true states, for the labelled readout
              (Reacher passes the paper's eval set). At most n_labels of them are used.
    Either one, if None, is simulated from the world and the observer.
    """
    s = {**DEFAULTS, **(settings or {})}
    was_training = encoder.training
    encoder.eval()
    torch.manual_seed(s["seed"])

    z = probe_states(s["probe_radius"], s["probe_grid"])
    maps = {"z": z, "true_noise": world.log_det_true_noise(z).float()}
    h = est.embed_states(encoder, observer, z)
    maps["h"] = h

    # residual: embed many next states of every probe state
    covs = []
    for i in range(0, len(z), s["view_chunk"]):
        z_views = world.sample_next(z[i:i + s["view_chunk"]], s["n_views"])     # (V, p, d)
        V, p, d = z_views.shape
        h_views = est.embed_states(encoder, observer, z_views.reshape(V * p, d))
        covs.append(est.residual_covariance(h_views.reshape(V, p, -1)))
    maps["sigma_hat"] = torch.cat(covs)
    parts = {"residual": est.residual(maps["sigma_hat"])}

    # geometry: the Jacobian of z -> x -> h, step = one noise step of the paper's channel
    # (draws no random numbers)
    eps = s["fd_eps"] or math.sqrt(1 - world.rho ** 2)
    maps["J"] = est.jacobian(encoder, observer, z, eps=eps)
    parts["geometry"] = est.geometry(maps["J"])

    # logged frames: step size and density excess
    if logged is None:
        z_t = world.sample_states(s["n_logged"])
        z_next = world.sample_next(z_t, 1)[0]
        h_t, h_next = est.embed_states(encoder, observer, z_t), est.embed_states(encoder, observer, z_next)
    else:
        h_t, h_next = est.embed_observations(encoder, logged[0]), est.embed_observations(encoder, logged[1])
    parts["step_size"] = est.step_size(h_t, h_next, h, s["k_neighbours"])
    parts["density_excess"] = est.density_excess(h_t, h)

    # labelled frames: the labelled readout (drawn last, so the maps above match earlier runs)
    if labelled is None:
        z_labels = world.sample_states(s["n_labels"])
        h_labels = est.embed_states(encoder, observer, z_labels)
    else:
        keep = torch.randperm(len(labelled[1]))[:s["n_labels"]]
        h_labels = est.embed_observations(encoder, labelled[0][keep])
        z_labels = torch.as_tensor(labelled[1])[keep]
    B = est.labelled_jacobian(h, maps["sigma_hat"], h_labels, z_labels, s["label_frames"])
    parts["labelled_geometry"] = est.labelled_geometry(B)
    maps["B"] = B.float()

    # variance head: Sigma_hat learned on the frozen encoder from two next states of many
    # states, instead of many next states of each probe state (drawn after everything above)
    z_states = world.sample_states(s["n_head_states"])
    z_pair = world.sample_next(z_states, 2)                                          # (2, n, d)
    h_states = est.embed_states(encoder, observer, z_states)
    h_pair = est.embed_states(encoder, observer, z_pair.reshape(-1, z_pair.shape[-1]))
    device = next(encoder.parameters()).device
    head = est.fit_variance_head(h_states.to(device), h_pair.reshape(2, len(z_states), -1).to(device),
                                 s["head_hidden"], s["head_steps"])
    with torch.no_grad():
        maps["sigma_head"] = head(h.to(device)).cpu()
    parts["variance_head"] = est.residual(maps["sigma_head"])
    B_head = est.labelled_jacobian(h, maps["sigma_head"], h_labels, z_labels, s["label_frames"])
    parts["labelled_geometry_head"] = est.labelled_geometry(B_head)
    maps["B_head"] = B_head.float()

    scores = score(maps, parts, s)
    scores["linearization_error"] = linearization_error(maps["sigma_hat"], maps["J"], world.true_noise(z))
    if was_training:
        encoder.train()
    return maps, scores


def score(maps, parts, settings):
    """Sum the estimator maps (parts) into the READOUTS, store them in maps, and score each
    against the true noise on the whole probe disc and on each inner disc."""
    truth = maps["true_noise"].double()
    radius = maps["z"].norm(dim=1)
    regions = {"": torch.ones_like(radius, dtype=torch.bool)}
    regions.update({f" [|z|<={r:g}]": radius <= r + 1e-9 for r in settings["inner_radii"]})
    scores = {}
    for name, needed in READOUTS.items():
        maps[name] = sum(parts[k].double() for k in needed).float()
        for suffix, inside in regions.items():
            scores[f"rho: {name}{suffix}"] = spearman(maps[name][inside], truth[inside])
            scores[f"R2: {name}{suffix}"] = r2_offset_free(maps[name][inside], truth[inside])
    return scores


# =============================================================================
# Scores
# =============================================================================

def is_constant(x, rtol=1e-6):
    """True if x has no real spread (the paper's world: the same noise everywhere). Then
    every score is undefined. A plain std() test fails here: float32 rounding gives a
    constant field a tiny spread, and scores fitted to it would be pure noise."""
    x = torch.as_tensor(x).double()
    return bool((x.max() - x.min()) <= rtol * x.abs().max().clamp_min(1e-12))


def finite_only(a, b):
    """Both as float arrays, keeping only the states where both are finite. A readout can be
    infinite where the encoder folds space flat (det J = 0)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    keep = np.isfinite(a) & np.isfinite(b)
    return a[keep], b[keep]


def spearman(a, b):
    """Rank correlation: the Pearson correlation of the ranks."""
    a, b = finite_only(a, b)
    if is_constant(b):
        return float("nan")
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def r2_offset_free(pred, truth):
    """R^2 of pred as an estimate of truth, allowing one additive constant (log det is only
    recovered up to a constant) but no rescaling."""
    pred, truth = finite_only(pred, truth)
    if is_constant(truth):
        return float("nan")
    diff = (pred - pred.mean()) - (truth - truth.mean())
    return float(1 - diff.var() / truth.var())


def linearization_error(sigma_hat, J, sigma_star):
    """Median over probe states of ||Sigma_hat - J Sigma* J^T|| / ||Sigma_hat||: tests the
    identity the Jacobian readouts rest on. Small = the noise steps are small enough for the
    encoder to look linear over them (on Reacher it also shows whether fd_eps fits)."""
    sigma_hat, J, sigma_star = sigma_hat.double(), J.double(), sigma_star.double()
    predicted = J @ sigma_star @ J.transpose(-1, -2)
    err = (sigma_hat - predicted).flatten(1).norm(dim=1) / sigma_hat.flatten(1).norm(dim=1)
    return err.median().item()
