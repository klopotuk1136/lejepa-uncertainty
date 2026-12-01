# `uncertainty/`: reading uncertainty off a LeJEPA encoder

The paper (Klindt, LeCun & Balestriero) assumes the noise in the world is the same
everywhere. This package trains LeJEPA in worlds where it is not, and tests readouts
that recover how noisy each state is from the trained encoder.

The paper's code (everything outside this folder) is used as is. The only change to it
is one argument, `transition_fn`, in `lejepa_id/engine.py`; without it the engine
behaves exactly like the original.

Run every command from `experiments/`.

## The pieces

| File | What it holds | Interface |
|---|---|---|
| `worlds.py` | how the state moves, and the true noise | `sample_states(n)`, `sample_next(z, n_views)`, `true_noise(z)` |
| `observers.py` | how a state becomes an observation | `observe(z)`, `differentiable` |
| `estimators.py` | the readouts' building blocks | functions returning one value per probe state |
| `evaluate.py` | runs every readout and scores it against the true noise | `evaluate(encoder, observer, world)` |
| `run.py` | config -> train (paper's code) -> evaluate -> save; or re-evaluate saved runs | command line |
| `plots.py` | pictures from saved results | command line |
| `configs/` | `copula.yaml` (2-D, the 150-run sweep), `reacher.yaml` | |

**Worlds.** `PaperWorld`: the paper's channel, z' = ρz + √(1−ρ²)η. `CopulaWorld(rho, mix)`:
each coordinate takes the paper's step with probability 1 − mix and a Clayton-copula step
with probability mix. Clayton noise is small for low z and large for high z; both steps
have correlation ρ, and z' stays exactly N(0, 1).

| mix | 0 | 0.25 | 0.5 | 0.75 | 0.9 | 1 |
|---|---|---|---|---|---|---|
| noise contrast | 1.0 (paper's world) | 2.3 | 3.2 | 4.2 | 5.6 | 13.1 |

**Observers.** `Mixing2D` (spiral, banana, sinusoid), `CouplingFlow` (the paper's "nvp"),
`ReacherCamera` (64×64 frames of the DMC Reacher arm at joint angles z). All 2-D mixings
preserve area.

**Readouts.** Each estimates log det Σ*(z), the true noise, up to a constant. Over one small
noise step the encoder is close to linear, so Σ̂ ≈ J Σ* Jᵀ and
log det Σ* = log det Σ̂ − 2 log|det J|.

| readout | needs | idea |
|---|---|---|
| `residual` | many next states from the same state (a simulator) | log det Σ̂, the spread of the next state's embedding |
| `variance head` | two next states from each of many states | log det Σ_head: a small MLP on the frozen encoder maps h(z) to Σ̂, trained by Gaussian NLL on h(z′₁) − h(z′₂). The two share the drift, so the difference has mean zero and no mean head is needed |
| `geometry` | the observation function (to differentiate z → x → h) | −2 log\|det J\|: how much the encoder squeezes space around z |
| `labelled geometry` | labelled frames (frames with known z) | 2 log\|det B\|, B = dz/dh from a local linear fit z ≈ ẑ + B(h − h_p) on the labelled frames near each probe state; B ≈ J⁻¹ |
| `step size` | a log of consecutive frames | how far the embedding moves per step near z |
| `density excess` | embeddings of observed frames | squeezed regions pile up: denser than a Gaussian |

Combinations are sums: `residual + geometry`, `residual + labelled geometry` (no derivative
through the observer; the labels fix only the units of z, they carry no noise information),
`step size + density excess` (needs neither a simulator nor the mixing),
`variance head + geometry` and `variance head + labelled geometry` (the head's Σ also sets
the labelled readout's window, so no step uses more than two next states per state).
Scores: Spearman ρ and R² (offset free) against log det Σ*, on the probe states (a 40×40
grid on [−3, 3]², inside the disc |z| ≤ 3), and again on the inner disc |z| ≤ 2 (keys
ending in `[|z|<=2]`). Diagnostic: `linearization_error` (‖Σ̂ − J Σ* Jᵀ‖ / ‖Σ̂‖).

## Commands

```bash
# one run, or the whole sweep of a config (finished runs are skipped)
python -m uncertainty.run --config uncertainty/configs/copula.yaml --run spiral --world mix=0.75 --seed 1337
python -m uncertainty.run --config uncertainty/configs/copula.yaml --sweep --list
python -m uncertainty.run --config uncertainty/configs/copula.yaml --sweep

# saved runs with the current readouts and evaluation settings, no retraining (overwrites maps and scores)
python -m uncertainty.run --config uncertainty/configs/copula.yaml --sweep --evaluate-only

# pictures
python -m uncertainty.plots world    results/uncertainty/copula/spiral_copula_mix=0.75_seed=1337.pt
python -m uncertainty.plots readouts results/uncertainty/copula/spiral_copula_mix=0.75_seed=1337.pt
python -m uncertainty.plots readouts <file.pt> --panels "step size" "density excess" "step size + density excess"
python -m uncertainty.plots sweep    results/uncertainty/copula --runs spiral banana sinusoid nvp_mlp
```

Reacher (needs `dm_control` and an OpenGL context; on Windows a desktop session):

```bash
python -m uncertainty.run --config uncertainty/configs/reacher.yaml --sweep
python -m uncertainty.run --config uncertainty/configs/reacher.yaml --sweep --evaluate-only
python -m uncertainty.plots reacher results/uncertainty/reacher/reacher_copula_mix=0.9_seed=0.pt
```

The Reacher renderer is not differentiable, so J = dh/dz is a central difference with step
`fd_eps` (radians). It should be about one noise step (√(1−ρ²) = 0.31): at 0.1 the
fingertip moves 1–2 pixels and J measures pixel steps (linearization error 2–3.5).
Reacher's labelled frames are the paper's eval set (10k frames with their angles); in 2-D
they are drawn from the world.

## What a run saves

`<out>/<run>_<world tag>_seed=<seed>.json`: settings, identifiability metrics (`r2_hz`,
...), every score (`"rho: residual + geometry"`, `"R2: ... [|z|<=2]"`,
`linearization_error`), training curves.

`<same name>.pt`: `result` (the json contents), `encoder_state`, `maps` (z, h, true_noise,
every readout, sigma_hat, J, B, sigma_head and B_head on the probe states), `plot` (100k points z, x, h;
Reacher: the 10k eval frames' z and h).

## Adding things

- **A world:** subclass `World` in `worlds.py`, implement `sample_next` and `true_noise`
  (the full d×d covariance), add it to `make_world`. Check that z' keeps the distribution
  of z (the training loop draws z from `source_dist`, not from the world).
- **An observer:** subclass `Observer` in `observers.py`, add it to `make_observer`.
- **A readout:** write the estimator in `estimators.py`, compute it in `evaluate()`, and
  name the combination in `READOUTS`. Then `run.py --evaluate-only` adds it to saved runs.
