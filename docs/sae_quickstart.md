# Quickstart: using the trained SAEs to find atmospheric phenomena

*Madelyn Mathai (euh7ys), 2026-12-01. Repo: `github.com/mathaim/climate_xai`.*

We trained sparse autoencoders (SAEs) on the internal activations of GraphCast
(Google's weather model). Each SAE breaks the model's internal state at one
layer into **4096 concepts**. At every timestep and every grid node, each
concept is either off (0) or on with some strength. A concept "fires" where
its value is > 0. We found concepts for atmospheric rivers and ENSO; the goal
here is for you to look for other phenomena. **You do not need to train
anything** — the models are done.

## Step 0 — Access

- GitHub invite to `mathaim/climate_xai` (ask Madelyn), then clone your own
  copy onto Rivanna: `git clone git@github.com:mathaim/climate_xai.git`
  (add an SSH key to your GitHub account first, or use HTTPS with a token —
  the repo is private).
- Read access to `/project/AikyamLab/` on Rivanna (ask Chirag to add you).

## Step 1 — Setup

From the repo root:

    conda env create -f configs/environment_inference.yml
    conda activate graphcast_sae

That installs the five packages this workflow needs (torch, numpy, pandas,
pyarrow, matplotlib). Ignore `configs/environment.yml` — it recreates
Madelyn's full environment, including several GB of packages from an
unrelated project.

Run everything **from the repo root** with `PYTHONPATH=.`.

## The files that matter

| File | What it does | What you change |
|---|---|---|
| `analysis/lib/sae_features.py` | Loads any of the 6 trained SAEs and encodes activations correctly. `load_sae(name, device)` returns the model; `encode(model, arch, x)` turns activations into concept values; `act_file(c, timestamp)` gives the path of the activation file for a timestep; `build_features(...)` encodes many timesteps into per-region firing rates. | Nothing (paths are already correct on Rivanna). This is the only correct way to load/encode — **do not write your own loader**; the two architectures normalize their inputs differently and getting it wrong produces plausible-looking nonsense. |
| `analysis/lib/regions.py` | Converts between time index and date (`index_to_datetime`; index 1 = 1979-01-01 00:00, 6-hourly through 2017) and defines our 4 study regions with their grid nodes. | Add your own region(s) if you need different ones. |
| `analysis/enso/enso_final.py` | Worked example of finding concepts for a phenomenon from a **numerical index**: computes seasonal-mean firing per concept, correlates against the ONI El Niño index, applies a significance cutoff for testing 4096 things at once. | Copy it. Replace the ONI index with your phenomenon's index, and the season/region choices. |
| `analysis/enso/enso_validate.py` | The validation step for the above: leave-one-year-out check that a correlation is not driven by a few years. | Copy alongside your version of `enso_final.py`. |
| `analysis/census/census_effectsize.py` | Worked example of finding concepts from **event labels** (yes/no per timestep+region): statistical test of "does this concept fire more during events" for all 4096 concepts. | Copy it. Replace the AR labels with your event labels. |

Everything else in the repo you can ignore for this task: `train/` and
`extraction/` (how the models and data were made), `nesting/` and
`adaptedsaebench/` (paper-specific analyses), `steering/` (editing concepts
inside GraphCast forecasts — useful later if you want to test whether a
concept you found actually *causes* anything, ask Madelyn).

## Which SAE to use

Start with `matry_L8` (Matryoshka architecture, GraphCast layer 8). It is the
best-studied one. Useful property: its 4096 concepts are ordered in nested
tiers — indices below 256 are the broadest, most general concepts; higher
indices are more specific. The other options are `plain_L8`, and both
architectures at layers 0 and 15.

## Step 2 — Smoke test (10 min, CPU)

```python
# PYTHONPATH=. from the repo root
import numpy as np, pandas as pd, torch
from analysis.lib.sae_features import load_sae, encode, act_file

m, c, fmin, frng = load_sae("matry_L8", "cpu")

x = np.load(act_file(c, pd.Timestamp("1997-01-15T12")))
x = x.reshape(x.shape[0], -1).astype(np.float32)   # files can be (40962,1,512); make them (40962,512)

if fmin is not None:                                # matry: scale inputs first; plain: skip (fmin is None)
    x = 2.0 * (x - fmin) / frng - 1.0

with torch.no_grad():
    code = encode(m, c["arch"], torch.from_numpy(x))  # (40962 nodes, 4096 concepts)

assert ((code > 0).sum(1) == 32).all()   # exactly 32 concepts fire per node, always
print("concept 99 fires on", int((code[:, 99] > 0).sum()), "of 40962 nodes")
```

Concept 99 is your positive control: it tracks atmospheric-river intensity,
so on this date (a strong AR) it should fire on a large share of nodes. If it
doesn't, the input scaling step went wrong.

## Step 3 — Build a sample to search over

Do not encode all 56,980 timesteps (4.4 TB). Take every Nth timestep
(2,000–8,000 steps is plenty) and save, for each concept, its firing rate in
your region(s) of interest per timestep. Copy the loop in `build_features`
inside `analysis/lib/sae_features.py`. Run it as a SLURM job on a GPU, and
make it save partial results as it goes — jobs here die at the walltime and
you lose everything that wasn't saved.

Shortcut: if your phenomenon overlaps atmospheric-river events, the encoding
is already done — `/project/AikyamLab/madelyn/GraphCast/AtmosphericRivers/intensity_pipeline/sae_features/`
has all AR events 1979–2017 pre-encoded through all 6 SAEs
(load with `analysis/lib/_load.py`).

## Step 4 — Scan, then validate

Correlate the 4096 firing-rate series with your phenomenon's index (ENSO
template), or test firing during vs. outside your events (census template).
With 4096 tests, correct for multiple comparisons — the templates show how.
Then, before believing a hit:

- check it on held-out years (`enso_validate.py` pattern);
- map **where** the concept fires, globally — never judge a concept through
  one region's window; several "regional" concepts turned out to span both
  hemispheres.

## Known traps

1. **Scaling:** matry inputs must be scaled with `feature_min/max` before
   `encode`; plain inputs must be passed raw (encode scales them itself).
   The snippet above handles both.
2. **File shape:** activation files can be `(40962, 1, 512)` — always reshape
   to `(40962, 512)` first.
3. **Stuck concepts:** a concept firing at the same nodes on ~every timestep
   is encoding terrain (coastlines, mountains), not weather. We have a whole
   family of these (concept 340). Check firing rate over time and seasonality
   before claiming a phenomenon.
4. **Tracking is not causing:** a concept can track a phenomenon perfectly
   and still have no effect when edited inside the model (our concept 3153).
   Word findings as "associated with" unless you've run the steering tests.
5. Concept numbers are specific to one (architecture, layer) pair — concept
   99 in `matry_L8` has no relation to concept 99 anywhere else.

Questions → Madelyn (euh7ys).
