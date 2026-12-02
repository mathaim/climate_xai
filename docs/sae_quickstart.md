# Quickstart: using the trained SAEs to find atmospheric phenomena

*Madelyn Mathai, 2026-12-01. Repo: `github.com/mathaim/climate_xai`.*

We trained sparse autoencoders (SAEs) on the internal activations of GraphCast
(Google's weather model). Each SAE breaks the model's internal state at one
layer into **4096 concepts**. At every timestep and every grid node, each
concept is either off (0) or on with some strength. A concept "fires" where
its value is > 0. We found concepts for atmospheric rivers and ENSO; the goal
here is for you to look for other phenomena. **You do not need to train
anything, and you do not need UVA cluster access** — models and data are on
Hugging Face.

## Step 0 — Access

- GitHub invite to `mathaim/climate_xai` (ask Madelyn), then clone it on
  whatever machine you'll work on:
  `git clone git@github.com:mathaim/climate_xai.git`
- The models (`madelynmathai/graphcast_SAE`) and the activation data
  (`madelynmathai/graphcast-sae-activations-layer8`, `...-layer15`) are public
  on Hugging Face — no account or token needed to download.

## Step 1 — Setup

From the repo root:

    conda env create -f configs/environment_inference.yml
    conda activate graphcast_sae

Run everything **from the repo root** with `PYTHONPATH=.`.

Disk: each month of activation data is a ~10 GB download. Point the download
cache at a disk with room before you start: `export HF_HOME=/path/with/space`.

## The files that matter

| File | What it does | What you change |
|---|---|---|
| `analysis/lib/sae_hf.py` | Gets everything from Hugging Face. `load_sae_hf(name)` downloads and loads one SAE (~50 MB, cached); `fetch_activation_month(layer, "YYYY-MM", dest)` downloads one month of activations (~10 GB) and unpacks it; `encode_timestep(m, fmin, frng, file)` turns one activation file into its (40962 nodes × 4096 concepts) values; `node_latlon()` / `nodes_in_box(lat, lon)` give grid-node coordinates and let you select nodes by lat/lon box. | Nothing. **Do not write your own loader** — the two architectures scale their inputs differently, and getting it wrong produces plausible-looking nonsense. |
| `analysis/lib/regions.py` | The lat/lon boxes of our 4 study regions, and the date convention (6-hourly steps, 1979-01-01 onward). | Reuse the boxes with `nodes_in_box`, or define your own. |
| `analysis/enso/enso_final.py` | Worked example of finding concepts for a phenomenon from a **numerical index**: seasonal-mean firing per concept, correlated against the ONI El Niño index, with a significance cutoff for testing 4096 things at once. | Copy the *method*. Its input paths point at UVA storage — feed it your firing-rate table from Step 3 instead, and your phenomenon's index instead of ONI. |
| `analysis/enso/enso_validate.py` | The validation step for the above: leave-one-year-out check that a correlation is not driven by a few years. | Same — copy the method. |
| `analysis/census/census_effectsize.py` | Worked example of finding concepts from **event labels** (yes/no per timestep): tests "does this concept fire more during events" for all 4096 concepts. | Same — copy the method, use your event labels. |

Everything else in the repo you can ignore for this task: `train/` and
`extraction/` (how the models and data were made), `analysis/lib/sae_features.py`
(same job as `sae_hf.py` but with UVA cluster paths), `nesting/` and
`adaptedsaebench/` (paper-specific analyses), `steering/` (editing concepts
inside GraphCast forecasts — useful later if you want to test whether a
concept you found actually *causes* anything; ask Madelyn).

## Which SAE to use

Start with `matry_L8` (Matryoshka architecture, GraphCast layer 8). It is the
best-studied one. Useful property: its 4096 concepts are ordered in nested
tiers — indices below 256 are the broadest, most general concepts; higher
indices are more specific. Data coverage on Hugging Face right now: layer 8
has 1979–1998 uploaded (more coming), layer 15 has 1979–1993.

## Step 2 — Smoke test (~15 min, mostly download time)

```python
# PYTHONPATH=. from the repo root
from analysis.lib.sae_hf import load_sae_hf, fetch_activation_month, encode_timestep

m, fmin, frng = load_sae_hf("matry_L8")                    # ~50 MB, cached
files = fetch_activation_month(8, "1997-01", "acts_tmp")   # ~10 GB, cached
code = encode_timestep(m, fmin, frng, files[58])           # 1997-01-15 12:00 (files are 6-hourly)

assert ((code > 0).sum(1) == 32).all()   # exactly 32 concepts fire per node, always
print("concept 99 fires on", int((code[:, 99] > 0).sum()), "of 40962 nodes")
```

Concept 99 is your positive control: it tracks atmospheric-river intensity,
and mid-January 1997 had strong ARs, so it should fire on a large share of
nodes. If it doesn't, something in your setup is wrong — stop and ask.

## Step 3 — Build a table to search over

You need: per timestep, per concept, how much it fires — globally and/or in a
region you care about. Work month by month so disk use stays bounded:

```python
import shutil, numpy as np
from analysis.lib.sae_hf import load_sae_hf, fetch_activation_month, encode_timestep

m, fmin, frng = load_sae_hf("matry_L8")
months = [f"{y}-{mm:02d}" for y in range(1979, 1999) for mm in (1, 4, 7, 10)]  # 80 months
for month in months:
    files = fetch_activation_month(8, month, "acts_tmp")
    rates = []
    for f in files:
        code = encode_timestep(m, fmin, frng, f)
        rates.append((code > 0).float().mean(0).numpy())    # fraction of nodes firing, (4096,)
    np.savez(f"rates_{month}.npz", rates=np.array(rates),
             names=[p.name for p in files])                 # timestamps are in the file names
    shutil.rmtree("acts_tmp")                               # reclaim the 10 GB
    print(month, "done")
```

- For a regional rate instead of global, select nodes first:
  `nodes = nodes_in_box((30, 60), [(220, 250)])` then `code[nodes]`.
- ~120 timesteps per month; 60–80 months spread over the years is plenty to
  find things. A GPU speeds encoding up but CPU works.
- Save results per month, as above — if the job dies you lose one month, not
  everything.
- The downloaded `.tar` files also accumulate in the Hugging Face cache
  (`HF_HOME`); delete them from there when you're done with a month.

## Step 4 — Scan, then validate

Line up your months' tables into one array (timesteps × 4096) and bring the
part only you can supply: a time series for your phenomenon — a numerical
index (like ONI for El Niño) or yes/no event dates. Correlate every concept
column against it (ENSO template) or compare firing during vs. outside events
(census template). With 4096 tests, correct for multiple comparisons — the
templates show how. Then, before believing a hit:

- check it on held-out years (`enso_validate.py` pattern);
- map **where** the concept fires (`node_latlon()` + the firing nodes) —
  never judge a concept through one region's window; several "regional"
  concepts turned out to span both hemispheres.

## Known traps

1. **Scaling:** matry inputs must be scaled with the layer's feature min/max
   before encoding; plain inputs must be passed raw. `encode_timestep`
   handles both — which is why you use it instead of rolling your own.
2. **File shape:** activation files can be `(40962, 1, 512)` — `encode_timestep`
   reshapes; if you load files yourself, reshape to `(40962, 512)` first.
3. **Stuck concepts:** a concept firing at the same nodes on ~every timestep
   is encoding terrain (coastlines, mountains), not weather. We have a whole
   family of these (concept 340). Check firing rate over time and seasonality
   before claiming a phenomenon.
4. **Tracking is not causing:** a concept can track a phenomenon perfectly
   and still have no effect when edited inside the model (our concept 3153).
   Word findings as "associated with" unless you've run the steering tests.
5. Concept numbers are specific to one (architecture, layer) pair — concept
   99 in `matry_L8` has no relation to concept 99 anywhere else.

## If you do have UVA Rivanna access

Everything is already on disk there (no downloads): `analysis/lib/sae_features.py`
has the ready paths, and all atmospheric-river events 1979–2017 are
pre-encoded through all 6 SAEs. Ask Madelyn.

Questions → Madelyn.
