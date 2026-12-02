# Quickstart: using the trained SAEs to find atmospheric phenomena

*Madelyn Mathai, 2026-12-01. Repo: `github.com/mathaim/climate_xai`.*

We trained sparse autoencoders (SAEs) on the internal activations of GraphCast
(Google's weather model). An SAE takes the model's internal state at one layer
and rewrites it as 4096 learned concepts. At each timestep and grid node, a
concept is either off (0) or on with some strength; we say it "fires" where
its value is > 0. So far we've found concepts for atmospheric rivers and ENSO.
The idea is to use the same models to look for other phenomena. The training
is already done, and nothing here needs UVA cluster access: the models and
data are on Hugging Face.

## Step 0 — Links

- Code: https://github.com/mathaim/climate_xai
- Models: https://huggingface.co/madelynmathai/graphcast_SAE
- Activations, layer 8 (1979–1998): https://huggingface.co/datasets/madelynmathai/graphcast-sae-activations-layer8
- Activations, layer 15 (1979–1993): https://huggingface.co/datasets/madelynmathai/graphcast-sae-activations-layer15
- Activations, layer 0 (partial coverage, individual files rather than monthly
  bundles): https://huggingface.co/datasets/madelynmathai/graphcast-sae-activations-layer0

## Step 1 — Setup

From the repo root:

    conda env create -f configs/environment_inference.yml
    conda activate graphcast_sae

Run all python from inside the cloned `climate_xai` folder, with `PYTHONPATH=.`:

    cd climate_xai
    PYTHONPATH=. python your_script.py

(The imports are written as `from analysis.lib... import ...`, so python needs
the repo root on its import path; `PYTHONPATH=.` adds the folder you are in.)

One note on disk: each month of activation data is a ~10 GB download. Set
`HF_HOME` to a disk with space before you start, since that's where the
download cache lives: `export HF_HOME=/path/with/space`.

## Relevant files

| File | What it does | What you change |
|---|---|---|
| `analysis/lib/sae_hf.py` | Downloads and runs the SAEs | Nothing. Don't re-implement the loading or scaling: the two architectures normalize inputs differently, and a wrong normalization still produces codes that look reasonable. |
| `analysis/lib/regions.py` | Region boxes and date conversion | Nothing. To turn a box into grid nodes, pass its lat/lon to `nodes_in_box` in `sae_hf.py`. |
| `analysis/enso/enso_final.py` | Correlates concepts with climate index | Read it for the approach; it won't run as-is (paths to data are hardcoded). Redo the same steps on your Step 3 table. |
| `analysis/enso/enso_validate.py` | Leave-one-year-out correlation check | Same: read for the approach. |

You can ignore the rest of the repo for this task: `train/` and `extraction/`
(how the models and data were made), `analysis/lib/sae_features.py` (same job
as `sae_hf.py` but with UVA cluster paths), `nesting/` and `adaptedsaebench/`
(paper-specific analyses), `steering/` (editing concepts inside GraphCast
forecasts, which matters later if you want to test whether a concept you found
actually causes anything; ask Madelyn).

## Step 2 — Smoke test (~15 min, mostly download time)

```python
# run as: PYTHONPATH=. python smoke_test.py (from inside the climate_xai folder)
from analysis.lib.sae_hf import load_sae_hf, fetch_activation_month, encode_timestep

m, fmin, frng = load_sae_hf("matry_L8")                    # ~50 MB, cached
files = fetch_activation_month(8, "1997-01", "acts_tmp")   # ~10 GB, cached
code = encode_timestep(m, fmin, frng, files[58])           # 1997-01-15 12:00 (files are 6-hourly)

assert ((code > 0).sum(1) == 32).all()   # exactly 32 concepts fire per node, always
print("concept 99 fires on", int((code[:, 99] > 0).sum()), "of 40962 nodes")
```

Concept 99 tracks atmospheric rivers, so it works as a sanity check. We get
760 nodes on this timestep. Anything in the few hundreds is right (ARs only
cover about 2% of the globe at a time, and 99 rarely goes above ~1100 nodes).
If you get 0 or the assert fails, something in the setup is wrong.

## Step 3 — Compute concept firing rates over time

Build a table of firing rates, `rates[t, c]` = the fraction of nodes where
concept `c` fires at timestep `t`. Work month by month to keep disk use
bounded:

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
        rates.append((code > 0).float().mean(0).cpu().numpy())  # fraction of nodes firing, (4096,)
    np.savez(f"rates_{month}.npz", rates=np.array(rates),
             names=[p.name for p in files])                 # timestamps are in the file names
    shutil.rmtree("acts_tmp")                               # reclaim the 10 GB
    print(month, "done")
```

- For a regional rate instead of global, select nodes first:
  `nodes = nodes_in_box((30, 60), [(220, 250)])`, then use `code[nodes]`.
- Each month is ~120 timesteps. 60–80 months spread across the years is
  enough to search with. A GPU speeds encoding up, but CPU works.
- Each month's ~10 GB `.tar` also stays in the Hugging Face cache (80 months
  ≈ 800 GB), so delete the cached tars as you go: they live under
  `$HF_HOME/hub/datasets--madelynmathai--graphcast-sae-activations-layer8/`.

With the table built, questions like "which concepts were most active in this
period" are a few lines:

```python
import glob, numpy as np, pandas as pd

files = sorted(glob.glob("rates_*.npz"))
rates = np.vstack([np.load(f)["rates"] for f in files])            # (timesteps, 4096)
names = np.concatenate([np.load(f)["names"] for f in files])
when = pd.to_datetime([n.split("_t")[1][:16] for n in names], format="%Y-%m-%dT%H-%M")

sel = (when >= "1997-06-01") & (when < "1997-09-01")
anom = rates[sel].mean(0) - rates.mean(0)   # activity vs each concept's long-term average
print(np.argsort(anom)[::-1][:20])          # 20 most unusually active concepts in the window
```

Rank by the difference from the long-term average, as here, not by raw
activity: raw rankings are dominated by the constantly-active concepts from
the Notes section. For "most active in a region", build the Step 3 table with
regional rates (the `nodes_in_box` bullet above) and do the same.

## Step 4 — Correlate concepts with your phenomenon

Stack the monthly tables into one array (timesteps × 4096) and correlate each
concept's series `rates[:, c]` with a time series for your phenomenon, either
an index like ONI or event dates (the ENSO scripts show the pattern). Correct
for multiple comparisons (4096 tests). Before trusting a result, recompute it
on held-out years (see `enso_validate.py`) and plot a global map of where the
concept fires (`node_latlon()`); concepts that look regional can fire in both
hemispheres.

## Notes

1. **Scaling:** matry inputs must be scaled with the layer's feature min/max
   before encoding; plain inputs must be passed raw. `encode_timestep`
   handles both.
2. **File shape:** activation files can be `(40962, 1, 512)`. Use
   `encode_timestep()` from `sae_hf.py`, which reshapes to `(40962, 512)`
   before passing through the SAE.
3. **Constantly active concepts:** a concept firing at the same nodes on
   nearly every timestep is likely encoding terrain (coastlines, mountains),
   not weather. Check firing rate over time and seasonality.
