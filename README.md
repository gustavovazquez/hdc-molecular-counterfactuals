# Toward Algebraic Counterfactuals for Molecular Property Prediction in Hyperdimensional Computing

Reproducibility code for the IBERAMIA 2026 paper. *Anonymized release for
double-blind review — author and institution information removed.*

A molecule is encoded as a **bundle (sum) of one fixed hypervector per active ECFP
substructure**, keeping the raw (pre-threshold) sum. Because the bundle is additive,
**removing a substructure is exact subtraction** on that sum — no perturbation, no
surrogate, no gradient approximation. On top of this we build an HDC prototype
classifier and a greedy counterfactual search, and we compare the exact-vs-approximate
counterfactual behaviour against three other classifier families (logistic regression,
an MLP, and a pretrained GIN) on three MoleculeNet datasets (BBBP, BACE, ClinTox).

```
molecule --ECFP(1024 bits)--> project each bit through a random item memory
        --> sum (raw bundle, R^10000) --> sign() --> bipolar hypervector
counterfactual: r_M - H_sub[j]   (exact removal of substructure j)
```

## Repository layout

```
Counterfactual_HDC/        core library + experiment scripts
  encoder.py               SubstructureEncoder: ECFP -> item-memory bundle (keeps raw sum)
  classifier.py            ProtoClassifier: cosine-margin prototype classifier
  explainer.py             greedy / brute-force / random / linear-saliency / hybrid search
  eval.py                  pilot success/size/time evaluation of the HDC searches
  baselines.py             HDC procedures comparison        -> results/baselines.pkl
  stability.py             Jaccard across random item memories -> results/stability.pkl
  logreg_baseline.py       LR exact removal (f(x-e_j)=f(x)-w_j) -> results/logreg_baseline.pkl
  mlp_baseline.py          MLP exact vs gradient x input    -> results/mlp_baseline.pkl
  gin_baseline.py          GIN exact (atom masking) vs gradient -> results/gin_baseline.pkl
  agreement.py             cross-method Jaccard of CF sets  -> results/agreement.pkl
  transfer.py              cross-method transfer matrix     -> results/transfer.pkl
  control_existence.py     existence mechanism control (greedy = reachability for LR)
  control_matched_transfer.py  matched-|S| (top-1) transfer control -> results/control_matched_transfer.{pkl,log}
  paired_tests.py          all significance tests from the .pkl files (no GPU needed)
  demo.py                  single-molecule counterfactual + atom-level rendering
  figures.py               renders the chemistry case-study PNGs
  make_iberamia_figures.py builds figures/phase_diagram.pdf and figures/transfer_heatmaps.pdf
  _run_gin_trio.py         runs gin_baseline + agreement + transfer back-to-back (GPU)
  results/                 precomputed per-molecule outputs (200 mols x 5 seeds)
molnet_utils/              vendored data-loading helpers (dataset load, scaffold split,
                           MolCLR graph builder); put MoleculeNet CSVs in molnet_utils/data/
figures/                  generated figures + chemistry case-study PNGs used in the paper
```

## Installation

```bash
pip install -r requirements.txt
```

`rdkit` is required for all experiments; `torch` / `torch-geometric` are needed only
for the MLP and GIN baselines. All scripts add the repository root to `sys.path`
automatically, so run them from the repo root (examples below).

## Data setup

Place the three MoleculeNet CSV files in `molnet_utils/data/`:

| dataset | file | SMILES column | label column |
|---|---|---|---|
| BBBP    | `BBBP.csv`        | `smiles` | `p_np`   |
| BACE    | `bace.csv`        | `mol`    | `Class`  |
| ClinTox | `clintox.csv.gz`  | `smiles` | `CT_TOX` |

These are the standard MoleculeNet benchmark files (e.g. from the MoleculeNet /
DeepChem distribution). They are not redistributed here.

## Model´s performance
Table. Predictive performance (F1 / ROC-AUC) on the scaffold-split test fold, averaged over five seeds. Each model uses its own representation; no counterfactual search is involved.

| Dataset | HDC         | LR          | MLP         | GIN         |
|:--------|:-----------:|:-----------:|:-----------:|:-----------:|
| BBBP    | .861 / .851 | .894 / .852 | .880 / .786 | .867 / .792 |
| BACE    | .577 / .768 | .684 / .800 | .626 / .771 | .513 / .688 |
| ClinTox | .234 / .708 | .299 / .770 | .000 / .643 | .000 / .717 |



**GIN experiments only:** the GIN baseline uses a pretrained MolCLR graph-isomorphism
encoder. Clone the MolCLR repository as a sibling of this repo (`../MolCLR`) so its
pretrained checkpoint is at `../MolCLR/ckpt/pretrained_gin/checkpoints/model.pth`; only
`gin_baseline.py`, `agreement.py`, `transfer.py`, `control_matched_transfer.py`, and
`_run_gin_trio.py` need it. Every other experiment runs without MolCLR or a GPU.

## Reproducing the paper

The `results/` folder ships the precomputed per-molecule outputs (200 molecules × 5
seeds), so the tables, figures, and significance tests regenerate without re-running the
multi-hour GIN pipeline.

```bash
# All significance tests (Tables 1-3 stars, gradient/exact gaps, existence, transfer):
python Counterfactual_HDC/paired_tests.py

# Figures used in the paper:
python Counterfactual_HDC/make_iberamia_figures.py   # phase_diagram.pdf, transfer_heatmaps.pdf
python Counterfactual_HDC/figures.py                 # chemistry case-study PNGs
```

To recompute the raw results from scratch (writes to `results/`):

```bash
# CPU-only (minutes each):
python Counterfactual_HDC/baselines.py        # HDC greedy/linear-saliency/brute/random/hybrid
python Counterfactual_HDC/stability.py        # stability across item-memory seeds
python Counterfactual_HDC/logreg_baseline.py  # logistic-regression exact removal
python Counterfactual_HDC/mlp_baseline.py     # MLP exact vs gradient
python Counterfactual_HDC/control_existence.py

# GPU + MolCLR (hours): gin_baseline -> agreement -> transfer
python Counterfactual_HDC/_run_gin_trio.py
python Counterfactual_HDC/control_matched_transfer.py
```

## Experiment → paper mapping

| script | produces | paper element |
|---|---|---|
| `baselines.py`              | `baselines.pkl`              | Table 1 (HDC procedures: success, \|S\|) |
| `stability.py`             | `stability.pkl`             | §5.1 stability (Jaccard across encoders) |
| `mlp_baseline.py`, `gin_baseline.py` | `mlp_baseline.pkl`, `gin_baseline.pkl` | Table 2 / Fig. (phase diagram of gradient−exact gap) |
| `logreg_baseline.py`, `control_existence.py` | `logreg_baseline.pkl` | §5.3 counterfactual existence |
| `agreement.py`, `transfer.py` | `agreement.pkl`, `transfer.pkl` | Table 3 + Fig. (Jaccard + transfer) |
| `control_matched_transfer.py` | `control_matched_transfer.{pkl,log}` | §5.4 matched-size transfer control |
| `paired_tests.py`          | (stdout)                    | all p-values / significance stars |
| `demo.py`, `figures.py`    | case-study PNGs             | §5.5 chemistry case studies |

## Notes

- All randomness is seeded; the five seeds re-draw the item memory and the sampled
  molecules over one fixed scaffold split (see the paper's Limitations).
- `molnet_utils/` is a trimmed, vendored copy of internal data-loading utilities so the
  code runs standalone.
