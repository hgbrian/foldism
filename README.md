# Foldism

Multi-algorithm protein structure prediction using Modal serverless infrastructure.

Runs **AlphaFold 2**, **ESMFold 2**, **OpenDDE**, **Mol-1**, **Protenix-v2**, and **Platofold** (multi-trunk latent fusion).

![Foldism Screenshot](assets/foldism_screenshot.png)

## Quick Start

Set up uv and modal (mac and linux)
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uvx modal setup
```

Run dev server or deploy to Modal
```bash
uvx modal serve foldism.py
uvx modal deploy foldism.py
```

## Command Line Interface

Run basic tests on command line
```bash
echo -e ">Insulin\nGIVEQCCTSICSLYQLENYCN\n>InsulinB\nFVNQHLCGSHLVEALYLVCGERGFFYTPKT" > input.faa
uvx modal run foldism.py --input-faa input.faa
uvx modal run foldism.py --input-faa input.faa --algorithms esmfold2,mol1
uvx modal run foldism.py --input-faa input.faa --algorithms platofold
PLATOFOLD_RECIPE=platofold_3m_single_ptx uvx modal run foldism.py --input-faa input.faa --algorithms platofold
uvx modal run foldism.py --input-faa input.faa --no-use-msa  # faster but lower quality
```

## Which Model Should I Pick?

| Tier | Recommended Model | Why |
|---|---|---|
| **Quick** | **`esmfold2`** | Fastest (`~5–10 s`). Best for quick sanity checks and monomers. |
| **Good & fast** | **`protenix2`** *(or **`mol1`**)* | `protenix2` gives strong all-atom folding in `~13 s` H100 (`~40 s` L40S). Pick `mol1` for the best single-model complex accuracy (`43.4%` on `2026+` PDBs, Apache 2.0). |
| **Bells & whistles** | **`platofold`** (`platofold_3m_ptx`) | Highest accuracy (`57.8%` on `2026+` PDBs, `+14.5 pp` over `mol1`). Runs 3 trunks in parallel + 7-subset Model Dropout, no saved alignment maps needed. |

## MSA pipeline
- All backends share a single ColabSearch/MMseqs2 MSA fetch (Sokrypton's API),
  cached on a Modal Volume by sequence-set hash.
- For multi-chain complexes, paired + unpaired MSAs are enabled by default across
  all backends (`alphafold2`, `esmfold2`, `opendde`, `mol1`, `protenix2`, `platofold`).
  Pass `--no-pair-msa` (or uncheck **Pair MSAs** in the web UI) for unpaired-only MSAs
  (e.g. *de novo* binders or antibody-antigen inputs).
- ESMFold 2 can run with MSA (PLM + MSA, more accurate) or without (`--no-use-msa`,
  PLM-only, faster).

## Platofold (Training-Free Multi-Trunk Fusion + Model Dropout)

Platofold runs three frozen Pairformer trunks (**Mol-1**, **Protenix-v2**, **OpenDDE-v2**) in parallel on Modal `L40S` GPUs, fits a training-free linear alignment directly on the current protein (`< 4 ms`, no saved alignment files), weights donors by physical distance spread (Å) and interface sharpness, and decodes all **7 non-empty model subsets** through one `Protenix-v2` decoder (`1` MSA-free cleanup recycle per cross/fused subset). All 7 poses are ranked by `50%` structural consensus + `50%` `Protenix-v2` confidence.

### Recipes and Benchmark Results

Set `PLATOFOLD_RECIPE` to select a recipe (default: `platofold_3m_ptx`). Benchmark results below are on **`N = 166` strictly post-cutoff `2026+` PDB complexes** (identical unpaired ColabFold MSAs, zero templates, zero `OpenDDE-v2` training overlap, warm pure-JAX H100 runtime):

| Method / Recipe | Donors → Decoder | Weights License | `DockQ >= 0.49` | `DockQ >= 0.80` | Mean DockQ | Warm H100 |
|---|---|---|---:|---:|---:|---:|
| `esmfold2` *(ref)* | single model | MIT | 25.3% (42/166) | 4.8% | 0.237 | 4.7 s |
| `opendde2` | single model | OpenDDE-v2 Community* | 36.7% (61/166) | 15.1% | 0.342 | 28.7 s |
| `protenix2` | single model | Proprietary/ambiguous* | 37.3% (62/166) | 15.7% | 0.339 | 13.1 s |
| `mol1` | single model | Apache 2.0 | 43.4% (72/166) | 19.3% | 0.389 | 30.9 s |
| 3M Combined Consensus (LOO norm) | 3 native decoders | Mixed* | 54.2% (90/166) | 22.9% | 0.466 | 72.7 s |
| `platofold_3m_single_ptx` | `mol1+ptx2+odde2 → protenix2` (1 decode) | Mixed* | 55.4% (92/166) | 24.1% | 0.472 | 71.7 s |
| **`platofold_3m_ptx` (default)** | **`mol1+ptx2+odde2 → protenix2` (7-subset dropout)** | **Mixed*** | **57.8% (96/166)** | **27.1%** | **0.501** | **84.7 s** |

- `platofold_3m_ptx` beats 3-model Combined Consensus by **`+3.6 pp`** (`+0.035` Mean DockQ, paired Wilcoxon `p = 0.0039`; `+0.020`, `p = 0.032` on the `136` strictly untouched targets) and beats `Mol-1` by **`+14.5 pp`** (`p < 1e-4`).
- **No external alignment maps required:** Default training-free recipes (`platofold_3m_ptx`, `platofold_3m_single_ptx`, `platofold_2m_ptx`, `platofold_3m_mol1`, `platofold_2m_mol1`) fit alignment on the fly per protein using only the official upstream model weights.
- `ESMFold2` is excluded from default recipes (`25.3%` on `2026+` complexes, hurt fusion by `-1.8 pp`, and adds `24.5 GB`).

\* **License note (not legal advice):** Foldism is self-hosted code that you deploy in your own Modal account; it downloads official weights directly from each author and does not redistribute them. Mol-1 is Apache 2.0 and ESMFold 2 + ESMC-6B are MIT. OpenDDE-v2 uses the OpenDDE-v2 Community License (free for self-hosted internal research and drug discovery; offering it as an external service to third parties requires notice or an agreement with Aureka). Protenix's repo code and v1 weights are Apache 2.0, while the `2026-04-08` release note in `bytedance/Protenix/README.md` flags Protenix-v2 weights as proprietary/confidential (commercial users should verify terms with ByteDance).

## Confidence scores
For every pair of protein chains, each backend reports ipTM, ipSAE, ipDAE and actifpTM.
Two-chain runs with MSA on ESMFold 2, OpenDDE and Mol-1 also show a percentile rank against
measured non-binders from ProteinBase (Adaptyv Bio, https://proteinbase.com), shared under
[ODC-BY 1.0](https://opendatacommons.org/licenses/by/1-0/).

## Credits and licenses
- ipSAE: [Dunbrack lab IPSAE](https://github.com/DunbrackLab/IPSAE) (MIT).
- ipDAE: reimplements the definition in [BindCraft2](https://github.com/PacesaLab/BindCraft2)
  (Martin Pacesa, University of Zurich), which has a source-available license that restricts
  offering it to third parties as a hosted service. Read it before hosting foldism publicly.
- actifpTM: Varga et al., Bioinformatics 41(3), btaf107.
- Foldism does not redistribute model weights. Each backend downloads its model from the
  authors at image build time. Check each model's license for your use:
  ESMFold 2 and ESMC-6B (Hugging Face, `biohub`, MIT),
  OpenDDE-v2 (Hugging Face, `aurekaresearch`, OpenDDE-v2 Community License — written agreement required for public hosted services),
  Mol-1 ([molence/Mol-1](https://github.com/molence/Mol-1), Apache 2.0),
  Protenix-v2 ([bytedance/Protenix](https://github.com/bytedance/Protenix), code Apache 2.0; upstream README flags v2 weights as proprietary/confidential),
  AlphaFold 2 (via ColabFold).

## Cost
- Modal currently gives you $30 per month free to experiment with
- A run with all 4 methods can cost **$1+** depending on sequence length (GPUs cost $1-4 per hour)
- Results are cached, so re-running the same sequence is almost free
- If you `modal deploy`, the URL is publicly available (anyone who finds it can use it)
- If you want to require users to authenticate, set up a [custom domain](https://modal.com/docs/guide/webhook-urls).
  I use cloudflare but there are many ways to do this.

## License

Foldism code: MIT.

The percentile reference table inside `backends/confidence.py` is derived from public ProteinBase
data (Adaptyv Bio) and is shared under [ODC-BY 1.0](https://opendatacommons.org/licenses/by/1-0/).
ipSAE (MIT) and ipDAE (BindCraft2's source-available license) keep their own licenses; see Credits.
