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
PLATOFOLD_RECIPE=apache_3m uvx modal run foldism.py --input-faa input.faa --algorithms platofold
uvx modal run foldism.py --input-faa input.faa --no-use-msa  # faster but lower quality
```

## MSA pipeline
- All backends share a single ColabSearch/MMseqs2 MSA fetch (Sokrypton's API),
  cached on a Modal Volume by sequence-set hash.
- ESMFold 2 can run with MSA (PLM + MSA, more accurate) or without (`--no-use-msa`,
  PLM-only, faster).

## Platofold (Multi-Trunk Latent Fusion)

Platofold runs donor Pairformer/Parcae trunks in parallel on Modal `L40S` GPUs, maps each donor representation into the recipient space with a ~2 MB closed-form linear ridge matrix, fuses representations using per-pair distogram inverse-entropy weights (`tau = 0.15`), and decodes through one MSA-free Pairformer recycle (`rc = 1`) and one diffusion head.

### Recipes and Runtime/Accuracy Tradeoffs

Set `PLATOFOLD_RECIPE` to select a recipe (default: `platofold_4m`). Results below are from `N = 75` strictly post-`2025-06-30` public complexes (unpaired MSA, `N = 6` samples, `L40S`):

| Method / Recipe | Donors → Recipient | License | Post-2025-06-30 DockQ ≥ 0.49 | Mean DockQ | DockQ ≥ 0.80 | Warm Wall Time | Relative GPU-s |
|---|---|---|---:|---:|---:|---:|---:|
| `esmfold2` | single model | Non-commercial | 49.3% | 0.415 | 21.3% | ~12 s | 0.3× |
| `protenix2` | single model | Apache 2.0 | 52.0% | 0.461 | 32.0% | ~42 s | 1.0× |
| `mol1` | single model | Apache 2.0 | 62.7% | 0.517 | 33.3% | ~2.0 min | 2.8× |
| **`platofold_4m` (default)** | `mol1+ptx2+odde2+esm2 → mol1` | Mixed | **72.0% (54/75)** | **0.595** | **41.3%** | ~2.0–2.5 min | ~2.5–3× |
| `platofold_4m_ptx` | `mol1+ptx2+odde2+esm2 → protenix2` | Mixed | 70.7% (53/75) | 0.579 | 36.0% | ~2.0 min | ~2.3× |
| `apache_3m` | `mol1+ptx2+odde2 → mol1` | Pure Apache 2.0 | — | — | — | ~2.0–2.5 min | ~2.4× |
| `apache_3m_ptx` | `mol1+ptx2+odde2 → protenix2` | Pure Apache 2.0 | — | — | — | ~2.0 min | ~2.2× |
| `apache_2m` / `apache_2m_ptx` | `mol1+ptx2 → mol1 / protenix2` | Pure Apache 2.0 | — | — | — | ~2.0 min | ~1.5× |

Use `platofold_4m` for highest 3D complex accuracy (`100%` of the 4-model oracle). Use `platofold_4m_ptx` (or `apache_3m_ptx`) for ~2.5× faster diffusion and top ProteinBase within-target binder ranking (`0.7677` ipSAE AUROC across `N = 424` designs). Use `apache_3m` or `apache_2m` when you require pure Apache 2.0 weights only.

### Hosting Alignment Maps

Foldism does not commit binary `.npz` alignment maps into git. Each ridge map is ~1.5–2.4 MB and is verified against its pinned SHA-256 digest in `backends/platofold_fusion.py`.

1. Mirror the verified ridge maps (`alignments/{src}_to_{dst}_ridge.npz`) and optional distogram heads (`distogram_heads/{model}.npz`) to a public Hugging Face repo (for example `hgbrian/platofold-maps`):
   ```bash
   huggingface-cli upload hgbrian/platofold-maps ./alignments alignments
   huggingface-cli upload hgbrian/platofold-maps ./distogram_heads distogram_heads
   ```
2. Set `PLATOFOLD_MAPS_REPO=hgbrian/platofold-maps` (default) when deploying, or upload maps directly to the `foldism-models` Modal Volume:
   ```bash
   modal volume put foldism-models ./alignments /platofold/v1-ridge-20261207/alignments
   ```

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
  ESMFold 2 and ESMC (Hugging Face, `biohub`), OpenDDE v1/v2 (Hugging Face, `aurekaresearch`),
  Mol-1 ([molence/Mol-1](https://github.com/molence/Mol-1), Apache 2.0),
  Protenix-v2 ([bytedance/Protenix](https://github.com/bytedance/Protenix), Apache 2.0),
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
