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
PLATOFOLD_RECIPE=platofold_4m_mol1 uvx modal run foldism.py --input-faa input.faa --algorithms platofold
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

Set `PLATOFOLD_RECIPE` to select a recipe (default: `platofold_4m_ptx`, which uses Protenix-v2's fast diffusion decoder). Results below are from `N = 75` strictly post-`2025-06-30` public complexes (unpaired MSA, `N = 6` samples, `L40S`):

| Method / Recipe | Donors → Recipient | Weights License | Post-2025-06-30 DockQ ≥ 0.49 | Mean DockQ | DockQ ≥ 0.80 | Warm Wall Time | Est. GPU-s (vs Mol-1 / PTX2) |
|---|---|---|---:|---:|---:|---:|---:|
| `esmfold2` | single model | MIT | 49.3% (37/75) | 0.420 | 22.7% | ~11 s | 11 s (0.1× / 0.3×) |
| `protenix2` | single model | Proprietary/ambiguous* | 52.0% (39/75) | 0.465 | 32.0% | ~43 s | 43 s (0.4× / 1.0×) |
| `mol1` | single model | Apache 2.0 | 62.7% (47/75) | 0.529 | 33.3% | ~2.0 min | 116 s (1.0× / 2.7×) |
| **`platofold_4m_ptx` (default)** | `mol1+ptx2+odde2+esm2 → protenix2` | Mixed* | **70.7% cons+conf (69.3% self_conf)** | **0.579 / 0.575** | **41.3%** | ~1.1 min | ~127 s (~1.1× / ~3.0×) |
| `platofold_4m_mol1` | `mol1+ptx2+odde2+esm2 → mol1` | Mixed* | 72.0% cons+conf (70.7% self_conf) | 0.595 / 0.589 | 41.3% | ~2.0 min | ~182 s (~1.6× / ~4.3×) |
| `platofold_3m_ptx` | `mol1+ptx2+odde2 → protenix2` | Mixed* | 69.3% (52/75) | 0.572 | 36.0% | ~1.1 min | ~119 s (~1.0× / ~2.8×) |
| `platofold_3m_mol1` | `mol1+ptx2+odde2 → mol1` | Mixed* | 69.3% (52/75) | 0.580 | 42.7% | ~2.0 min | ~174 s (~1.5× / ~4.1×) |
| `platofold_2m_ptx` / `platofold_2m_mol1` | `mol1+ptx2 → protenix2 / mol1` | Mixed* | 66.7% / 68.0% | 0.565 / 0.572 | 33.3% / 34.7% | ~1.1 / 2.0 min | ~81 s / ~136 s |

`platofold_4m_ptx` is the default because Protenix-v2 diffusion runs ~3× faster than Mol-1 (`25.3 s` vs `80.6 s`), cutting parallel Modal wall-clock time from `~2.0 min` to `~1.1 min` and GPU cost from `~182 s` to `~127 s`. Switching to `platofold_4m_mol1` adds `1` more solved complex on `N = 75` (`+0.015` Mean DockQ) at `~1.8×` slower wall-clock time. On ProteinBase binder triage (`N = 424`), `platofold_2m_ptx` reaches `0.743` N-weighted within-target `ipSAE` AUROC (`0.768` unweighted) vs `0.737` for `mean(PTX2, Mol-1)` (`p = 0.73`, not significant); simple score averaging wins pooled AUROC (`0.707` vs `0.694`).

\* **License note (not legal advice):** Foldism is self-hosted code that you deploy in your own Modal account; it downloads official weights directly from each author and does not redistribute them. Mol-1 is Apache 2.0 and ESMFold 2 + ESMC-6B are MIT. OpenDDE-v2 uses the OpenDDE-v2 Community License (free for self-hosted internal research and drug discovery; offering it as an external service to third parties requires notice or an agreement with Aureka). Protenix's repo code and v1 weights are Apache 2.0, while the `2026-04-08` release note in `bytedance/Protenix/README.md` flags Protenix-v2 weights as proprietary/confidential (commercial users should verify terms with ByteDance).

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
