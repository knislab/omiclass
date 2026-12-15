# External encoders and checkpoints

All 104 configurations remain registered. The [native installer](installation.md) supplies dependencies for all three encoders; it does not download model assets. Supply authorized source/checkpoint assets outside Git. `installation/assets.json` records the exact 48 source/reference/checkpoint files and SHA-256 hashes used for validation (1,714,570,101 bytes). Upstream HEAD is not a substitute for the matching source snapshot. No existing environment or bundled vendor directory is required.

Arrange assets under one external parent, with `BulkFormer/`, `CellFM/` and
`BulkRNABert/` directories. Keep upstream licenses with acquired snapshots.
Verify before use:

```bash
python3 tools/verify_encoder_assets.py --models /absolute/path/to/models
bash install.sh --prefix "$HOME/omiclass-env" --models /absolute/path/to/models
```

Public upstream locations below identify the projects, not automatic checkpoint
download endpoints. Obtain checkpoints/vocabularies through their documented
provider access procedures and retain the manifest hashes. If a historical
snapshot is unavailable publicly, obtain an authorized matching snapshot from
its provider; do not replace architecture or weights silently.

## BulkFormer

The primary upstream project is [KangBoming/BulkFormer](https://github.com/KangBoming/BulkFormer). Use revision `5bcf5b99e799cd55f41e4d6fe8200b2cdf3d9589`. Anonymous GitHub access and the required Python/CSV/text file hashes were verified on 2026-12-15 against the validation manifest. Newer releases may differ from the historical 147M implementation used here.

Set `bulkformer_root_dir` and supply the existing expected files, or override their existing configuration paths:

- `data/G_tcga.pt`, `data/G_tcga_weight.pt`, `data/esm2_feature_concat.pt`
- `model/bulkformer_147M.pt`
- `data/bulkformer_gene_info.csv`, `data/gene_length_df.csv`, `data/interested_gene_list.pt`

The adapter imports `utils.BulkFormer` and `model.config`, and requires Torch Geometric's compatible SparseTensor dependency. Use the checkpoint's existing dimensions and interested-gene order. `max_mean_median` remains the historical elementwise max + mean + median sum. Do not substitute a new upstream model, pooling scheme or vocabulary.

## CellFM

The primary [CellFM repository](https://github.com/biomed-AI/CellFM) documents the original project. This framework requires the PyTorch port exposing `model.py`, `layers/utils.py`, `Config_80M`, `Prepare`, `Cell_FM`, and `model.net.encode`. Its original `biomed-AI/CellFM-torch` URL returned HTTP 404 during anonymous verification on 2026-12-15. The public [a10v mirror](https://github.com/a10v/CellFM-torch/tree/5054a2af65bbe424df1dbc699d5f4c36b597d825) preserves the exact revision `5054a2af65bbe424df1dbc699d5f4c36b597d825`; all required Python/CSV files matched the validated SHA-256 manifest. Native installation supplies MindSpore 2.9.0, Scanpy/AnnData/Numba and Torch directly; do not copy vendor packages. Preserve the upstream attribution and applicable terms.

Configure `cellfm_root_dir`, `cellfm_checkpoint_path`, `cellfm_gene_info_path`, `cellfm_vendor_dir`, and `cellfm_device`. The conventional resource locations are `CellFM/CellFM-torch`, `CellFM/weights/CellFM_80M_weight.ckpt`, and the port's `csv/expand_gene_info.csv`. These are user-provided paths, not files included in the package. The existing protocol requires 2048 sampled gene slots and width 1536. Do not convert or replace the architecture as part of setup.

The supplied vocabulary must be unique and match the checkpoint. New foundation input preserves literal symbols such as `AC118549.1`; CellFM's existing preparation sums repeated genes and mapping collisions. Ensembl mapping requires the permitted matching annotation, currently excluded pending review. One/twenty-view aliases use the existing sample/view seed mechanism. Full-token positions are sampled positions, with no guaranteed common gene identity across samples/views; positional interpretation and generalization are limited accordingly.

## BulkRNABert

The primary upstream source is [InstaDeep multiomics-open-research](https://github.com/instadeepai/multiomics-open-research), revision `625e8165abd1dfab19dea7b5e9be7c67571aa5b1`. The native installer supplies its pinned JAX/Haiku runtime in the unified environment. Do not run upstream `pip install .` over that environment: its Pydantic/joblib declarations conflict with the main framework. Omiclass imports the configured external source in its isolated BERT worker and adapts only Pydantic imports to the supported v1 namespace.

That pinned Git revision already contains
`checkpoints/bulk_rna_bert_gtex_encode/config.json` and `params.joblib`. Their
public Git blob identities and sizes match the exact validated files (SHA-256
`aa7264c437980ab832b697f1b04ca453da17719480bcc2cc1102e275a7adb2b1` and
`dc5ef813371982881ff970bc284af37c512cdf79889bc2bc3c968f6977a362ef`).
Use these files. The generic Hugging Face model's current `jax_params` checkpoint
is a different variant: all 70 parameter arrays differ and its normalization
factor is `5.547176906585117`, rather than the validated `5.873553674586928`.
It must not replace the selected GTEx/ENCODE checkpoint.

Set `bulkrnabert_root_dir`, `bulkrnabert_python_executable`, `bulkrnabert_checkpoint_directory`, `bulkrnabert_vocabulary_path` and `bulkrnabert_device` explicitly. The existing selected model is `bulk_rna_bert_gtex_encode`, using its `config.json` and `params.joblib`. Supply its ordered 19,062-gene vocabulary (the default path is `data/bulkrnabert/common_gene_id.txt` relative to the source root); verify the actual supplied file rather than substituting a similarly named list. The layer-4 representation is 256 wide, with four transformer layers. Other checkpoints are not interchangeable.

Provide unlogged TPM with `foundation.input_scale='tpm'`, or raw counts with verified gene lengths/an explicit per-cohort TPM file. Existing version removal/vocabulary alignment is retained. Foundation preprocessing logs once; the worker bypasses a second log and lets the official tokenizer normalize/bin once. Corrected input retains its recorded negative-value zero floor; out-of-range bins fail rather than upper-clip. The encoder retains JAX key 0. Full tokens retain all vocabulary positions; this configuration has no completed full-scale manuscript fits.

## Public source acquisition

These commands acquire external source at the tested revisions. They do not
install upstream Python packages into the Omiclass environment:

```bash
mkdir -p "$HOME/omiclass-models/CellFM"
git clone https://github.com/KangBoming/BulkFormer.git "$HOME/omiclass-models/BulkFormer"
git -C "$HOME/omiclass-models/BulkFormer" checkout --detach 5bcf5b99e799cd55f41e4d6fe8200b2cdf3d9589
git clone https://github.com/a10v/CellFM-torch.git "$HOME/omiclass-models/CellFM/CellFM-torch"
git -C "$HOME/omiclass-models/CellFM/CellFM-torch" checkout --detach 5054a2af65bbe424df1dbc699d5f4c36b597d825
git clone https://github.com/instadeepai/multiomics-open-research.git "$HOME/omiclass-models/BulkRNABert"
git -C "$HOME/omiclass-models/BulkRNABert" checkout --detach 625e8165abd1dfab19dea7b5e9be7c67571aa5b1
```

Acquire the remaining pretrained checkpoint/graph files from their providers,
preserving paths and hashes in `installation/assets.json`:

- BulkFormer: the pinned `data/README.md` points to
  [Zenodo resource releases](https://doi.org/10.5281/zenodo.15744294); the pinned
  `model/README.md` links the
  [147M checkpoint](https://drive.google.com/file/d/1UtqN_vCh3669Fs-GU5CTE7F7UnuQCAzN/view).
  Download only the listed resource files and matching checkpoint, keeping the
  manifest's versions. Upstream instructions to use the latest release do not
  override this benchmark's pinned identities. These binary downloads were not
  repeated in the release review.
- CellFM: download `CellFM_80M_weight.ckpt` from
  [provider revision 69361b50d1814ade0e3749c9d8eb829590c2ce3c](https://huggingface.co/ShangguanNingyuan/CellFM/tree/69361b50d1814ade0e3749c9d8eb829590c2ce3c)
  into `CellFM/weights/`. The published LFS size and SHA-256 were verified to
  match the validated 1,034,331,038-byte checkpoint; it was not downloaded again.
- BulkRNABert: retain the selected `bulk_rna_bert_gtex_encode` directory from the
  pinned source clone above. No alternative checkpoint or serialization
  conversion is required. The generic Hugging Face checkpoint is not equivalent.

Forty required Python/CSV/text assets were downloaded into memory and
checksum-verified from these public revisions. The two selected BERT checkpoint
files were additionally verified by public Git blob identity, size and local
SHA-256. A newer or similarly named model is not an equivalent replacement.

After placing all 48 assets:

```bash
python3 tools/verify_encoder_assets.py --models "$HOME/omiclass-models"
bash install.sh --prefix "$HOME/omiclass-env" --models "$HOME/omiclass-models" --from-lock
```

Do not repeat acquisition for an existing deployment whose 48-file verification
already passes. Inputs requiring annotations/gene lengths must provide those
permitted resources explicitly; they are separate scientific inputs.

## Validation and replay

Only locally supplied assets are hashed/loaded; no encoder training, checkpoint download or dependency repair occurs automatically. New bundle identities bind source, checkpoint/vocabulary and configuration. Preserve the saved absolute layout for historical replay; relocating identical assets is currently restricted. Configuration overrides cannot silently change a fitted encoder/protocol.

Run isolated small real-checkpoint and CPU/GPU smoke checks when the exact permitted assets are available. Mocked encoders verify API wiring, fitting boundaries and serialization, not the biological identity of arbitrary assets. Missing/unknown versions and incompatible layouts must remain explicit failures. Until source/resource decisions and real execution checks are complete, the candidate must not be advertised as certified end-to-end execution of every configuration.
