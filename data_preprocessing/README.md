## Data Preprocessing

This folder contains a bi-modal filtering workflow (sequence-based with MMseqs2, structure-based with Foldseek) that is applied to the following datasets:

External benchmark:
- ZK448 test set, N=336
Training datasets:
- BioLiP, split into BioLiP-val with N=228 and BioLiP-train with N=4187
- PDBbind, split into PDBbind-val with N=180 and PDBbind-train with N=1575

Initial files are named `<dataset>-<N>_<split>.csv`, where N is the number of proteins in the initial train split (header excluded); final files in `data/` use the train size after filtering.

Both validation sets do not admit entries with sequence or structural homology to the training sets.
Structures are generated using ESM3-open (`esm3-open`, weights `esm3-sm-open-v1`, MIT license according to its HuggingFace model card) and require a HuggingFace token.
Both training and validation sets do not admit entries with sequence or structural similarity to the external benchmark ZK448.

Train and validation sets are filtered against the external benchmark. The hits between validation and train are removed from the validation set, from the train set or from the one losing fewer proteins, as set by `remove_overlap_from` (`validation`, `training` or `cheapest`; currently `validation`) in `config/pipeline.json`; only train proteins that survive the benchmark filter count. A protein is removed when it is too similar to a protein of the other set (MMseqs2: sequence identity > 25%; Foldseek: E-value < 1e-3 and query- or target-normalized TM-score > 0.5).

Final sizes with `remove_overlap_from = validation`: BioLiP 3433 train and 73 validation, PDBbind 1340 train and 94 validation.

**Added to the original protocol:** the original pipeline screened only the train sets against the external benchmark. Here the validation sets are screened against ZK448 too, with the same two tools (e.g. the PDBbind validation entry `3G7Z_B` has the same sequence as the ZK448 entry `P62554`). The structure threshold uses both normalizations (query or target).

To run the pipeline copy `.env.example` to `.env` in the repository root, set `HF_TOKEN` and edit `config/pipeline.json` if needed. Then run the commands below: all steps are chained with `--dependency=afterok` (01 and 02 wait for the setup 00, 03 waits for 02, 04 for 01 and 03, 05 for 04). Structures, binaries and the model cache are kept in `data_preprocessing/work/` (git-ignored; set by `work_dir` in `config/pipeline.json`).

Run everything from the repository root (where `.git` is):

```
mkdir -p logs/data_preprocessing
J0=$(sbatch --parsable data_preprocessing/slurm/00_setup.slurm)
J1=$(sbatch --parsable --dependency=afterok:$J0 data_preprocessing/slurm/01_mmseqs_hits.slurm)
J2=$(sbatch --parsable --dependency=afterok:$J0 data_preprocessing/slurm/02_esm3.slurm)
J3=$(sbatch --parsable --dependency=afterok:$J2 data_preprocessing/slurm/03_foldseek_hits.slurm)
J4=$(sbatch --parsable --dependency=afterok:$J1:$J3 data_preprocessing/slurm/04_filter.slurm)
sbatch --dependency=afterok:$J4 data_preprocessing/slurm/05_plots.slurm
```

Steps 01 and 03 compute the hits and save them (`m8_files/`, one table per query-target pair and tool). Step 01 runs the same MMseqs2 commands as the original `mmseq2_clean_leakage.sh` (`createdb`, `search -s 9 --min-seq-id 0.25`, `convertalis`), but keeps the matches table that the original script deleted. Step 03 saves all Foldseek hits. Step 04 (`scripts/filter_hits.py`) removes the proteins listed in the MMseqs2 tables and those above the Foldseek thresholds of `config/pipeline.json`, writes the final csv files in `data/` and, in `removed_ids/`, the removed proteins with tool and partner set. The Foldseek thresholds and `remove_overlap_from` can therefore be changed without recomputing the hits.

Step 05 (`scripts/plot_results.py`) draws `dataset_sankey.png` from the csv files and the removed-ids tables. It follows `remove_overlap_from`: with `validation` the train flow has the ZK448 rows and the validation flow has the train and ZK448 rows; with `training` the two flows swap. Each removed protein is shown at the first step that flags it (MMseqs2 steps first, then Foldseek).

The same step also draws `foldseek_scatter_train.png` and `foldseek_scatter_validation.png`: 2D scatters of the Foldseek hits of the train and validation splits of both datasets (x query TM-score, y target TM-score). Hits that pass the removal rule of `config/pipeline.json` are grey; the kept hits are colored by -log10 E-value (heatmap, capped at 5).
