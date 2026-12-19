## Data Preprocessing

This folder contains a bi-modal filtering workflow (sequence-based with MMseqs2, structure-based with Foldseek) that is applied to the following datasets:

External benchmark:
- ZK448 test set, N=336
Training datasets:
- BioLiP, split into BioLiP-val with N=228 and BioLiP-train with N=4187
- PDBbind, split into PDBbind-val with N=180 and PDBbind-train with N=1575

Both validation sets do not admit entries with sequence or structural homology to the training sets.
Structures are generated using ESM3-open (`esm3-open`, weights `esm3-sm-open-v1`, MIT license according to its HuggingFace model card) and require a HuggingFace token.
Both training and validation sets do not admit entries with sequence or structural similarity to the external benchmark ZK448.

Train and validation sets are filtered against the external benchmark. The hits between validation and train are removed from the validation set, from the train set or from the one losing fewer proteins, as set by `remove_overlap_from` (`validation`, `training` or `cheapest`; currently `training`) in `config/pipeline.json`; only train proteins that survive the benchmark filter count. A protein is removed when it is too similar to a protein of the other set (MMseqs2: sequence identity > 25%; Foldseek: E-value < 1e-3 and query- or target-normalized TM-score > 0.5).

**Added to the original protocol:** the original pipeline screened only the train sets against the external benchmark. Here the validation sets are screened against ZK448 too, with the same two tools (e.g. the PDBbind validation entry `3G7Z_B` has the same sequence as the ZK448 entry `P62554`). The structure threshold also uses both normalizations (query or target), while the original filtering (`filter_foldseek.py`) checked only the query-normalized TM-score.

To run the pipeline copy `.env.example` to `.env` in the repository root, set `HF_TOKEN` and edit `config/pipeline.json` if needed. Then run, one step after the previous one has finished (`sbatch --dependency=afterok:<jobid>` chains them):

Run everything from the repository root (where `.git` is):

```
mkdir -p logs/data_preprocessing
bash data_preprocessing/slurm/00_setup.slurm
sbatch data_preprocessing/slurm/01_mmseqs_hits.slurm
sbatch data_preprocessing/slurm/02_esm3.slurm
sbatch data_preprocessing/slurm/03_foldseek_hits.slurm
sbatch data_preprocessing/slurm/04_filter.slurm
sbatch data_preprocessing/slurm/05_sankey.slurm
```

Steps 01 and 03 compute the hits and save them (`m8_files/`, one table per query-target pair and tool). Step 01 runs the same MMseqs2 commands as the original `mmseq2_clean_leakage.sh` (`createdb`, `search -s 9 --min-seq-id 0.25`, `convertalis`), but keeps the matches table that the original script deleted. Step 03 saves all Foldseek hits. Step 04 (`scripts/filter_hits.py`) removes the proteins listed in the MMseqs2 tables and those above the Foldseek thresholds of `config/pipeline.json`, writes the final csv files in `data/` and, in `removed_ids/`, the removed proteins with tool and partner set. The Foldseek thresholds and `remove_overlap_from` can therefore be changed without recomputing the hits. The original `filter_foldseek.py` and `create_final_dataset.py` were replaced by `filter_hits.py`.
