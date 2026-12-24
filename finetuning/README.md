# ESM3-PPISites

Fine-tuning ESM3 for protein–protein interaction site prediction, and the
analysis that goes with it.


Run the training and statistics commands (sections 2 and 3) from the repository
root (where `.git` is): the scripts refuse to start anywhere else. They use the
conda environment of `data_preprocessing/slurm/00_setup.slurm` (installed by
`launch.slurm` when missing, which needs the `.env` of the repository root).
Logs go to `logs/finetuning/`.

## 1. Configure

`train_jobs.csv`, one row per experiment:

```
model,train_file,val_file,test_file,dataset_type,epochs,lr,wd,batch_size,gradient_batch,done
EvolutionaryScale/esm3-sm-open-v1,../data/BioLiP-3433_train.csv,../data/BioLiP-3433_val.csv,../data/zk448_test.csv,p,15,0.00002,0.05,1,4,0
EvolutionaryScale/esm3-sm-open-v1,../data/PDBbind-1340_train.csv,../data/PDBbind-1340_val.csv,../data/zk448_test.csv,p,15,0.00002,0.05,1,4,0
```

- `val_file` empty means 5-fold cross validation on `train_file`, once per seed.
- `experiment_name` is what the outputs are tagged with. Leave it empty and the
  training file's name is used instead, as before.
- `done` set to `1` skips the row.

## 2. Train

```
mkdir -p logs/finetuning
sbatch finetuning/slurm/launch.slurm finetuning/train_jobs.csv
```


## 3. Calculate performances statistics

```
sbatch finetuning/slurm/run_statistics.slurm BioLiP-3433_train
```

The argument is the experiment name. This ranks the seeds on validation,
saves the best one as the final model, and writes to `tables/tables_<name>/`:

## 4. Predict on a test set

Sections 4 and 5 are run from `finetuning/`.

```
python src/run_predictions.py \
  --input ../data/zk448_test.csv \
  --id_column uniprot_id \
  --model_dir results_finetuning/models/final_model_BioLiP-3433_train_seed43
  --out results_finetuning/predictions/final_model_predictions_zk448_test.csv
```

Uses `results_finetuning/models/final_model` and writes probabilities, with no
cutoff applied, to
`results_finetuning/predictions/final_model_predictions_zk448_test.csv`.

Point it elsewhere with `--model_dir`, for example
`results_finetuning/models/final_model_BioLiP-3433_train_seed43`.

## 5. ZK448 evaluation

```
python zk_analysis/zk_analysis.py \
  --predictions results_finetuning/predictions/final_model_predictions_zk448_test.csv \
  --test_file ../data/zk448_test.csv \
  --id_column uniprot_id \
  --rsa_file zk_analysis/rsa_zk448.csv \
  --figure_only \
  --out zk_analysis/combined_evaluation.png
```

