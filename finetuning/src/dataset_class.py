#!/usr/bin/env python3
from typing import Any, Dict, List

import torch
from torch.utils.data import Dataset


# -------------------------------
# Dataset
# -------------------------------
class ResidueInterfaceDataset(Dataset):
    """Sequences with per-residue interface labels, tokenized on the fly."""

    def __init__(self, seqs: List[str], labels: List[List[int]], tokenizer: Any,
                 max_length: int = 1024) -> None:
        """Store the sequences, their labels and the tokenizer."""
        self.seqs = seqs
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        """Return the number of sequences."""
        return len(self.seqs)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Return the input ids, attention mask and labels (-100 = ignored) of one sequence."""
        seq = self.seqs[idx]
        lab = self.labels[idx]

        # tokenized sequence
        encoding = self.tokenizer(
            seq,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )

        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)

        # labels
        label_tensor = torch.full((self.max_length,), -100, dtype=torch.float)
        start_idx = 1
        end_idx = min(len(lab) + start_idx, self.max_length - 1)
        label_tensor[start_idx:end_idx] = torch.tensor(
            lab[: end_idx - start_idx], dtype=torch.float)

        # return
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": label_tensor
        }
