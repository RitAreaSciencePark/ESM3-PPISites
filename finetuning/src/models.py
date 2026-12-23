from typing import Any, Dict, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, T5EncoderModel
from esm.models.esm3 import ESM3
from huggingface_hub import PyTorchModelHubMixin  # <-- 1. Import Mixin


def focal_loss_with_logits(logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.25,
                           gamma: float = 2.0) -> torch.Tensor:
    """Return the mean focal loss of the logits (currently unused by the model)."""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    p_t = probs * targets + (1 - probs) * (1 - targets)
    focal_term = (1 - p_t) ** gamma
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    loss = alpha_t * focal_term * bce
    return loss.mean()

class L2Norm(nn.Module):
    """L2 normalization of the last dimension."""

    def __init__(self, eps: float = 1e-12) -> None:
        """Store the epsilon of the normalization."""
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return x normalized along its last dimension."""
        return F.normalize(x, p=2, dim=-1, eps=self.eps)


# -------------------------------
# Model
# -------------------------------
class ModelForResidueClassification(nn.Module, PyTorchModelHubMixin):
    """A pretrained protein language model with a per-residue binary classification head."""

    def __init__(self, model_name: str,
                 pos_weight: Optional[Union[float, torch.Tensor]] = None,
                 focal_alpha: float = 0.25, num_unfrozen_layers: Optional[int] = None,
                 **kwargs: Any) -> None:
        """Load the backbone, add the head and freeze the backbone when requested."""
        super().__init__()

        self.model_name = model_name
        self.num_unfrozen_layers = num_unfrozen_layers
        self.focal_alpha = focal_alpha

        # Ensure pos_weight is handled nicely for JSON serialization (Hub configs require this)
        if isinstance(pos_weight, torch.Tensor):
            self.pos_weight = pos_weight
        elif pos_weight is not None:
            self.pos_weight = torch.tensor(pos_weight, dtype=torch.float)
        else:
            self.pos_weight = None

        # load model (encoder only for encoder-decoder models)
        if any(x in model_name for x in ["ankh", "T5", "t5"]):
            self.model = T5EncoderModel.from_pretrained(model_name)
            self.hidden_size = self.model.config.hidden_size
        elif "esm3" in model_name:
            self.model = ESM3.from_pretrained("esm3_sm_open_v1").float()
            self.hidden_size = self.model.encoder.sequence_embed.weight.shape[1]
        else:
            self.model = AutoModel.from_pretrained(model_name)
            self.hidden_size = self.model.config.hidden_size

        # -------------------------------
        # Z-scoring buffers (feature standardization)
        # Fit via fit_scaler() on the training set before training starts.
        # Defaults to mean=0, std=1 (no-op) until fit_scaler() is called.
        # -------------------------------
        self.register_buffer("feature_mean", torch.zeros(self.hidden_size))
        self.register_buffer("feature_std", torch.ones(self.hidden_size))

        self.norm = nn.LayerNorm(self.hidden_size)
        self.classifier = nn.Linear(self.hidden_size, 1)
        self.logit_bias = nn.Parameter(torch.tensor(0.0))

        # Freeze backbone layers if requested
        if num_unfrozen_layers is not None:
            self._freeze_backbone(num_unfrozen_layers)

    def _get_transformer_layers(self) -> nn.ModuleList:
        """Return the ModuleList of transformer blocks for the loaded backbone."""
        if any(x in self.model_name for x in ["ankh", "T5", "t5"]):
            # T5EncoderModel: layers live at model.encoder.block
            return self.model.encoder.block
        elif "esm3" in self.model_name:
            # CONFIRM this path via inspection before relying on it:
            #   for name, module in model.named_modules():
            #       if name.count('.') <= 2: print(name, type(module).__name__)
            return self.model.transformer.blocks
        else:
            # Generic HF AutoModel (e.g. ESM2 via transformers): model.encoder.layer
            return self.model.encoder.layer

    def _freeze_backbone(self, num_unfrozen_layers: int) -> None:
        """Freeze the backbone except its last layers; the head always trains."""
        # 1. Freeze everything in the backbone first
        for param in self.model.parameters():
            param.requires_grad = False

        # 2. Unfreeze only the last N transformer layers
        layers = self._get_transformer_layers()
        if num_unfrozen_layers > 0:
            for layer in layers[-num_unfrozen_layers:]:
                for param in layer.parameters():
                    param.requires_grad = True

        # 3. Always keep the classification head trainable.
        #    (feature_mean/feature_std are buffers, not parameters — nothing to unfreeze there.)
        for param in self.classifier.parameters():
            param.requires_grad = True
        self.logit_bias.requires_grad = True

        # Sanity check / log
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"✅ Trainable params: {trainable:,} / {total:,} "
              f"({100 * trainable / total:.2f}%)", flush=True)

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                labels: Optional[torch.Tensor] = None) -> Dict[str, Optional[torch.Tensor]]:
        """Return the logits of every position and the loss when labels are given."""
        # compute logits
        if "esm3" in self.model_name:
            outputs = self.model.forward(sequence_tokens=input_ids)
            hidden_states = outputs.embeddings
        else:
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            hidden_states = outputs.last_hidden_state

        # Apply z-scoring (mean/std fit on the training set via fit_scaler())
#        scaled_hidden_states = (hidden_states - self.feature_mean) / self.feature_std
        scaled = self.norm(hidden_states)
        logits = self.classifier(scaled).squeeze(-1)  # + self.logit_bias

        # compute loss
        loss = None
        if labels is not None:
            mask = labels != -100
            logits_masked = logits[mask]
            labels_masked = labels[mask]

            # Handle pos_weight device dynamically
            pw = self.pos_weight.to(logits.device) if self.pos_weight is not None else None
            loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
            loss = loss_fn(logits_masked, labels_masked)

         #   loss = focal_loss_with_logits(logits_masked, labels_masked,
         #                                 alpha=self.focal_alpha, gamma=1.0)

        return {"loss": loss, "logits": logits}

    @torch.no_grad()
    def fit_scaler(self, train_dataset: Any) -> None:
        """
        Computes per-feature mean/std over all (masked) residue hidden states
        in train_dataset, and stores them in feature_mean / feature_std.
        Must be called once, before training, for z-scoring to have any effect.

        NOTE: currently only implemented for the esm3 path (uses
        self.model.forward(sequence_tokens=...) directly). Generalize the
        forward-pass branch here if you need this for the T5/AutoModel path.
        """
        self.eval()
        device = next(self.parameters()).device

        features = []

        for i in range(len(train_dataset)):
            sample = train_dataset[i]

            input_ids = sample["input_ids"].unsqueeze(0).to(device)
            attention_mask = sample["attention_mask"].unsqueeze(0).to(device)

            outputs = self.model.forward(sequence_tokens=input_ids)
            hidden_states = outputs.embeddings

            mask = attention_mask.bool()
            features.append(hidden_states[mask].cpu())

        features = torch.cat(features, dim=0)

        self.feature_mean.copy_(features.mean(dim=0).to(self.feature_mean.device))
        self.feature_std.copy_(
            features.std(dim=0).clamp(min=1e-6).to(self.feature_std.device)
        )

        print(f"✅ fit_scaler: feature_mean/std computed from {features.shape[0]:,} "
              f"residue vectors.", flush=True)
