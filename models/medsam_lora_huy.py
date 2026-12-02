"""Memory-aware execution helpers for the shared MedSamLoRA architecture."""
from types import MethodType

import torch
from torch.utils.checkpoint import checkpoint


def _checkpointed_encoder(self, x):
    x = self.patch_embed(x)
    if self.pos_embed is not None:
        x = x + self.pos_embed
    for block in self.blocks:
        x = checkpoint(block, x, use_reentrant=False, preserve_rng_state=True) if torch.is_grad_enabled() else block(x)
    return self.neck(x.permute(0, 3, 1, 2))


def enable_gradient_checkpointing(model):
    """Change execution only: retain every shared SAM/LoRA parameter name and value.

    Non-reentrant checkpointing also works when the frozen patch embedding returns
    an input without requires_grad. Encoder.eval() must not disable LoRA gradients.
    """
    encoder = model.sam.image_encoder
    encoder.forward = MethodType(_checkpointed_encoder, encoder)
    return model


def decode_embeddings(model, embeddings, boxes):
    """Decode each image with its own prompt (SAM's decoder is prompt-batched)."""
    logits = []
    for index in range(len(embeddings)):
        with torch.no_grad():
            sparse, dense = model.sam.prompt_encoder(
                points=None, boxes=boxes[index:index + 1, None, :].float(), masks=None)
        low, _ = model.sam.mask_decoder(
            image_embeddings=embeddings[index:index + 1],
            image_pe=model.sam.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
            multimask_output=False)
        logits.append(low)
    return torch.cat(logits)
