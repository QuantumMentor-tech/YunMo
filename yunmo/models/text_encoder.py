"""Frozen text encoder wrapper supporting mT5, T5, and CLIP."""

from __future__ import annotations

from typing import Any

import torch
from transformers import AutoTokenizer, CLIPTextModel, MT5EncoderModel, T5EncoderModel

from yunmo.utils.logging import get_logger

logger = get_logger("models.text_encoder")


class TextEncoderWrapper:
    """Wrapper over a frozen Hugging Face text encoder (mT5, T5, or CLIP)."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        max_length: int = 77,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.model = model.to(device=device, dtype=dtype).eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.device = torch.device(device)
        self.dtype = dtype

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model: str = "google/mt5-small",
        encoder_type: str = "auto",
        max_length: int = 77,
        device: str = "cpu",
        precision: str = "fp32",
    ) -> TextEncoderWrapper:
        """Load a frozen text encoder and tokenizer from Hugging Face Hub or local path."""
        dtype = torch.float32 if device == "cpu" or precision == "fp32" else torch.float16
        kind = encoder_type.lower()
        if kind == "auto":
            lower_name = pretrained_model.lower()
            if "mt5" in lower_name:
                kind = "mt5"
            elif "t5" in lower_name:
                kind = "t5"
            elif "clip" in lower_name:
                kind = "clip"
            else:
                kind = "mt5"

        logger.info("Loading text encoder '%s' (type=%s, device=%s)...", pretrained_model, kind, device)
        tokenizer = AutoTokenizer.from_pretrained(pretrained_model)
        if kind == "mt5":
            model = MT5EncoderModel.from_pretrained(pretrained_model, torch_dtype=dtype)
        elif kind == "t5":
            model = T5EncoderModel.from_pretrained(pretrained_model, torch_dtype=dtype)
        elif kind == "clip":
            model = CLIPTextModel.from_pretrained(pretrained_model, torch_dtype=dtype)
        else:
            raise ValueError(f"Unsupported encoder_type '{encoder_type}'. Expected 'auto', 'mt5', 't5', or 'clip'.")

        return cls(model=model, tokenizer=tokenizer, max_length=max_length, device=device, dtype=dtype)

    @torch.no_grad()
    def encode(self, texts: str | list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode one or more prompts into ``(embeddings [B, L, D], attention_mask [B, L])``."""
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            raise ValueError("texts must be non-empty")

        tokens = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        input_ids = tokens["input_ids"].to(self.device)
        attention_mask = tokens["attention_mask"].to(self.device)
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        embeddings = outputs.last_hidden_state
        return embeddings, attention_mask

    @torch.no_grad()
    def encode_null(self, batch_size: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode the empty prompt ``""`` for classifier-free guidance (CFG)."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        return self.encode([""] * batch_size)

