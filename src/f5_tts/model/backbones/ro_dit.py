"""
Ro-F5TTS backbone: frozen F5-TTS DiT + lightweight input-level language adapter
(arXiv:2512.12297).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from f5_tts.model.backbones.dit import DiT
from f5_tts.model.modules import ConvNeXtV2Block, get_pos_embed_indices


def _strip_switch_tokens(text: torch.Tensor, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Shift token ids by +1 (pad -1 -> 0, switch '~' -2 -> -1), strip switch markers,
    and return (tokens, switch_cumsum) both padded/curtailed to (batch, seq_len).

    switch_cumsum == 0 marks the default (Romanian) region;
    switch_cumsum == 1 marks the switched (English) region inside ~...~.
    """
    text = text + 1  # use 0 as filler token; -1 marks '~' language switch
    switch_lang = text == -1
    switch_cumsum = switch_lang.cumsum(dim=1) % 2

    batch = text.shape[0]
    if not switch_lang.any():
        text = text[:, :seq_len]
        switch_cumsum = switch_cumsum[:, :seq_len]
        pad_len = seq_len - text.shape[1]
        if pad_len > 0:
            text = F.pad(text, (0, pad_len), value=0)
            switch_cumsum = F.pad(switch_cumsum, (0, pad_len), value=0)
        return text, switch_cumsum

    out_text = text.new_zeros((batch, seq_len))
    out_switch = switch_cumsum.new_zeros((batch, seq_len))
    for i in range(batch):
        keep = ~switch_lang[i]
        row_text = text[i, keep][:seq_len]
        row_switch = switch_cumsum[i, keep][:seq_len]
        n = row_text.shape[0]
        out_text[i, :n] = row_text
        out_switch[i, :n] = row_switch
    return out_text, out_switch


class LanguageModule(nn.Module):
    """Input-level adapter that extends F5-TTS to Romanian (arXiv:2512.12297).

    A trainable character embedding matrix (initialized from the frozen F5-TTS
    embedding) followed by a stack of ConvNeXt-V2 blocks modeling character
    co-dependencies as a soft letter-to-sound layer.
    """

    def __init__(
        self,
        text_num_embeds=256,
        text_dim=None,
        conv_mult=2,
        conv_layers=4,
        mask_padding=True,
        embeddings=None,
    ):
        super().__init__()
        self.text_blocks = nn.Sequential(*[ConvNeXtV2Block(text_dim, text_dim * conv_mult) for _ in range(conv_layers)])
        if embeddings is None:
            self.text_embed = nn.Embedding(text_num_embeds + 1, text_dim)
        else:
            self.text_embed = embeddings
        self.mask_padding = mask_padding

    def forward_stripped(self, tokens: torch.Tensor, switch_cumsum: torch.Tensor) -> torch.Tensor:
        """Forward pass on already-stripped/padded (tokens, switch_cumsum)."""
        # Feed a neutral placeholder id in switched (English) spans
        source_text = tokens.masked_fill(switch_cumsum.bool(), 1)
        text_mask = source_text == 0 if self.mask_padding else None

        x = self.text_embed(source_text)
        if text_mask is not None:
            mask_expanded = text_mask.unsqueeze(-1).expand(-1, -1, x.size(-1))
            x = x.masked_fill(mask_expanded, 0.0)
            for block in self.text_blocks:
                x = block(x)
                x = x.masked_fill(mask_expanded, 0.0)
        else:
            x = self.text_blocks(x)

        return x

    def forward(self, text: torch.Tensor, seq_len: int) -> torch.Tensor:  # text: (b, nt)
        tokens, switch_cumsum = _strip_switch_tokens(text, seq_len)
        return self.forward_stripped(tokens, switch_cumsum)

    def set_emb(self, embeddings):
        self.text_embed = embeddings


class RoDiT(DiT):
    """DiT backbone extended with a trainable Romanian input adapter (`language_module`).

    Leaves the base `DiT` architecture untouched and preserves exact checkpoint keys
    (`language_module.*` alongside all standard `DiT` weights).
    """

    switch_char: str = "~"

    def __init__(
        self,
        *,
        mel_dim=100,
        text_num_embeds=256,
        text_dim=None,
        text_mask_padding=True,
        adapter_conv_layers=4,
        adapter_conv_mult=2,
        **kwargs,
    ):
        super().__init__(
            mel_dim=mel_dim,
            text_num_embeds=text_num_embeds,
            text_dim=text_dim,
            text_mask_padding=text_mask_padding,
            **kwargs,
        )
        resolved_text_dim = mel_dim if text_dim is None else text_dim
        self.language_module = LanguageModule(
            text_num_embeds=text_num_embeds,
            text_dim=resolved_text_dim,
            conv_mult=adapter_conv_mult,
            conv_layers=adapter_conv_layers,
            mask_padding=text_mask_padding,
        )
        self._active_lang = "ro"

    def freeze_backbone(self) -> None:
        """Freeze all base F5-TTS parameters and train only `language_module`."""
        for p in self.parameters():
            p.requires_grad = False
        for p in self.language_module.parameters():
            p.requires_grad = True

    def init_adapter_embeddings(self) -> None:
        """Copy frozen base character embeddings into `language_module` in-place."""
        with torch.no_grad():
            self.language_module.text_embed.weight.copy_(self.text_embed.text_embed.weight)

    def _embed_text(self, text: torch.Tensor, seq_len: int, drop_text: bool = False, lang: str = "ro") -> torch.Tensor:
        tokens, switch_cumsum = _strip_switch_tokens(text, seq_len)
        batch = tokens.shape[0]

        if drop_text:  # cfg for text
            tokens = torch.zeros_like(tokens)

        te = self.text_embed
        text_mask = tokens == 0 if te.mask_padding else None
        text_embedded_en = te.text_embed(tokens)

        if lang == "ro" and not drop_text:
            # switch_cumsum == 0: Romanian (language adapter); switch_cumsum == 1: English (frozen embedding)
            text_embedded_ro = self.language_module.forward_stripped(tokens, switch_cumsum)
            out = torch.where(
                switch_cumsum.unsqueeze(-1).bool(),
                text_embedded_en,
                text_embedded_ro,
            )
        else:
            out = text_embedded_en

        if text_mask is not None:
            out = out.masked_fill(text_mask.unsqueeze(-1).expand(-1, -1, out.size(-1)), 0.0)

        if te.extra_modeling:
            batch_start = torch.zeros((batch,), dtype=torch.long)
            pos_idx = get_pos_embed_indices(batch_start, seq_len, max_pos=te.precompute_max_pos)
            out = out + te.freqs_cis[pos_idx]

            if te.mask_padding:
                mask_expanded = text_mask.unsqueeze(-1).expand(-1, -1, out.size(-1))
                out = out.masked_fill(mask_expanded, 0.0)
                for block in te.text_blocks:
                    out = block(out)
                    out = out.masked_fill(mask_expanded, 0.0)
            else:
                out = te.text_blocks(out)

        return out

    def get_input_embed(
        self,
        x,  # b n d
        cond,  # b n d
        text,  # b nt
        drop_audio_cond: bool = False,
        drop_text: bool = False,
        cache: bool = True,
    ):
        seq_len = x.shape[1]
        if cache:
            if drop_text:
                if self.text_uncond is None:
                    self.text_uncond = self._embed_text(text, seq_len, drop_text=True, lang=self._active_lang)
                text_embed = self.text_uncond
            else:
                if self.text_cond is None:
                    self.text_cond = self._embed_text(text, seq_len, drop_text=False, lang=self._active_lang)
                text_embed = self.text_cond
        else:
            text_embed = self._embed_text(text, seq_len, drop_text=drop_text, lang=self._active_lang)

        return self.input_embed(x, cond, text_embed, drop_audio_cond=drop_audio_cond)

    def forward(self, *args, lang: str = "ro", **kwargs):
        prev_lang = self._active_lang
        self._active_lang = lang
        try:
            return super().forward(*args, **kwargs)
        finally:
            self._active_lang = prev_lang
