# F5-TTS-RO: Extending F5-TTS to Romanian TTS via Lightweight Input Adaptation

[![Paper (ConsILR-2025)](https://img.shields.io/badge/ConsILR--2025-10.47743%2FConsILR2025.04-blue)](https://doi.org/10.47743/ConsILR2025.04)
[![arXiv](https://img.shields.io/badge/arXiv-2512.12297-b31b1b.svg)](https://arxiv.org/abs/2512.12297)
[![Google Scholar](https://img.shields.io/badge/Google%20Scholar-Citation-4285F4)](https://scholar.google.com/citations?view_op=view_citation&hl=ro&user=PsVJEdcAAAAJ&citation_for_view=PsVJEdcAAAAJ:qjMakFHDy7sC)
[![Audio Samples](https://img.shields.io/badge/Audio-Samples-orange)](samples/)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)

Official implementation of **F5-TTS-RO: Extending F5-TTS to Romanian TTS via Lightweight Input Adaptation**
by Radu-Gabriel Chivereanu and Tiberiu Boroș (Research Institute for Artificial Intelligence
"Mihai Drăgănescu", Romanian Academy / RACAI), published at
[ConsILR-2025](https://conferences.info.uaic.ro/consilr/2025/proceedings-2025.html)
([PDF](https://conferences.info.uaic.ro/consilr/2025/papers/RChivereanu.pdf),
[arXiv:2512.12297](https://arxiv.org/abs/2512.12297),
[Google Scholar](https://scholar.google.com/citations?view_op=view_citation&hl=ro&user=PsVJEdcAAAAJ&citation_for_view=PsVJEdcAAAAJ:qjMakFHDy7sC)).

This codebase starts from [SWivid/F5-TTS](https://github.com/SWivid/F5-TTS) (leaving the
upstream `DiT` backbone and `Trainer` untouched) and adds the Romanian input-level adapter,
frozen-backbone trainer, configs, and CLI/Gradio wiring. Audio samples are available at
[`samples/`](samples/).

### What's New vs. Upstream F5-TTS

- [`src/f5_tts/model/backbones/ro_dit.py`](src/f5_tts/model/backbones/ro_dit.py): `LanguageModule` and `RoDiT(DiT)` backbone with `~` code-switching.
- [`src/f5_tts/model/language_trainer.py`](src/f5_tts/model/language_trainer.py): `LanguageAdapterTrainer(Trainer)` with frozen base weights and `adapter_*.safetensors` export.
- [`src/f5_tts/configs/ROTTS_v1_Base.yaml`](src/f5_tts/configs/ROTTS_v1_Base.yaml), [`ROTTS_Small.yaml`](src/f5_tts/configs/ROTTS_Small.yaml), [`run_training.sh`](run_training.sh), [`src/f5_tts/train/compare.py`](src/f5_tts/train/compare.py): Ro-F5TTS configs, training launcher, and comparison script.
- Minimal wiring hooks in `model/` ([`__init__.py`](src/f5_tts/model/__init__.py), [`cfm.py`](src/f5_tts/model/cfm.py), [`utils.py`](src/f5_tts/model/utils.py), [`dataset.py`](src/f5_tts/model/dataset.py)), `infer/` ([`infer_cli.py`](src/f5_tts/infer/infer_cli.py), [`infer_gradio.py`](src/f5_tts/infer/infer_gradio.py), [`utils_infer.py`](src/f5_tts/infer/utils_infer.py)), and `train/` ([`finetune_cli.py`](src/f5_tts/train/finetune_cli.py), [`train.py`](src/f5_tts/train/train.py), [`finetune_gradio.py`](src/f5_tts/train/finetune_gradio.py)).

> For upstream F5-TTS documentation, English/Chinese usage, and deployment runtimes, refer
> to [SWivid/F5-TTS](https://github.com/SWivid/F5-TTS).

## Method & Architecture

Adapting a zero-shot TTS model to a new language with limited speaker diversity (the
Romanian SWARA corpus contains ~21 hours from only 17 speakers) presents a core
**pronunciation vs. voice-cloning trade-off**: fine-tuning the entire backbone yields
cleaner native pronunciation, but overfits to the small speaker set, degrades zero-shot
speaker similarity, and causes catastrophic forgetting of the model's original languages.

**F5-TTS-RO intentionally trades off some pronunciation accuracy in favor of preserving
zero-shot voice cloning and original language capabilities.** All pretrained F5-TTS
weights (~335M parameters) remain completely frozen; only a lightweight **~5.53M-parameter
input-level adapter** (`LanguageModule`, ~1.6% of total parameters) is trained on the text
input side:

```
ŷ = TTS( ConvNeXt( E_R(x) ) )
```

### Where the Language Adapter Lives

The adapter is implemented in **`src/f5_tts/model/backbones/ro_dit.py`** as
`LanguageModule` inside the `RoDiT(DiT)` backbone subclass (leaving upstream
`src/f5_tts/model/backbones/dit.py` untouched). It sits **directly in front of the frozen
F5-TTS text encoder**, replacing the raw character embedding lookup for Romanian tokens
before they enter the frozen `TextEmbedding` ConvNeXt stack and `DiT` transformer blocks:

```text
Input characters x
  ├── Romanian spans (default) ──▶ [TRAINABLE] RoDiT.language_module (~5.53M params)
  │                                  • language_module.text_embed   (Embedding, vocab+1 × 512)
  │                                  • language_module.text_blocks  (4× ConvNeXtV2Block, dim 512)
  │                                                │
  └── English spans (~...~)    ──▶ [FROZEN]    TextEmbedding.text_embed (base F5-TTS E_TTS)
                                                   │
                                                   ▼  (positional merge in RoDiT._embed_text)
                                   [FROZEN]    TextEmbedding (sinusoidal pos emb + 4× ConvNeXtV2)
                                                   │
                                                   ▼
                                   [FROZEN]    InputEmbedding + 22× DiTBlock + output head ──▶ Mel
```

Specifically:
- **`LanguageModule`** (`src/f5_tts/model/backbones/ro_dit.py`, checkpoint keys
  `transformer.language_module.text_embed.*` and `transformer.language_module.text_blocks.*`):
  - `text_embed`: trainable Romanian character embedding matrix initialized in-place from
    the frozen F5-TTS embedding (`RoDiT.init_adapter_embeddings()`).
  - `text_blocks`: 4× 1D `ConvNeXtV2Block` layers (`dim=512`, `intermediate_dim=1024`)
    acting as a continuous **"soft" letter-to-sound layer** that maps Romanian character
    sequences into the representation space expected by the frozen F5-TTS encoder.
- **Injection point**: `RoDiT._embed_text()` strips `~` code-switch markers, routes
  Romanian spans (region `0`) through `self.language_module` and English spans (region `1`,
  inside `~...~`) through the frozen `self.text_embed.text_embed`, merges them with
  `torch.where`, and feeds the merged sequence into the frozen sinusoidal positional
  encoding and 4 frozen `TextEmbedding.text_blocks`.
- **Freezing enforcement**: `RoDiT.freeze_backbone()` and `LanguageAdapterTrainer`
  (`src/f5_tts/model/language_trainer.py`) set `requires_grad = False` on the entire
  base F5-TTS model and keep only `transformer.language_module.*` trainable (applied
  consistently across `run_training.sh`, `finetune_cli.py`, and `train.py`).

### Pronunciation vs. Voice-Cloning Trade-off (Paper Results)

Evaluated on 1,000 Romanian utterances from **Common Voice 22.0** (Whisper-medium-Romanian
for WER/MER/WIL/WIP and TitaNet-L cosine similarity for speaker cloning):

| System | WER (↓) | MER (↓) | WIL (↓) | WIP (↑) | Speaker Sim. (TitaNet-L, ↑) |
|---|---:|---:|---:|---:|---:|
| MMS-TTS-RON | 5.77% | 5.63% | 9.52% | 90.48% | N/A |
| **F5-TTS-RO (input adapter, frozen base)** | **5.27%** | **5.15%** | **8.23%** | **91.77%** | **0.9013 ± 0.0319** |
| F5-TTS (full fine-tune) | 3.62% | 3.52% | 5.39% | 96.92% | 0.7946 ± 0.0578 |

Key takeaways from the paper's objective and subjective evaluations (20 native listeners):
- **Strong voice cloning**: freezing the acoustic backbone preserves speaker timbre and
  speaking style (`0.9013` mean TitaNet-L similarity vs. `0.7946` for full fine-tuning;
  listeners frequently struggled to distinguish synthesized voices from the real speaker).
- **Pronunciation trade-off**: F5-TTS-RO outperforms MMS-TTS-RON on WER (`5.27%` vs.
  `5.77%`), but trails full fine-tuning (`3.62%`) and exhibits an occasional residual
  English accent on Romanian words because the frozen backbone was never directly trained
  on Romanian phonology and the small input adapter cannot express every phonetic nuance
  alone. If maximum native pronunciation accuracy matters more than preserving zero-shot
  voice cloning across unseen speakers, full fine-tuning is preferable; if zero-shot voice
  cloning and multilingual retention are the priority, the input adapter gives a much
  better balance.
- **Zero-shot code-switching**: keeping the base embedding matrix frozen enables
  Romanian–English code-switching within the same utterance via `~...~` without any
  bilingual training data, though transitions remain limited since the two embedding spaces
  are not explicitly aligned during training.

## Installation

```bash
conda create -n f5-tts-ro python=3.10
conda activate f5-tts-ro

# Install PyTorch matching your CUDA / device setup, e.g.:
pip install torch==2.4.0+cu124 torchaudio==2.4.0+cu124 --extra-index-url https://download.pytorch.org/whl/cu124

# Editable install
pip install -e .
```

## Inference

### Command Line (`f5-tts_infer-cli`)

#### 1. Default Romanian checkpoint

Uses `ckpts/ro_tts_lang_mod/model_last.pt` (or automatically overlays
`ckpts/ro_tts_lang_mod/adapter_last.safetensors` onto the base F5-TTS weights if only the
adapter file is present) and `data/ro_tts_pinyin/vocab.txt`:

```bash
f5-tts_infer-cli \
    --model ROTTS_v1_Base \
    --no_ema \
    --ref_audio "reference.wav" \
    --ref_text "Transcrierea audio de referință." \
    --gen_text "Bună ziua! Acesta este un test cu ~code switching~ în engleză." \
    --output_dir outputs \
    --output_file out.wav
```

- `--no_ema` loads `model_state_dict` directly (recommended for Ro-F5TTS checkpoints; omit
  it to load `ema_model_state_dict` instead).
- Plain Romanian text requires no special tokens; wrap English spans in `~...~` for
  code-switching.
- Pass `--ref_text ""` to transcribe `--ref_audio` automatically with Whisper.

#### 2. Custom or legacy checkpoint

```bash
f5-tts_infer-cli \
    --model ROTTS_v1_Base \
    --ckpt_file path/to/checkpoint.pt \
    --vocab_file data/ro_tts_pinyin/vocab.txt \
    --no_ema \
    --ref_audio "reference.wav" \
    --ref_text "Transcrierea audio de referință." \
    --gen_text "Text de sintetizat în limba română."
```

- Unexpected keys from older experimental checkpoints are ignored with a warning, while
  missing required weights still fail loudly.

#### 3. Adapter-only checkpoint

Overlay a lightweight `adapter_*.safetensors` file (local path or `hf://...`) directly
onto the pretrained `SWivid/F5-TTS` base weights:

```bash
f5-tts_infer-cli \
    --model ROTTS_v1_Base \
    --adapter_ckpt ckpts/ro_tts_lang_mod/adapter_last.safetensors \
    --ref_audio "reference.wav" \
    --ref_text "Transcrierea audio de referință." \
    --gen_text "Bună ziua!"
```

### Python API

```python
from f5_tts.api import F5TTS

tts = F5TTS(
    model="ROTTS_v1_Base",
    ckpt_file="ckpts/ro_tts_lang_mod/model_last.pt",  # or adapter_last.safetensors
    vocab_file="data/ro_tts_pinyin/vocab.txt",
    use_ema=False,
)
wav, sr, spec = tts.infer(
    ref_file="reference.wav",
    ref_text="Transcrierea audio de referință.",
    gen_text="Bună ziua! Test de ~code switching~.",
    file_wave="out.wav",
)
```

### Gradio Web UI

```bash
f5-tts_infer-gradio --port 7860
```

Select **Ro-F5TTS** to synthesize Romanian (and `~...~` code-switched text), or use
**Custom** to load any local or `hf://` full or adapter-only checkpoint.

## Training

The paper trains the adapter on the Romanian **SWARA** corpus (~21 h, 17 speakers),
prepared under `data/ro_tts_pinyin/` using `src/f5_tts/train/datasets/prepare_csv_wavs.py`
(`pinyin` tokenizer, which preserves Romanian diacritics unchanged) and its `vocab.txt`.

Paper hyperparameters (Table 1):

| Hyperparameter | Value |
|---|---|
| Learning rate | `1e-4` |
| Batch size | `16384` audio frames (`max_samples = 128`) |
| Warmup updates | `50` |
| Total updates | `40500` |
| Hardware | 1× NVIDIA A100 (~12 h) |

Launch training with `run_training.sh` (authenticate with `wandb login` / `WANDB_API_KEY`,
or pass `--logger None` to disable W&B):

```bash
./run_training.sh
```

`run_training.sh` runs `finetune_cli.py --exp_name ROTTS_v1_Base --finetune ...`, which
automatically fetches the frozen pretrained `F5TTS_v1_Base` backbone from Hugging Face
(override with `--pretrain <path>`), trains only `transformer.language_module`, and writes
both full resumable checkpoints (`ckpts/ro_tts_lang_mod/model_last.pt`) and lightweight
adapter-only weights (`ckpts/ro_tts_lang_mod/adapter_last.safetensors`).

## Citation

If you use this code or method in your research, please cite our paper:

```bibtex
@inproceedings{chivereanu-boros-2025-f5tts-ro,
  title     = {{F5-TTS-Ro}: Extending {F5-TTS} to {Romanian} {TTS} via Lightweight Input Adaptation},
  author    = {Chivereanu, Radu-Gabriel and Boro{\c{s}}, Tiberiu},
  booktitle = {Proceedings of the 20th International Conference on Linguistic Resources and Tools for Natural Language Processing (ConsILR-2025)},
  year      = {2025},
  address   = {Bucharest, Romania},
  doi       = {10.47743/ConsILR2025.04},
  url       = {https://doi.org/10.47743/ConsILR2025.04}
}
```

Preprint version:

```bibtex
@misc{chivereanu2025f5ttsro,
  title         = {{F5-TTS-RO}: Extending {F5-TTS} to {Romanian} {TTS} via Lightweight Input Adaptation},
  author        = {Chivereanu, Radu-Gabriel and Boro{\c{s}}, Tiberiu},
  year          = {2025},
  eprint        = {2512.12297},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  doi           = {10.48550/arXiv.2512.12297}
}
```

Please also cite the base **F5-TTS** model that this repository builds upon:

```bibtex
@inproceedings{chen-etal-2025-f5,
  title     = {{F5-TTS}: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching},
  author    = {Chen, Yushen and Niu, Zhikang and Ma, Ziyang and Deng, Keqi and Wang, Chunhui and Zhao, Jian and Yu, Kai and Chen, Xie},
  booktitle = {Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  year      = {2025},
  pages     = {6255--6271},
  address   = {Vienna, Austria},
  publisher = {Association for Computational Linguistics},
  doi       = {10.18653/v1/2025.acl-long.313}
}
```

## License & Attribution

- **Code ([`LICENSE`](LICENSE))**: Released under the **MIT License**. This repository is
  derived from [SWivid/F5-TTS](https://github.com/SWivid/F5-TTS) (Copyright © 2024 Yushen
  CHEN, MIT License), whose original copyright and permission notices are preserved in
  [`LICENSE`](LICENSE). F5-TTS-RO extensions are Copyright © 2025 Radu-Gabriel Chivereanu
  and Tiberiu Boroș.
- **Pretrained F5-TTS Base Weights**: The pretrained `SWivid/F5-TTS` checkpoints are
  licensed under **CC-BY-NC** (non-commercial) due to their Emilia training dataset. Full
  checkpoints (`model_*.pt`) contain the frozen base weights and are therefore subject to
  the same CC-BY-NC terms; adapter-only weights (`adapter_*.safetensors`) do not
  redistribute the base weights, though inference still requires the CC-BY-NC base model.
- **Datasets**: The SWARA Speech Corpus (Stan et al., 2017) and Mozilla Common Voice 22.0
  (Ardila et al., 2020) are not redistributed here and remain governed by their respective
  licenses.
