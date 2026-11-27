from __future__ import annotations

import gc
import os

import torch
from safetensors.torch import load_file, save_file

from f5_tts.model.trainer import Trainer as BaseTrainer
from f5_tts.model.utils import exists


class LanguageAdapterTrainer(BaseTrainer):
    """Thin `Trainer` subclass for input-level language adapter finetuning (arXiv:2512.12297).

    Extends upstream `Trainer` with:
    - freezing the entire base F5-TTS backbone so only `transformer.language_module` is trained,
    - non-strict loading of a frozen pretrained F5-TTS backbone before resuming adapter weights,
    - in-place initialization of `language_module.text_embed` from the pretrained embedding on
      fresh runs (`update == 0`), keeping the parameter registered with `self.optimizer`,
    - lightweight adapter-only `.safetensors` exports alongside standard resumable `.pt` checkpoints.
    """

    def __init__(self, model, *args, **kwargs):
        if hasattr(model.transformer, "freeze_backbone"):
            for p in model.parameters():
                p.requires_grad = False
            model.transformer.freeze_backbone()
        super().__init__(model, *args, **kwargs)
        if self.is_main:
            unwrapped = self.accelerator.unwrap_model(self.model)
            trainable = sum(p.numel() for p in unwrapped.parameters() if p.requires_grad)
            total = sum(p.numel() for p in unwrapped.parameters())
            trainable_modules = sorted(
                {".".join(name.split(".")[:2]) for name, p in unwrapped.named_parameters() if p.requires_grad}
            )
            print(
                f"[LanguageAdapterTrainer] Trainable modules: {trainable_modules} | "
                f"trainable params: {trainable:,} / {total:,} ({100.0 * trainable / total:.2f}%) — "
                "base F5-TTS backbone frozen."
            )

    def save_checkpoint(self, update, last=False):
        super().save_checkpoint(update, last=last)
        if not self.is_main:
            return

        unwrapped = self.accelerator.unwrap_model(self.model)
        if not hasattr(unwrapped.transformer, "language_module"):
            return

        ema_sd = self.ema_model.state_dict()
        adapter_sd = {
            k.replace("ema_model.", ""): v.detach().cpu().contiguous()
            for k, v in ema_sd.items()
            if k.startswith("ema_model.transformer.language_module.")
        }
        if not adapter_sd:
            return

        os.makedirs(self.checkpoint_path, exist_ok=True)
        if last:
            save_file(adapter_sd, f"{self.checkpoint_path}/adapter_last.safetensors")
        elif self.keep_last_n_checkpoints != 0:
            save_file(adapter_sd, f"{self.checkpoint_path}/adapter_{update}.safetensors")
            if self.keep_last_n_checkpoints > 0:
                adapters = [
                    f
                    for f in os.listdir(self.checkpoint_path)
                    if f.startswith("adapter_") and f.endswith(".safetensors") and f != "adapter_last.safetensors"
                ]
                adapters.sort(key=lambda x: int(x.split("_")[1].split(".")[0]))
                while len(adapters) > self.keep_last_n_checkpoints:
                    os.remove(os.path.join(self.checkpoint_path, adapters.pop(0)))

    def load_checkpoint(self):
        if (
            not exists(self.checkpoint_path)
            or not os.path.exists(self.checkpoint_path)
            or not any(filename.endswith((".pt", ".safetensors")) for filename in os.listdir(self.checkpoint_path))
        ):
            self._init_adapter_from_base()
            return 0

        self.accelerator.wait_for_everyone()
        all_checkpoints = [
            f
            for f in os.listdir(self.checkpoint_path)
            if (f.startswith("model_") or f.startswith("pretrained_")) and f.endswith((".pt", ".safetensors"))
        ]

        # 1. Load pretrained base backbone weights (non-strict: base ckpt has no language_module.*)
        pretrained_files = [f for f in all_checkpoints if f.startswith("pretrained_")]
        if not pretrained_files:
            print("F5-TTS WARNING: No pretrained model found. Backbone starts from scratch.")
        else:
            pretrained_ckpt = pretrained_files[0]
            print(f"Loading pretrained model from {pretrained_ckpt}")
            ckpt_path = f"{self.checkpoint_path}/{pretrained_ckpt}"
            if pretrained_ckpt.endswith(".safetensors"):
                checkpoint = {"ema_model_state_dict": load_file(ckpt_path, device="cpu")}
            else:
                checkpoint = torch.load(ckpt_path, weights_only=True, map_location="cpu")

            ema_sd = checkpoint["ema_model_state_dict"]
            for key in ["ema_model.mel_spec.mel_stft.mel_scale.fb", "ema_model.mel_spec.mel_stft.spectrogram.window"]:
                ema_sd.pop(key, None)

            if self.is_main:
                self.ema_model.load_state_dict(ema_sd, strict=False)

            model_sd = {
                k.replace("ema_model.", ""): v for k, v in ema_sd.items() if k not in ["initted", "update", "step"]
            }
            self.accelerator.unwrap_model(self.model).load_state_dict(model_sd, strict=False)
            del checkpoint
            gc.collect()

        # 2. Resume training checkpoint if present
        latest_checkpoint = None
        if "model_last.pt" in all_checkpoints:
            latest_checkpoint = "model_last.pt"
        else:
            training_checkpoints = [f for f in all_checkpoints if f.startswith("model_") and f != "model_last.pt"]
            if training_checkpoints:
                latest_checkpoint = sorted(training_checkpoints, key=lambda x: int("".join(filter(str.isdigit, x))))[-1]

        update = 0
        if latest_checkpoint is not None:
            print(f"Resuming model training from {latest_checkpoint}")
            checkpoint = torch.load(
                f"{self.checkpoint_path}/{latest_checkpoint}", weights_only=True, map_location="cpu"
            )
            model_sd = checkpoint["model_state_dict"]
            for key in ["mel_spec.mel_stft.mel_scale.fb", "mel_spec.mel_stft.spectrogram.window"]:
                model_sd.pop(key, None)

            load_result = self.accelerator.unwrap_model(self.model).load_state_dict(model_sd, strict=False)
            if load_result.missing_keys:
                print("Resume: missing keys ->", load_result.missing_keys)
            if load_result.unexpected_keys:
                print("Resume: ignoring unexpected keys ->", load_result.unexpected_keys)

            if self.is_main and "ema_model_state_dict" in checkpoint:
                ema_sd = checkpoint["ema_model_state_dict"]
                for key in [
                    "ema_model.mel_spec.mel_stft.mel_scale.fb",
                    "ema_model.mel_spec.mel_stft.spectrogram.window",
                ]:
                    ema_sd.pop(key, None)
                self.ema_model.load_state_dict(ema_sd, strict=False)

            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            if self.scheduler:
                self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            update = checkpoint["update"]
            del checkpoint
            gc.collect()

        # 3. Initialize adapter embeddings in-place from frozen base embeddings on fresh runs only
        if update == 0:
            self._init_adapter_from_base()

        return update

    def _init_adapter_from_base(self):
        unwrapped = self.accelerator.unwrap_model(self.model)
        if hasattr(unwrapped.transformer, "init_adapter_embeddings"):
            unwrapped.transformer.init_adapter_embeddings()
            if self.is_main:
                self.ema_model.ema_model.transformer.init_adapter_embeddings()


# Backward-compatible alias
Trainer = LanguageAdapterTrainer
