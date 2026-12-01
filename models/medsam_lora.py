"""Kiến trúc MedSAM-LoRA (Nhánh 2 — Tuần 4) tinh chỉnh hiệu quả tham số trên nền tảng MedSAM ViT-B.

Thành phần cốt lõi:
  1. Khởi tạo từ trọng số y khoa tiền huấn luyện `medsam_vit_b.pth` (cùng kiến trúc SAM ViT-B 1024x1024).
  2. Đóng băng toàn bộ `image_encoder` gốc và `prompt_encoder`, tiêm các cặp ma trận hạng thấp LoRA (A, B)
     vào hai thành phần Query (Q) và Value (V) trong toàn bộ 12 tầng `attn.qkv` của `image_encoder`
     thông qua lớp `LoRAQkvLinear` (khởi tạo B = 0 để bước đầu giữ nguyên biểu diễn MedSAM gốc).
  3. Linh hoạt chế độ tinh chỉnh `mask_decoder`:
     - `"full"` (mặc định): mở khóa toàn bộ `mask_decoder` (~4.06M tham số) để tinh chỉnh sắc nét biên khối u
       trên tổ hợp 3 kênh [FLAIR, T1ce, T2] của BraTS2020 (giảm mạnh sai số biên HD95).
     - `"lora"`: gắn LoRA lên `q_proj`, `v_proj` của `TwoWayTransformer` + mở khóa các tầng xuất mask.
     - `"frozen"`: chỉ huấn luyện LoRA ở `image_encoder`.
  4. Hỗ trợ Gradient Checkpointing trên 12 khối Transformer của `image_encoder` giúp huấn luyện ảnh
     1024x1024 mượt mà trên GPU VRAM hạn chế (RTX 4060 8GB / Colab T4 16GB).
  5. Hỗ trợ hợp nhất trọng số `merge_lora()` để suy luận không tốn thêm độ trễ (Zero Inference Latency)
     và lưu/nạp checkpoint gọn nhẹ chỉ chứa tham số khả huấn (~17 MB thay vì 375 MB).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint_fn

from models.sam_wrappers import MODEL_TYPE, _clip_box
from utils.checkpoints import CHECKPOINTS, checkpoint_path, md5sum

__all__ = [
    "LoRAQkvLinear",
    "LoRALinear",
    "MedSAMLoRA",
    "build_medsam_lora",
]


class LoRAQkvLinear(nn.Module):
    """Bọc lớp `qkv = Linear(dim, 3*dim)` của SAM ImageEncoderViT, tiêm LoRA riêng cho Q và V.

    Q được đặt ở lát cắt `[:, :, :dim]`, K ở `[dim:2*dim]` (giữ nguyên), V ở `[2*dim:3*dim]`.
    Công thức cập nhật:
        Q' = Q_0(x) + (alpha / r) * B_q(A_q(drop(x)))
        V' = V_0(x) + (alpha / r) * B_v(A_v(drop(x)))
    """

    def __init__(
        self,
        qkv: nn.Linear,
        r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
    ):
        super().__init__()
        if r <= 0:
            raise ValueError(f"Hạng LoRA r phải > 0, nhận {r}")
        if qkv.out_features != 3 * qkv.in_features:
            raise ValueError(f"Kỳ vọng out_features = 3 * in_features, nhận {qkv.in_features} -> {qkv.out_features}")

        self.qkv = qkv
        self.dim = qkv.in_features
        self.r = int(r)
        self.lora_alpha = int(lora_alpha)
        self.scaling = float(lora_alpha) / float(r)
        self.merged = False

        # Đóng băng trọng số qkv gốc
        for p in self.qkv.parameters():
            p.requires_grad = False

        self.dropout = nn.Dropout(lora_dropout) if lora_dropout > 0.0 else nn.Identity()

        dev = qkv.weight.device
        dt = qkv.weight.dtype
        self.lora_A_q = nn.Linear(self.dim, self.r, bias=False, device=dev, dtype=dt)
        self.lora_B_q = nn.Linear(self.r, self.dim, bias=False, device=dev, dtype=dt)
        self.lora_A_v = nn.Linear(self.dim, self.r, bias=False, device=dev, dtype=dt)
        self.lora_B_v = nn.Linear(self.r, self.dim, bias=False, device=dev, dtype=dt)

        self.reset_lora_parameters()

    def reset_lora_parameters(self):
        nn.init.kaiming_uniform_(self.lora_A_q.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.lora_A_v.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B_q.weight)
        nn.init.zeros_(self.lora_B_v.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv_out = self.qkv(x)
        if self.merged:
            return qkv_out

        d = self.dim
        x_drop = self.dropout(x)
        dq = self.lora_B_q(self.lora_A_q(x_drop)) * self.scaling
        dv = self.lora_B_v(self.lora_A_v(x_drop)) * self.scaling
        # Dùng torch.cat để hoàn toàn an toàn cho autograd (không ghi đè in-place)
        return torch.cat(
            [qkv_out[..., :d] + dq, qkv_out[..., d : 2 * d], qkv_out[..., 2 * d :] + dv],
            dim=-1,
        )

    @torch.no_grad()
    def merge_lora(self):
        """Hợp nhất ma trận (alpha/r) * B @ A vào trọng số gốc của qkv để đạt Zero Inference Latency."""
        if self.merged:
            return
        d = self.dim
        delta_q = (self.lora_B_q.weight @ self.lora_A_q.weight) * self.scaling
        delta_v = (self.lora_B_v.weight @ self.lora_A_v.weight) * self.scaling
        self.qkv.weight[:d].add_(delta_q.to(self.qkv.weight.dtype))
        self.qkv.weight[2 * d :].add_(delta_v.to(self.qkv.weight.dtype))
        self.merged = True

    @torch.no_grad()
    def unmerge_lora(self):
        """Tách lại ma trận LoRA khỏi trọng số gốc nếu cần tiếp tục huấn luyện."""
        if not self.merged:
            return
        d = self.dim
        delta_q = (self.lora_B_q.weight @ self.lora_A_q.weight) * self.scaling
        delta_v = (self.lora_B_v.weight @ self.lora_A_v.weight) * self.scaling
        self.qkv.weight[:d].sub_(delta_q.to(self.qkv.weight.dtype))
        self.qkv.weight[2 * d :].sub_(delta_v.to(self.qkv.weight.dtype))
        self.merged = False


class LoRALinear(nn.Module):
    """Lớp LoRA chuẩn cho các tầng Linear thông thường (ví dụ `q_proj`, `v_proj` trong MaskDecoder)."""

    def __init__(self, base: nn.Linear, r: int = 8, lora_alpha: int = 16, lora_dropout: float = 0.1):
        super().__init__()
        if r <= 0:
            raise ValueError(f"Hạng LoRA r phải > 0, nhận {r}")
        self.base = base
        self.r = int(r)
        self.lora_alpha = int(lora_alpha)
        self.scaling = float(lora_alpha) / float(r)
        self.merged = False

        for p in self.base.parameters():
            p.requires_grad = False

        self.dropout = nn.Dropout(lora_dropout) if lora_dropout > 0.0 else nn.Identity()
        dev = base.weight.device
        dt = base.weight.dtype
        self.lora_A = nn.Linear(base.in_features, self.r, bias=False, device=dev, dtype=dt)
        self.lora_B = nn.Linear(self.r, base.out_features, bias=False, device=dev, dtype=dt)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.merged:
            return out
        return out + self.lora_B(self.lora_A(self.dropout(x))) * self.scaling

    @torch.no_grad()
    def merge_lora(self):
        if self.merged:
            return
        delta = (self.lora_B.weight @ self.lora_A.weight) * self.scaling
        self.base.weight.add_(delta.to(self.base.weight.dtype))
        self.merged = True


def _load_sam_vit_b(
    medsam_ckpt: str | Path | None = None,
    ckpt_dir: str | Path | None = None,
    pretrained: bool = True,
    verify: bool = True,
) -> nn.Module:
    from segment_anything import sam_model_registry

    model = sam_model_registry[MODEL_TYPE](checkpoint=None)
    if not pretrained:
        return model

    path = Path(medsam_ckpt) if medsam_ckpt is not None else checkpoint_path("medsam", ckpt_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"Thiếu checkpoint MedSAM tại {path}. Chạy `python -m utils.checkpoints --only medsam` "
            f"hoặc truyền `--medsam-ckpt`."
        )
    if verify and medsam_ckpt is None and md5sum(path) != CHECKPOINTS["medsam"]["md5"]:
        raise RuntimeError(f"MD5 của {path.name} không khớp bản chuẩn; tải lại bằng utils.checkpoints.")
    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    return model


class MedSAMLoRA(nn.Module):
    """Mô hình MedSAM-LoRA tinh chỉnh hiệu quả tham số cho phân vùng khối u não BraTS2020 (1024x1024).

    Args:
        medsam_ckpt: Đường dẫn tới file `medsam_vit_b.pth`. Nếu `None` và `pretrained=True`, tự tìm ở `checkpoints/`.
        ckpt_dir: Thư mục chứa checkpoint (nếu không truyền `medsam_ckpt`).
        pretrained: `True` nạp trọng số `medsam_vit_b.pth`; `False` dùng khởi tạo ngẫu nhiên (cho unit test).
        verify: Kiểm tra MD5 của `medsam_vit_b.pth`.
        lora_r: Hạng nội tại LoRA (mặc định 8).
        lora_alpha: Hệ số co giãn LoRA (mặc định 16).
        lora_dropout: Tỷ lệ dropout nhánh LoRA (mặc định 0.1).
        decoder_mode: `'full'` (mở khóa toàn bộ Mask Decoder), `'lora'` (gắn LoRA lên Mask Decoder),
                      hoặc `'frozen'` (giữ cố định Mask Decoder).
        grad_checkpoint: Bật `torch.utils.checkpoint` cho 12 tầng `image_encoder.blocks` để tiết kiệm VRAM.
        threshold: Ngưỡng nhị phân hóa xác suất sigmoid (mặc định 0.5).
    """

    name = "MedSAM-LoRA"

    def __init__(
        self,
        medsam_ckpt: str | Path | None = None,
        ckpt_dir: str | Path | None = None,
        pretrained: bool = True,
        verify: bool = True,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.1,
        decoder_mode: str = "full",
        grad_checkpoint: bool = False,
        threshold: float = 0.5,
    ):
        super().__init__()
        if decoder_mode not in ("full", "lora", "frozen"):
            raise ValueError(f"decoder_mode không hợp lệ: {decoder_mode!r}. Chọn 'full', 'lora' hoặc 'frozen'.")

        self.lora_r = int(lora_r)
        self.lora_alpha = int(lora_alpha)
        self.lora_dropout = float(lora_dropout)
        self.decoder_mode = decoder_mode
        self.grad_checkpoint = bool(grad_checkpoint)
        self.threshold = float(threshold)

        self.sam = _load_sam_vit_b(
            medsam_ckpt=medsam_ckpt,
            ckpt_dir=ckpt_dir,
            pretrained=pretrained,
            verify=verify,
        )

        # 1. Đóng băng toàn bộ trọng số gốc của SAM/MedSAM
        for p in self.sam.parameters():
            p.requires_grad = False

        # 2. Tiêm LoRA vào tất cả 12 tầng attn.qkv của image_encoder
        self.encoder_lora_layers: list[LoRAQkvLinear] = []
        for blk in self.sam.image_encoder.blocks:
            wrapped = LoRAQkvLinear(
                blk.attn.qkv,
                r=self.lora_r,
                lora_alpha=self.lora_alpha,
                lora_dropout=self.lora_dropout,
            )
            blk.attn.qkv = wrapped
            self.encoder_lora_layers.append(wrapped)

        # 3. Cấu hình Mask Decoder
        self.decoder_lora_layers: list[LoRALinear] = []
        if self.decoder_mode == "full":
            for p in self.sam.mask_decoder.parameters():
                p.requires_grad = True
        elif self.decoder_mode == "lora":
            self._inject_decoder_lora()

    def _inject_decoder_lora(self):
        """Gắn LoRA lên `q_proj`, `v_proj` trong `mask_decoder.transformer` và mở khóa đầu ra mask."""
        dec = self.sam.mask_decoder
        for name, mod in list(dec.transformer.named_modules()):
            for attr in ("q_proj", "v_proj"):
                child = getattr(mod, attr, None)
                if isinstance(child, nn.Linear):
                    lora_mod = LoRALinear(
                        child,
                        r=self.lora_r,
                        lora_alpha=self.lora_alpha,
                        lora_dropout=self.lora_dropout,
                    )
                    setattr(mod, attr, lora_mod)
                    self.decoder_lora_layers.append(lora_mod)
        # Mở khóa các thành phần xuất mask kích thước 256x256
        for sub in (dec.output_upscaling, dec.output_hypernetworks_mlps, dec.iou_prediction_head):
            for p in sub.parameters():
                p.requires_grad = True
        dec.iou_token.weight.requires_grad = True
        dec.mask_tokens.weight.requires_grad = True

    @staticmethod
    def preprocess_batch(images: torch.Tensor) -> torch.Tensor:
        """Chuẩn hóa min-max theo từng ảnh về [0, 1] cho tensor (B, 3, H, W), khớp MedSamBoxSegmenter."""
        x = images.float()
        b = x.shape[0]
        flat = x.view(b, -1)
        mn = flat.min(dim=1).values.view(b, 1, 1, 1)
        mx = flat.max(dim=1).values.view(b, 1, 1, 1)
        denom = (mx - mn).clamp(min=1e-8)
        return (x - mn) / denom

    @staticmethod
    def preprocess_rgb_uint8(image_rgb: np.ndarray) -> torch.Tensor:
        """Tiền xử lý 1 ảnh RGB uint8 (H, W, 3) -> tensor (1, 3, 1024, 1024) chuẩn hóa [0, 1]."""
        img = cv2.resize(image_rgb, (1024, 1024), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        img = (img - img.min()) / np.clip(img.max() - img.min(), a_min=1e-8, a_max=None)
        return torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)

    def encode_images(self, images_1024: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        """Chạy `image_encoder` với tùy chọn Gradient Checkpointing để tiết kiệm VRAM."""
        x = self.preprocess_batch(images_1024) if normalize else images_1024
        enc = self.sam.image_encoder
        if not (self.grad_checkpoint and self.training):
            return enc(x)

        x = enc.patch_embed(x)
        if enc.pos_embed is not None:
            x = x + enc.pos_embed
        if not x.requires_grad:
            x = x.detach().requires_grad_(True)
        for blk in enc.blocks:
            x = grad_checkpoint_fn(blk, x, use_reentrant=False)
        x = enc.neck(x.permute(0, 3, 1, 2))
        return x

    def forward(
        self,
        images_1024: torch.Tensor,
        boxes_1024: torch.Tensor,
        points: tuple[torch.Tensor, torch.Tensor] | None = None,
        normalize: bool = True,
        out_size: tuple[int, int] | None = (1024, 1024),
    ) -> dict[str, torch.Tensor]:
        """Lan truyền xuôi cho cả batch (hỗ trợ B >= 1 bằng cách vòng lặp an toàn qua mask_decoder).

        Args:
            images_1024: (B, 3, 1024, 1024)
            boxes_1024: (B, 4) hoặc (B, 1, 4) tọa độ hộp trong hệ 1024x1024
            points: tùy chọn `(coords (B, K, 2), labels (B, K))` nếu dùng Hybrid Prompt
            normalize: True để chuẩn hóa min-max theo từng ảnh
            out_size: kích thước nội suy cho `logits` (mặc định 1024x1024); `None` để giữ 256x256
        """
        image_embeddings = self.encode_images(images_1024, normalize=normalize)

        if boxes_1024.ndim == 2:
            boxes_1024 = boxes_1024[:, None, :]

        bsz = images_1024.shape[0]
        dense_pe = self.sam.prompt_encoder.get_dense_pe()
        logits_256_list = []
        iou_list = []

        for i in range(bsz):
            pts_i = (points[0][i : i + 1], points[1][i : i + 1]) if points is not None else None
            box_i = boxes_1024[i : i + 1]
            with torch.no_grad():
                sparse_i, dense_i = self.sam.prompt_encoder(points=pts_i, boxes=box_i, masks=None)
            lg_i, iou_i = self.sam.mask_decoder(
                image_embeddings=image_embeddings[i : i + 1],
                image_pe=dense_pe,
                sparse_prompt_embeddings=sparse_i,
                dense_prompt_embeddings=dense_i,
                multimask_output=False,
            )
            logits_256_list.append(lg_i)
            iou_list.append(iou_i)

        logits_256 = torch.cat(logits_256_list, dim=0)
        iou_pred = torch.cat(iou_list, dim=0)
        logits = (
            F.interpolate(logits_256, size=out_size, mode="bilinear", align_corners=False)
            if out_size is not None and out_size != tuple(logits_256.shape[-2:])
            else logits_256
        )
        return {
            "logits": logits,
            "logits_256": logits_256,
            "iou_pred": iou_pred,
        }

    @torch.no_grad()
    def segment(
        self,
        image_rgb: np.ndarray,
        box_xyxy,
        point_coords: np.ndarray | None = None,
        point_labels: np.ndarray | None = None,
        use_points: bool = False,
    ) -> np.ndarray:
        """Giao diện suy luận tương thích 100% với `MedSamBoxSegmenter.segment()`."""
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device

        h, w = image_rgb.shape[:2]
        x = self.preprocess_rgb_uint8(image_rgb).to(device)
        b = _clip_box(box_xyxy, h, w)
        box_1024 = (b / np.array([w, h, w, h], dtype=np.float32) * 1024.0)[None, None, :]
        box_t = torch.as_tensor(box_1024, dtype=torch.float32, device=device)

        pts = None
        if use_points and point_coords is not None and point_labels is not None:
            pts_np = np.asarray(point_coords, dtype=np.float32).reshape(-1, 2)
            pts_1024 = pts_np / np.array([w, h], dtype=np.float32) * 1024.0
            coords_t = torch.as_tensor(pts_1024[None, :, :], dtype=torch.float32, device=device)
            labels_t = torch.as_tensor(np.asarray(point_labels, dtype=np.int64).reshape(1, -1), device=device)
            pts = (coords_t, labels_t)

        out = self.forward(x, box_t, points=pts, normalize=False, out_size=(h, w))
        mask = (torch.sigmoid(out["logits"]).squeeze().cpu().numpy() > self.threshold)
        if was_training:
            self.train()
        return mask

    def merge_lora(self):
        """Hợp nhất toàn bộ LoRA adapters vào trọng số gốc để suy luận không độ trễ."""
        for layer in self.encoder_lora_layers:
            layer.merge_lora()
        for layer in self.decoder_lora_layers:
            layer.merge_lora()

    def param_groups(
        self,
        lr_lora: float = 1e-4,
        lr_decoder: float = 1e-4,
        weight_decay: float = 0.01,
    ) -> list[dict]:
        """Tạo nhóm tham số phân biệt LoRA Encoder và Mask Decoder cho AdamW."""
        enc_lora_ids = {id(p) for layer in self.encoder_lora_layers for p in layer.parameters() if p.requires_grad}
        enc_params = [p for p in self.parameters() if p.requires_grad and id(p) in enc_lora_ids]
        dec_params = [p for p in self.parameters() if p.requires_grad and id(p) not in enc_lora_ids]
        groups = []
        if enc_params:
            groups.append({"params": enc_params, "lr": lr_lora, "weight_decay": weight_decay})
        if dec_params:
            groups.append({"params": dec_params, "lr": lr_decoder, "weight_decay": weight_decay})
        return groups

    def parameter_summary(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        enc_lora = sum(
            p.numel()
            for layer in self.encoder_lora_layers
            for p in layer.parameters()
            if p.requires_grad
        )
        dec_trainable = trainable - enc_lora
        return {
            "lora_r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "decoder_mode": self.decoder_mode,
            "total_params": int(total),
            "trainable_params": int(trainable),
            "trainable_pct": round(100.0 * trainable / max(total, 1), 4),
            "encoder_lora_params": int(enc_lora),
            "decoder_trainable_params": int(dec_trainable),
            "num_encoder_lora_blocks": len(self.encoder_lora_layers),
        }

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if self._is_trainable_key(k)}

    def _is_trainable_key(self, key: str) -> bool:
        if "lora_" in key:
            return True
        if self.decoder_mode == "full" and key.startswith("sam.mask_decoder."):
            return True
        if self.decoder_mode == "lora" and key.startswith("sam.mask_decoder.") and any(
            sub in key
            for sub in ("output_upscaling", "output_hypernetworks_mlps", "iou_prediction_head", "iou_token", "mask_tokens")
        ):
            return True
        return False

    def save_checkpoint(self, path: str | Path, extra: dict | None = None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": {
                "lora_r": self.lora_r,
                "lora_alpha": self.lora_alpha,
                "lora_dropout": self.lora_dropout,
                "decoder_mode": self.decoder_mode,
                "threshold": self.threshold,
            },
            "summary": self.parameter_summary(),
            "state_dict": self.trainable_state_dict(),
        }
        if extra:
            payload["extra"] = extra
        torch.save(payload, path)

    def load_checkpoint(self, path: str | Path, map_location: str | torch.device = "cpu") -> dict:
        ckpt = torch.load(Path(path), map_location=map_location, weights_only=False)
        state = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
        missing, unexpected = self.load_state_dict(state, strict=False)
        bad_missing = [k for k in missing if self._is_trainable_key(k)]
        if bad_missing or unexpected:
            raise RuntimeError(f"Checkpoint không khớp: bad_missing={bad_missing}, unexpected={unexpected}")
        return ckpt


def build_medsam_lora(**kwargs) -> MedSAMLoRA:
    return MedSAMLoRA(**kwargs)
