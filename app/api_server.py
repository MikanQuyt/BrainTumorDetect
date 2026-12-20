"""FastAPI REST Server for BrainTumorDetect MRI Studio (Next.js Frontend + Real PyTorch Pipeline).

Pure-Python backend wrapper exposing `StudioBackendAdapter` (`app/ui_adapter.py`) and
`AutoInferenceService` (`app/inference_service.py`) over clean REST endpoints:
  * GET  /api/health
  * GET  /api/presets
  * GET  /api/models/status?preset=...
  * GET  /api/samples/{sample_id}/image
  * POST /api/inspect
  * POST /api/analyze

Launch example (Windows PowerShell):
    $env:NO_ALBUMENTATIONS_UPDATE='1'
    .\\venv\\Scripts\\python.exe -m app.api_server --host 127.0.0.1 --port 8000 --device cpu --local-files-only
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import asdict
import hashlib
import io
import os
from pathlib import Path
import tempfile
from typing import Any, Sequence

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
import numpy as np
from PIL import Image
import torch
import uvicorn

from app.ui_adapter import StudioBackendAdapter
from app.ui_contracts import (
    APP_TITLE,
    APP_VERSION,
    DEFAULT_CLINICAL_DISCLAIMER,
    DEFAULT_PRESET_NAME,
    PRESET_ORDER,
    UIModelStatus,
    parse_optional_pixel_spacing,
)

__all__ = ["build_arg_parser", "create_app", "main"]

_REPO_ROOT = Path(__file__).resolve().parent.parent
_MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB hard upload ceiling

_STATUS_CODE_MAP: dict[str, int] = {
    "NO_FILE": 400,
    "INVALID_INPUT": 400,
    "UNSUPPORTED_FORMAT": 400,
    "CORRUPT_IMAGE": 400,
    "IMAGE_TOO_LARGE": 400,
    "NON_FINITE_IMAGE": 400,
    "INVALID_CHANNELS": 400,
    "INVALID_SPACING": 400,
    "INVALID_PRESET": 400,
    "INVALID_SAMPLE": 404,
    "FILE_NOT_FOUND": 404,
    "SAMPLE_UNAVAILABLE": 404,
    "INFERENCE_ERROR": 500,
    "POSTPROCESS_ERROR": 500,
}


def _encode_rgb_png_b64(rgb: np.ndarray | None) -> str | None:
    if rgb is None:
        return None
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG", compress_level=3)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_gray_png_b64(arr_u8: np.ndarray | None) -> str | None:
    if arr_u8 is None:
        return None
    arr = np.ascontiguousarray(arr_u8, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG", compress_level=3)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _encode_mask_png_b64(mask: np.ndarray | None) -> str | None:
    if mask is None:
        return None
    m = (np.asarray(mask) > 0).astype(np.uint8) * 255
    return _encode_gray_png_b64(m)


def _encode_heatmap_png_b64(heatmap: np.ndarray | None) -> str | None:
    if heatmap is None:
        return None
    hm = np.asarray(heatmap, dtype=np.float32)
    if hm.ndim != 2 or hm.size == 0 or not np.isfinite(hm).any():
        return None
    hm_u8 = np.clip(np.rint(np.nan_to_num(hm, nan=0.0, posinf=1.0, neginf=0.0) * 255.0), 0, 255).astype(np.uint8)
    return _encode_gray_png_b64(hm_u8)


def _make_sample_id(preset_key: str, idx: int, rel_or_abs_path: str) -> str:
    digest = hashlib.sha1(rel_or_abs_path.encode("utf-8", errors="ignore")).hexdigest()[:6]
    return f"{preset_key}_{idx + 1}_{digest}"


def _serialize_model_status(status: UIModelStatus) -> dict[str, Any]:
    return {
        "preset_name": status.preset_name,
        "display_name": status.display_name,
        "state": status.state,
        "device": status.device,
        "medsam_weight_source": status.medsam_weight_source,
        "num_classes": status.num_classes,
        "class_names": list(status.class_names),
        "prompt_mode": status.prompt_mode,
        "preprocess_mode": status.preprocess_mode,
        "default_pixel_spacing_mm": (
            list(status.default_pixel_spacing_mm) if status.default_pixel_spacing_mm is not None else None
        ),
        "vit_ckpt_exists": bool(status.vit_ckpt_exists),
        "medsam_base_ckpt_exists": bool(status.medsam_base_ckpt_exists),
        "medsam_lora_ckpt_exists": bool(status.medsam_lora_ckpt_exists),
        "is_loaded_in_memory": bool(status.is_loaded_in_memory),
        "cache_size": int(status.cache_size),
        "cache_hits": int(status.cache_hits),
        "cache_misses": int(status.cache_misses),
        "message": status.message,
    }


def _safe_suffix(filename: str | None) -> str:
    name = (filename or "upload.bin").replace("\\", "/").split("/")[-1]
    return Path(name).suffix.lower()


def _safe_display_filename(filename: str | None) -> str:
    cleaned = (filename or "upload.png").replace("\\", "/").split("/")[-1].strip()
    return cleaned or "upload.png"


def _error_response(code: str, message: str, warnings: Sequence[str] = ()) -> JSONResponse:
    http_status = _STATUS_CODE_MAP.get(code, 400)
    return JSONResponse(
        status_code=http_status,
        content={
            "ok": False,
            "error_code": code,
            "error_message": message,
            "warnings": list(warnings),
        },
    )


async def _write_upload_to_temp(upload: UploadFile) -> tuple[Path, str]:
    display_name = _safe_display_filename(upload.filename)
    suffix = _safe_suffix(display_name)
    data = await upload.read()
    if len(data) > _MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail={
                "ok": False,
                "error_code": "IMAGE_TOO_LARGE",
                "error_message": f"Tệp tải lên vượt quá giới hạn {_MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
            },
        )
    fd, tmp_str = tempfile.mkstemp(prefix="btd_mri_", suffix=suffix or ".bin")
    tmp_path = Path(tmp_str)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return tmp_path, display_name


def create_app(
    adapter: StudioBackendAdapter | None = None,
    *,
    repo_root: str | Path = _REPO_ROOT,
    device: str | None = None,
    local_files_only: bool = True,
    default_preset: str = DEFAULT_PRESET_NAME,
    cors_origins: Sequence[str] = ("http://127.0.0.1:3000", "http://localhost:3000"),
) -> FastAPI:
    """Create the FastAPI application wired to `StudioBackendAdapter`."""
    resolved_root = Path(repo_root).resolve()
    active_adapter = (
        adapter
        if adapter is not None
        else StudioBackendAdapter(
            root=resolved_root,
            device=device,
            local_files_only=bool(local_files_only),
        )
    )

    # Build strict server-side sample allowlist (never accept arbitrary filesystem paths from clients!)
    raw_presets = active_adapter.list_presets()
    sample_allowlist: dict[str, dict[str, Any]] = {}
    presets_public: list[dict[str, Any]] = []

    for entry in raw_presets:
        key = str(entry.get("key") or DEFAULT_PRESET_NAME)
        public_samples: list[dict[str, Any]] = []
        for idx, s in enumerate(entry.get("samples") or []):
            raw_path = str(s.get("path") or "").strip()
            if not raw_path:
                continue
            p = Path(raw_path)
            resolved = p if p.is_absolute() else (resolved_root / p)
            if not resolved.is_file():
                continue
            sid = _make_sample_id(key, idx, str(resolved))
            sp = s.get("pixel_spacing_mm")
            sp_list = [float(sp[0]), float(sp[1])] if isinstance(sp, (list, tuple)) and len(sp) == 2 else None
            meta = {
                "id": sid,
                "label": str(s.get("label") or resolved.name),
                "filename": resolved.name,
                "preset": str(s.get("preset") or key),
                "expected_class": str(s.get("expected_class") or ""),
                "pixel_spacing_mm": sp_list,
                "image_url": f"/api/samples/{sid}/image",
            }
            sample_allowlist[sid] = {**meta, "abs_path": str(resolved)}
            public_samples.append(meta)

        st = active_adapter.get_model_status(key)
        presets_public.append(
            {
                "key": key,
                "label": str(entry.get("label") or key),
                "description": str(entry.get("description") or ""),
                "num_classes": int(entry.get("num_classes") or len(st.class_names) or 4),
                "class_names": list(entry.get("class_names") or st.class_names),
                "default_preprocess_mode": str(entry.get("default_preprocess_mode") or st.preprocess_mode),
                "default_pixel_spacing_mm": (
                    list(entry["default_pixel_spacing_mm"])
                    if isinstance(entry.get("default_pixel_spacing_mm"), (list, tuple))
                    and len(entry["default_pixel_spacing_mm"]) == 2
                    else None
                ),
                "medsam_weight_source": str(entry.get("medsam_weight_source") or st.medsam_weight_source),
                "available": bool(entry.get("available", True)),
                "status": _serialize_model_status(st),
                "samples": public_samples,
            }
        )

    app = FastAPI(
        title=APP_TITLE,
        version=APP_VERSION,
        description="Real PyTorch ViT-LoRA + MedSAM-LoRA inference API for BrainTumorDetect Next.js Studio.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    # Expose adapter for testing / introspection
    app.state.adapter = active_adapter
    app.state.sample_allowlist = sample_allowlist

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        default_status = active_adapter.get_model_status(default_preset)
        return {
            "ok": True,
            "app_title": APP_TITLE,
            "version": APP_VERSION,
            "default_preset": default_preset,
            "device": default_status.device,
            "cuda_available": bool(torch.cuda.is_available()),
            "local_files_only": bool(local_files_only),
            "disclaimer": DEFAULT_CLINICAL_DISCLAIMER,
        }

    @app.get("/api/presets")
    def get_presets() -> dict[str, Any]:
        refreshed = []
        for item in presets_public:
            st = active_adapter.get_model_status(item["key"])
            refreshed.append({**item, "status": _serialize_model_status(st)})
        return {
            "ok": True,
            "default_preset": default_preset,
            "presets": refreshed,
            "samples": [
                {k: v for k, v in meta.items() if k != "abs_path"}
                for meta in sample_allowlist.values()
            ],
            "disclaimer": DEFAULT_CLINICAL_DISCLAIMER,
        }

    @app.get("/api/models/status")
    def get_model_status(preset: str = Query(default=default_preset)) -> dict[str, Any]:
        st = active_adapter.get_model_status(preset)
        return {
            "ok": st.state != "error",
            "status": _serialize_model_status(st),
        }

    @app.get("/api/samples/{sample_id}/image")
    def get_sample_image(sample_id: str) -> FileResponse:
        entry = sample_allowlist.get(sample_id)
        if entry is None:
            raise HTTPException(
                status_code=404,
                detail={"ok": False, "error_code": "INVALID_SAMPLE", "error_message": "Mẫu MRI không tồn tại."},
            )
        img_path = Path(entry["abs_path"])
        if not img_path.is_file():
            raise HTTPException(
                status_code=404,
                detail={"ok": False, "error_code": "SAMPLE_UNAVAILABLE", "error_message": "Không tìm thấy tệp mẫu trên đĩa."},
            )
        return FileResponse(str(img_path))

    @app.post("/api/inspect")
    async def inspect_upload(file: UploadFile = File(...)) -> JSONResponse:
        tmp_path: Path | None = None
        try:
            tmp_path, display_name = await _write_upload_to_temp(file)
            val = active_adapter.inspect_uploaded_file(str(tmp_path))
            if not val.ok:
                return _error_response(
                    val.error_code or "INVALID_INPUT",
                    val.error_message or "Tệp đầu vào không hợp lệ.",
                    warnings=val.warnings,
                )
            return JSONResponse(
                status_code=200,
                content={
                    "ok": True,
                    "filename": display_name,
                    "width": int(val.width),
                    "height": int(val.height),
                    "channels": int(val.channels),
                    "dtype": str(val.dtype_str),
                    "file_size_bytes": int(val.file_size_bytes),
                    "dimensions_label": val.dimensions_label,
                    "warnings": list(val.warnings),
                    "preview_png_b64": _encode_rgb_png_b64(val.preview_rgb),
                },
            )
        except HTTPException as exc:
            return JSONResponse(status_code=exc.status_code, content=exc.detail)
        except Exception as exc:
            return _error_response("INVALID_INPUT", f"Không thể kiểm tra tệp tải lên: {exc}")
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    @app.post("/api/analyze")
    async def analyze(
        file: UploadFile | None = File(default=None),
        sample_id: str | None = Form(default=None),
        preset: str = Form(default=default_preset),
        dy_mm: str | None = Form(default=None),
        dx_mm: str | None = Form(default=None),
        include_heatmap: bool = Form(default=True),
    ) -> JSONResponse:
        # 1. Validate pixel spacing
        spacing, spacing_err = parse_optional_pixel_spacing(dy_mm, dx_mm)
        if spacing_err is not None:
            return _error_response("INVALID_SPACING", spacing_err)

        tmp_path: Path | None = None
        display_name = ""
        target_path: str | None = None

        try:
            if file is not None and (file.filename or ""):
                tmp_path, display_name = await _write_upload_to_temp(file)
                target_path = str(tmp_path)
            elif sample_id:
                entry = sample_allowlist.get(sample_id.strip())
                if entry is None:
                    return _error_response("INVALID_SAMPLE", f"Không tìm thấy mẫu MRI: {sample_id}")
                target_path = entry["abs_path"]
                display_name = entry["filename"]
            else:
                return _error_response("NO_FILE", "Vui lòng tải lên tệp ảnh MRI hoặc chọn một mẫu kiểm thử.")

            payload, state = active_adapter.analyze_mri(
                target_path,
                preset_name=preset,
                pixel_spacing_mm=spacing,
                include_heatmap=bool(include_heatmap),
            )

            if not payload.ok or state is None:
                code = payload.error_code or "INFERENCE_ERROR"
                msg = payload.error_message or "Không thể hoàn tất phân tích."
                return _error_response(code, msg, warnings=payload.warnings)

            h, w = int(payload.orig_shape[0]), int(payload.orig_shape[1])
            original_b64 = _encode_rgb_png_b64(payload.panel1_rgb)
            overlay_b64 = _encode_rgb_png_b64(payload.panel2_rgb)
            mask_b64 = _encode_mask_png_b64(state.mask_orig)
            heatmap_b64 = _encode_heatmap_png_b64(state.heatmap_orig) if include_heatmap else None

            return JSONResponse(
                status_code=200,
                content={
                    "ok": True,
                    "filename": display_name or payload.filename,
                    "orig_shape": [h, w],
                    "dimensions_label": payload.dimensions_label or f"{w} × {h} px",
                    "has_tumor": bool(payload.has_tumor),
                    "early_exit": bool(payload.early_exit),
                    "pred_class": int(payload.pred_class),
                    "pred_label": str(payload.pred_label),
                    "tumor_prob": float(payload.tumor_prob),
                    "confidence_prob": float(payload.confidence_prob),
                    "class_probs": {str(k): float(v) for k, v in payload.class_probs.items()},
                    "num_classes": int(payload.num_classes),
                    "probability_note": payload.probability_note,
                    "mask_is_empty": bool(payload.mask_is_empty),
                    "heatmap_available": heatmap_b64 is not None,
                    "area_px": int(payload.area_px),
                    "slice_area_pct": float(payload.slice_area_pct),
                    "area_mm2": float(payload.area_mm2) if payload.area_mm2 is not None else None,
                    "pixel_spacing_mm": (
                        list(payload.pixel_spacing_mm) if payload.pixel_spacing_mm is not None else None
                    ),
                    "is_calibrated": bool(payload.is_calibrated),
                    "area_display_text": payload.area_display_text,
                    "calibration_note": payload.calibration_note,
                    "overlay_status_note": payload.overlay_status_note,
                    "box_orig_clipped": (
                        list(payload.box_orig_clipped) if payload.box_orig_clipped is not None else None
                    ),
                    "preset_name": payload.preset_name,
                    "medsam_weight_source": payload.medsam_weight_source,
                    "prompt_mode_used": payload.prompt_mode_used,
                    "preprocess_mode_used": payload.preprocess_mode_used,
                    "latency_ms": float(payload.latency_ms),
                    "timings_ms": {str(k): float(v) for k, v in payload.timings_ms.items()},
                    "cache_hit": bool(payload.cache_hit),
                    "fp16_active": bool(payload.fp16_active),
                    "status_message": payload.status_message,
                    "warnings": list(payload.warnings),
                    "disclaimer": payload.disclaimer,
                    "model_status": _serialize_model_status(payload.model_status) if payload.model_status else None,
                    "original_png_b64": original_b64,
                    "overlay_png_b64": overlay_b64,
                    "mask_png_b64": mask_b64,
                    "heatmap_png_b64": heatmap_b64,
                },
            )
        except HTTPException as exc:
            return JSONResponse(status_code=exc.status_code, content=exc.detail)
        except Exception as exc:
            return _error_response("INFERENCE_ERROR", f"Lỗi suy luận máy chủ ({type(exc).__name__}): {exc}")
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

    return app


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.api_server",
        description="Launch BrainTumorDetect FastAPI inference server for Next.js MRI Studio.",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--preset", type=str, default=DEFAULT_PRESET_NAME, choices=list(PRESET_ORDER))
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--local-files-only",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--preload", action="store_true", default=False)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    adapter = StudioBackendAdapter(
        root=_REPO_ROOT,
        device=args.device,
        local_files_only=bool(args.local_files_only),
    )
    if args.preload:
        adapter.get_service(args.preset)
    app = create_app(
        adapter=adapter,
        repo_root=_REPO_ROOT,
        device=args.device,
        local_files_only=bool(args.local_files_only),
        default_preset=args.preset,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
