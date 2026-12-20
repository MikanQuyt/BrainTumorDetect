"""Tiện ích dùng chung cho các script huấn luyện, đánh giá và suy luận trong `engine/`."""

from __future__ import annotations

import json
import math
import os
import random
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch


def seed_everything(seed: int = 42) -> None:
    """Thiết lập seed đồng bộ cho Python, NumPy và PyTorch (CPU + CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_worker_init_fn(base_seed: int):
    """Tạo `worker_init_fn` đảm bảo mỗi DataLoader worker có chuỗi ngẫu nhiên tách biệt."""
    def _init_worker(worker_id: int) -> None:
        s = (int(base_seed) + int(worker_id) * 10007) % (2**32)
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
    return _init_worker


def validate_device(device: str) -> str:
    """Kiểm tra tính hợp lệ của thiết bị chạy; tránh lỗi runtime muộn khi yêu cầu CUDA trên máy chỉ có CPU."""
    dev = str(device).strip()
    if dev.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"Đã yêu cầu thiết bị '{dev}' nhưng CUDA không khả dụng trên máy hiện tại. "
                "Hãy truyền `--device cpu` hoặc bật GPU."
            )
        if ":" in dev:
            idx = int(dev.split(":", 1)[1])
            n_dev = torch.cuda.device_count()
            if idx < 0 or idx >= n_dev:
                raise ValueError(f"Chỉ số GPU không hợp lệ: '{dev}' (hiện có {n_dev} GPU).")
    return dev


def clean_json(obj: Any) -> Any:
    """Chuyển đổi đệ quy NumPy/Tensor/NaN/Inf thành kiểu JSON chuẩn RFC-8259 (`allow_nan=False`)."""
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return clean_json(obj.tolist())
    if isinstance(obj, np.generic):
        return clean_json(obj.item())
    if isinstance(obj, torch.Tensor):
        if obj.ndim == 0:
            return clean_json(obj.item())
        return clean_json(obj.detach().cpu().tolist())
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    return obj


_ATOMIC_REPLACE_LOCK = threading.RLock()


def _unique_tmp_path(dst: Path) -> Path:
    """Tạo đường dẫn tệp tạm duy nhất theo PID + Thread ID để an toàn khi ghi đồng thời."""
    return dst.with_name(f"{dst.name}.{os.getpid()}.{threading.get_ident()}.tmp")


def _replace_atomic_safe(tmp: Path, dst: Path, retries: int = 8) -> None:
    """Thay thế nguyên tử an toàn đa luồng trên Windows (tránh WinError 5 khi nhiều luồng đổi tên cùng đích)."""
    with _ATOMIC_REPLACE_LOCK:
        for attempt in range(retries):
            try:
                os.replace(tmp, dst)
                return
            except PermissionError:
                if attempt + 1 >= retries:
                    raise
                time.sleep(0.01 * (attempt + 1))


def save_json_atomic(path: Path | str, payload: Any, indent: int = 2) -> Path:
    """Ghi tệp JSON chuẩn RFC-8259 theo cơ chế nguyên tử (tmp + flush/fsync + os.replace)."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_tmp_path(dst)
    text = json.dumps(clean_json(payload), indent=indent, ensure_ascii=False, allow_nan=False)
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(text + "\n")
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        _replace_atomic_safe(tmp, dst)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return dst


def save_torch_atomic(payload: Any, path: Path | str) -> Path:
    """Lưu checkpoint PyTorch nguyên tử (tmp -> os.replace) tránh hỏng tệp khi ngắt kết nối."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_tmp_path(dst)
    try:
        torch.save(payload, tmp)
        _replace_atomic_safe(tmp, dst)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return dst


def safe_torch_load(
    path: Path | str,
    map_location: Any = "cpu",
    *,
    allow_unsafe_fallback: bool = False,
) -> Any:
    """Nạp checkpoint an toàn ưu tiên `weights_only=True`; chỉ fallback khi thực sự cần cho checkpoint huấn luyện cũ."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp checkpoint: {p}")
    try:
        return torch.load(str(p), map_location=map_location, weights_only=True)
    except Exception as exc:
        if not allow_unsafe_fallback:
            raise RuntimeError(
                f"Không thể nạp checkpoint '{p}' ở chế độ an toàn `weights_only=True`: {exc}. "
                "Hãy lưu lại checkpoint chỉ gồm tensor + kiểu dữ liệu cơ bản."
            ) from exc
        return torch.load(str(p), map_location=map_location, weights_only=False)


def resolve_checkpoint_state_dict(
    raw: Any,
    *,
    candidate_keys: Sequence[str] = (
        "state_dict",
        "model_state_dict",
        "model_state",
        "best_state",
        "model_trainable",
    ),
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Trích xuất `state_dict` và `config` nhất quán trên mọi định dạng checkpoint trong repo."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"Checkpoint không hợp lệ (kỳ vọng dict, nhận được {type(raw).__name__}).")
    cfg: Dict[str, Any] = {}
    if isinstance(raw.get("config"), Mapping):
        cfg = dict(raw["config"])
    elif isinstance(raw.get("extra"), Mapping):
        cfg = dict(raw["extra"])
    elif isinstance(raw.get("identity"), Mapping):
        ident = raw["identity"]
        if isinstance(ident.get("config"), Mapping):
            cfg = dict(ident["config"])
        for meta_k in ("task", "dataset", "lora_r", "lora_alpha", "num_classes", "sfp_dim", "input_norm"):
            if meta_k in ident and meta_k not in cfg:
                cfg[meta_k] = ident[meta_k]

    for key in candidate_keys:
        val = raw.get(key)
        if isinstance(val, Mapping) and val and all(isinstance(v, torch.Tensor) for v in val.values()):
            return dict(val), cfg

    if raw and all(isinstance(v, torch.Tensor) for v in raw.values()):
        return dict(raw), cfg

    raise ValueError(
        f"Không tìm thấy state_dict hợp lệ trong checkpoint (các khóa hiện có: {sorted(raw.keys())})."
    )


_RE_T4_TO_T5 = re.compile(r"\.encoder\.layer\.(\d+)\.attention\.attention\.(query|key|value)\.")
_RE_T5_TO_T4 = re.compile(r"\.layers\.(\d+)\.attention\.(q_proj|k_proj|v_proj)\.")
_T4_TO_T5_PROJ = {"query": "q_proj", "key": "k_proj", "value": "v_proj"}
_T5_TO_T4_PROJ = {"q_proj": "query", "k_proj": "key", "v_proj": "value"}


def remap_vit_lora_state_dict(
    sd: Mapping[str, torch.Tensor],
    target_keys: Sequence[str] | set[str],
) -> Dict[str, torch.Tensor]:
    """Ánh xạ khóa Attention hai chiều giữa transformers 4.x (`encoder.layer.N.attention.attention.{query,value}`)
    và 5.x (`layers.N.attention.{q_proj,v_proj}`)."""
    tkeys = set(target_keys)
    out: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k in tkeys:
            out[k] = v
            continue
        candidates = (
            _RE_T4_TO_T5.sub(lambda m: f".layers.{m.group(1)}.attention.{_T4_TO_T5_PROJ[m.group(2)]}.", k),
            _RE_T5_TO_T4.sub(lambda m: f".encoder.layer.{m.group(1)}.attention.attention.{_T5_TO_T4_PROJ[m.group(2)]}.", k),
            k.replace(".attention.query.", ".attention.q_proj.")
            .replace(".attention.key.", ".attention.k_proj.")
            .replace(".attention.value.", ".attention.v_proj."),
            k.replace(".attention.q_proj.", ".attention.query.")
            .replace(".attention.k_proj.", ".attention.key.")
            .replace(".attention.v_proj.", ".attention.value."),
        )
        matched = next((cand for cand in candidates if cand in tkeys), None)
        out[matched if matched is not None else k] = v
    return out


def load_strict_trainable_weights(
    model: torch.nn.Module,
    sd: Mapping[str, torch.Tensor],
    *,
    expected_trainable_keys: Optional[Sequence[str] | set[str]] = None,
    allow_unexpected: bool = False,
) -> Tuple[list[str], list[str]]:
    """Nạp trọng số (hỗ trợ checkpoint chỉ chứa tham số khả huấn) nhưng bắt buộc đủ 100% khóa khả huấn."""
    missing, unexpected = model.load_state_dict(dict(sd), strict=False)
    if unexpected and not allow_unexpected:
        raise ValueError(f"Checkpoint chứa các khóa không khớp với mô hình: {unexpected[:8]}")
    if expected_trainable_keys is None:
        if hasattr(model, "trainable_state_dict"):
            expected = set(model.trainable_state_dict().keys())
        else:
            expected = {n for n, p in model.named_parameters() if p.requires_grad}
    else:
        expected = set(expected_trainable_keys)
    missing_trainable = sorted(expected & set(missing))
    if missing_trainable:
        raise ValueError(
            f"Checkpoint thiếu {len(missing_trainable)} khóa tham số khả huấn bắt buộc: {missing_trainable[:8]}"
        )
    return list(missing), list(unexpected)


def load_yaml_config(path: Optional[Path | str]) -> Dict[str, Any]:
    """Đọc tệp cấu hình YAML (ví dụ `configs/default.yaml`); trả về dict rỗng nếu `path` là None."""
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp cấu hình YAML: {p}")
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("Cần cài `PyYAML` để đọc tệp `--config` YAML.") from exc
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    return dict(data) if isinstance(data, Mapping) else {}


def parse_bool_flag(val: Any) -> bool:
    """Chuyển đổi giá trị boolean từ CSV/JSON một cách an toàn (`True`/`true`/`1`/`yes`)."""
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("true", "1", "yes", "y")


def normalize_rel_path(p: str | Path) -> str:
    """Chuẩn hóa đường dẫn tương đối kiểu POSIX bất kể chạy trên Windows hay Linux."""
    return str(p).replace("\\", "/").lstrip("./")
