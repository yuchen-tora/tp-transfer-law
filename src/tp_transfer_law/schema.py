"""Architecture specs, measurement schema, and strict anchor-pair validation."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class ModelSpec:
    """Model architecture and graph-capture metadata needed by analytical comm & KV terms."""

    name: str
    num_layers: int
    hidden_size: int
    num_kv_heads: int
    head_dim: int
    dtype_bytes: int = 2
    kv_dtype_bytes: int = 2
    ar_calls_per_step: int | None = None
    cudagraph_capture_sizes: tuple[int, ...] = ()
    prefill_full_layers: int | None = None
    prefill_tail_tokens: int = 0
    is_sparse_mla: bool = False
    is_mla_replicated_kv: bool = False
    mla_kv_dim: int = 0

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ModelSpec":
        d = dict(data)
        if "cudagraph_capture_sizes" in d:
            d["cudagraph_capture_sizes"] = tuple(int(x) for x in d["cudagraph_capture_sizes"])
        return cls(**d)

    @classmethod
    def load_profile(cls, profiles_path: Path | str, key: str) -> "ModelSpec":
        raw = json.loads(Path(profiles_path).read_text())
        if key not in raw:
            raise KeyError(f"Model profile {key!r} not found in {profiles_path}")
        return cls.from_dict(raw[key])

    @property
    def n_ar_calls(self) -> int:
        if self.ar_calls_per_step is not None:
            return self.ar_calls_per_step
        return 2 * self.num_layers + 1

    def padded_decode_batch(self, batch: int) -> int:
        for size in self.cudagraph_capture_sizes:
            if batch <= size:
                return size
        return batch

    def kv_bytes_per_token_per_gpu(self, tp: int) -> float:
        if self.is_sparse_mla:
            # Sparse MLA attends to a bounded top-k set of tokens (O(1) in L)
            # and replicates its single compressed KV head across TP ranks.
            return 0.0
        if self.is_mla_replicated_kv:
            kv_layers = self.prefill_full_layers if self.prefill_full_layers is not None else self.num_layers
            return float(kv_layers * self.mla_kv_dim * self.kv_dtype_bytes)
        kv_heads_per_gpu = max(1.0, self.num_kv_heads / float(tp))
        return float(self.num_layers * 2 * kv_heads_per_gpu * self.head_dim * self.kv_dtype_bytes)


@dataclass(frozen=True)
class AnchorMeasurement:
    """Normalized single-width measurement record loaded from a sweep's measurements.json."""

    model: str
    engine: str
    dtype: str
    tp: int
    dp: int
    prefix_caching: bool
    cudagraph_capture_sizes: tuple[int, ...]
    decode_prompt_len: int
    decode_batch: dict[int, float]
    prefill: dict[int, float]
    decode_context: dict[int, dict[int, float]]
    min_overlap_steps: int | None = None


def _extract_flag(cmd: Sequence[str], flag: str) -> str | None:
    if flag in cmd:
        idx = list(cmd).index(flag)
        if idx + 1 < len(cmd):
            return str(cmd[idx + 1])
    return None


def load_measurement(meas_path: Path | str) -> AnchorMeasurement:
    """Load measurements.json (and sibling docker-cmd.json if metadata fields were recovered)."""
    p = Path(meas_path)
    raw = json.loads(p.read_text())
    cmd_path = p.parent / "docker-cmd.json"
    docker_cmd = json.loads(cmd_path.read_text()) if cmd_path.is_file() else []

    engine = raw.get("engine")
    if not engine:
        if "vllm" in docker_cmd:
            engine = "vllm"
        elif any("sglang" in str(x) for x in docker_cmd):
            engine = "sglang"
        else:
            raise ValueError(f"Cannot determine engine for {p}")

    dtype = raw.get("dtype") or _extract_flag(docker_cmd, "--dtype") or "unknown"
    prefix_caching = raw.get("prefix_caching")
    if prefix_caching is None:
        if "--no-enable-prefix-caching" in docker_cmd or "--disable-radix-cache" in docker_cmd:
            prefix_caching = False
        else:
            raise ValueError(f"Cannot confirm prefix_caching status for {p}")

    caps = tuple(int(x) for x in (raw.get("startup_info", {}).get("cudagraph_capture_sizes") or ()))
    decode_rows = raw["decode_batch"]
    dec_lens = {int(r["prompt_len"]) for r in decode_rows}
    if len(dec_lens) != 1:
        raise ValueError(f"Mixed prompt_len values in decode_batch of {p}: {dec_lens}")

    overlaps = [int(r["min_overlap_steps"]) for r in decode_rows if r.get("min_overlap_steps") is not None]
    decode_batch = {int(r["batch_size"]): float(r["median_step_ms"]) for r in decode_rows}
    prefill = {int(r["prompt_len"]): float(r["median_ms"]) for r in raw["prefill"]}

    ctx: dict[int, dict[int, float]] = {}
    for r in raw.get("decode_context", []):
        if r.get("skipped"):
            continue
        ctx.setdefault(int(r["batch_size"]), {})[int(r["prompt_len"])] = float(r["median_step_ms"])

    return AnchorMeasurement(
        model=str(raw["model"]),
        engine=str(engine),
        dtype=str(dtype),
        tp=int(raw["tp"]),
        dp=int(raw.get("dp", 1)),
        prefix_caching=bool(prefix_caching),
        cudagraph_capture_sizes=caps,
        decode_prompt_len=next(iter(dec_lens)),
        decode_batch=decode_batch,
        prefill=prefill,
        decode_context=ctx,
        min_overlap_steps=min(overlaps) if overlaps else None,
    )


def validate_anchor_pair(
    a1: AnchorMeasurement,
    a2: AnchorMeasurement,
    *,
    min_overlap: int = 15,
) -> None:
    """Assert that two anchor measurements are workload-matched and valid for TP transfer."""
    if a1.tp >= a2.tp:
        raise ValueError(f"Expected anchor TP w1 < w2, got {a1.tp} >= {a2.tp}")
    for field in ("model", "engine", "dtype", "dp", "decode_prompt_len"):
        v1, v2 = getattr(a1, field), getattr(a2, field)
        if v1 != v2:
            raise ValueError(f"Anchor mismatch on {field}: TP{a1.tp}={v1!r} vs TP{a2.tp}={v2!r}")
    if a1.prefix_caching or a2.prefix_caching:
        raise ValueError("Prefix/radix caching must be disabled on both anchors")
    if sorted(a1.decode_batch) != sorted(a2.decode_batch):
        raise ValueError("Decode batch grids do not match between anchors")
    if sorted(a1.prefill) != sorted(a2.prefill):
        raise ValueError("Prefill prompt_len grids do not match between anchors")
    for a in (a1, a2):
        if a.min_overlap_steps is not None and a.min_overlap_steps < min_overlap:
            raise ValueError(
                f"TP{a.tp} decode steady-state overlap {a.min_overlap_steps} < required {min_overlap}"
            )
