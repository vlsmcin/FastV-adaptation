"""Query-Weighted Progressive Entropy Pruning (EADP + FlowCut Hybrid) for VLMs.

Evolves single-cut FastV into a training-free, FlashAttention-2-compatible,
progressive visual token pruning engine combining:
  1. Pre-RoPE Side-Channel Rectangular Cross-Attention (keeps FlashAttention-2 / SDPA
     active on all decoder layers without materializing the N x N attention matrix).
  2. Pre-Entropy Value-Norm Sink Mitigation (weights cross-attention by L2 norms of
     visual Value vectors ||v_i||_2^gamma before computing query entropy).
  3. Query-Side Entropy Denoising (EADP, Wang et al., ECCV 2026) using soft
     temperature-scaled entropy weights (with optional quantile masking ablation).
  4. Query-Localized Dynamic Pruning Schedule & Cumulative EMA Scoring
     (FlowCut, Tong et al., NeurIPS 2025).

Supports all 5 canonical Ablation Ladder variants under a unified configuration:
  * ``"fastv"``        : Single cut at Layer 2 using raw post-RoPE mean attention.
  * ``"flowcut_only"`` : Progressive entropy schedule + Value-norm EMA (no query denoising).
  * ``"eadp_only"``    : Single cut at Layer 2 using query entropy weighting (no progressive schedule).
  * ``"hybrid_raw"``   : EADP + FlowCut on post-RoPE attention without Value-norm pre-weighting.
  * ``"hybrid_full"``  : Proposed Pre-RoPE + Value-norm sink mitigation + soft query entropy + FlowCut.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

try:
    import torch
except ImportError:  # pragma: no cover - allows pure-Python utilities without torch
    torch = None  # type: ignore[assignment]

from .adapters import BaseVLMAdapter, resolve_adapter
from .fastv_hf import _make_causal_additive_mask, detect_visual_token_indices

DEFAULT_CHECKPOINTS: Tuple[int, ...] = (2, 4, 6, 8, 12, 16)

ABLATION_VARIANTS: Tuple[str, ...] = (
    "fastv",
    "flowcut_only",
    "eadp_only",
    "hybrid_raw",
    "hybrid_full",
)

# Token IDs used to strip chat-template boilerplate when isolating user instruction tokens T.
_QWEN_VISION_DELIMITERS = {151652, 151653}  # <|vision_start|>, <|vision_end|>
_QWEN_IM_END_ID = 151645  # <|im_end|>
_LLAMA_LEADING_WS_IDS = {13, 29871}  # '\n', SentencePiece '_'
_LLAMA_ASSISTANT_SUFFIXES: Tuple[Tuple[int, ...], ...] = (
    (13, 319, 1799, 9047, 13566, 29901),     # "\nASSISTANT:"
    (29871, 319, 1799, 9047, 13566, 29901),  # " ASSISTANT:"
    (319, 1799, 9047, 13566, 29901),         # "ASSISTANT:"
    (1799, 9047, 13566, 29901),              # "SSISTANT:"
    (13, 22550, 29901),                      # "\nAssistant:"
    (22550, 29901),                          # "Assistant:"
)


@dataclass
class HybridPruningConfig:
    """Configuration for Query-Weighted Progressive Entropy Pruning (EADP + FlowCut Hybrid)."""

    enabled: bool = True
    variant: str = "hybrid_full"
    checkpoints: Tuple[int, ...] = DEFAULT_CHECKPOINTS
    keep_ratio: float = 0.5
    t_target: Optional[int] = None
    gamma: float = 1.0
    tau: float = 0.5
    beta: float = 0.5
    eps: float = 1e-8
    use_pre_rope: bool = True
    use_query_denoising: bool = True
    query_quantile: Optional[float] = None
    use_dynamic_budget: bool = True
    schedule_alpha: float = 1.0
    enforce_final_target: bool = False
    query_selector: str = "instruction"  # "instruction" or "last_token"
    full_row_softmax: bool = False  # True for exact FastV last-token baseline parity
    strip_template_boilerplate: bool = True
    mode: str = "inplace"  # "inplace" or "mask"
    image_token_start_index: Optional[int] = None
    image_token_length: Optional[int] = None
    capture_diagnostics: bool = False
    force_slice_at_r0: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.checkpoints, (list, tuple)):
            cleaned = tuple(sorted({int(c) for c in self.checkpoints}))
        else:
            raise TypeError(f"checkpoints must be a sequence of ints, got {type(self.checkpoints)!r}")
        if self.enabled and not cleaned:
            raise ValueError("checkpoints must contain at least one positive layer index when enabled=True")
        if any(c < 1 for c in cleaned):
            raise ValueError(f"All checkpoint layer indices must be >= 1, got {cleaned}")
        self.checkpoints = cleaned

        if self.mode not in ("inplace", "mask"):
            raise ValueError(f"mode must be 'inplace' or 'mask', got {self.mode!r}")
        if not (0.0 <= float(self.keep_ratio) <= 1.0):
            raise ValueError(f"keep_ratio must be in [0.0, 1.0], got {self.keep_ratio}")
        if self.t_target is not None and int(self.t_target) < 0:
            raise ValueError(f"t_target must be >= 0 when provided, got {self.t_target}")
        if float(self.tau) <= 0.0:
            raise ValueError(f"tau must be > 0, got {self.tau}")
        if not (0.0 <= float(self.beta) <= 1.0):
            raise ValueError(f"beta must be in [0.0, 1.0], got {self.beta}")
        if float(self.gamma) < 0.0:
            raise ValueError(f"gamma must be >= 0.0, got {self.gamma}")
        if float(self.schedule_alpha) < 0.0:
            raise ValueError(f"schedule_alpha must be >= 0.0, got {self.schedule_alpha}")
        if self.query_quantile is not None and not (0.0 < float(self.query_quantile) <= 1.0):
            raise ValueError(f"query_quantile must be in (0.0, 1.0], got {self.query_quantile}")
        if self.query_selector not in ("instruction", "last_token"):
            raise ValueError(
                f"query_selector must be 'instruction' or 'last_token', got {self.query_selector!r}"
            )

    @classmethod
    def from_variant(
        cls,
        variant: str,
        keep_ratio: float = 0.5,
        checkpoints: Sequence[int] = DEFAULT_CHECKPOINTS,
        single_cut_layer: int = 2,
        **overrides: Any,
    ) -> "HybridPruningConfig":
        """Construct one of the 5 canonical Section 6 Ablation Ladder configurations."""
        key = str(variant).strip().lower()
        prog_ckpts = tuple(int(c) for c in checkpoints)
        cut_ckpt = (int(single_cut_layer),)

        if key in ("vanilla", "none", "disabled"):
            base: Dict[str, Any] = dict(
                enabled=False,
                variant="vanilla",
                checkpoints=cut_ckpt,
                keep_ratio=1.0,
            )
        elif key == "fastv":
            base = dict(
                enabled=True,
                variant="fastv",
                checkpoints=cut_ckpt,
                keep_ratio=keep_ratio,
                gamma=0.0,
                tau=0.5,
                beta=0.0,
                use_pre_rope=False,
                use_query_denoising=False,
                use_dynamic_budget=False,
                query_selector="last_token",
                full_row_softmax=True,
            )
        elif key == "flowcut_only":
            base = dict(
                enabled=True,
                variant="flowcut_only",
                checkpoints=prog_ckpts,
                keep_ratio=keep_ratio,
                gamma=1.0,
                tau=0.5,
                beta=0.5,
                use_pre_rope=False,
                use_query_denoising=False,
                use_dynamic_budget=True,
                query_selector="instruction",
                full_row_softmax=False,
            )
        elif key == "eadp_only":
            base = dict(
                enabled=True,
                variant="eadp_only",
                checkpoints=cut_ckpt,
                keep_ratio=keep_ratio,
                gamma=0.0,
                tau=0.5,
                beta=0.0,
                use_pre_rope=False,
                use_query_denoising=True,
                use_dynamic_budget=False,
                query_selector="instruction",
                full_row_softmax=False,
            )
        elif key == "hybrid_raw":
            base = dict(
                enabled=True,
                variant="hybrid_raw",
                checkpoints=prog_ckpts,
                keep_ratio=keep_ratio,
                gamma=0.0,
                tau=0.5,
                beta=0.5,
                use_pre_rope=False,
                use_query_denoising=True,
                use_dynamic_budget=True,
                query_selector="instruction",
                full_row_softmax=False,
            )
        elif key in ("hybrid_full", "hybrid", "proposed", "qwpep"):
            base = dict(
                enabled=True,
                variant="hybrid_full",
                checkpoints=prog_ckpts,
                keep_ratio=keep_ratio,
                gamma=1.0,
                tau=0.5,
                beta=0.5,
                use_pre_rope=True,
                use_query_denoising=True,
                use_dynamic_budget=True,
                query_selector="instruction",
                full_row_softmax=False,
            )
        else:
            raise ValueError(
                f"Unknown ablation variant {variant!r}. Choose from {ABLATION_VARIANTS} or 'vanilla'."
            )
        base.update(overrides)
        return cls(**base)

    @classmethod
    def from_any(
        cls,
        cfg: Optional[Union["HybridPruningConfig", Dict[str, Any]]],
    ) -> "HybridPruningConfig":
        if cfg is None:
            return cls(enabled=False, keep_ratio=1.0)
        if isinstance(cfg, cls):
            return cfg
        if isinstance(cfg, dict):
            d = dict(cfg)
            if "variant" in d and set(d.keys()) <= {
                "variant",
                "keep_ratio",
                "checkpoints",
                "single_cut_layer",
                "mode",
                "t_target",
                "schedule_alpha",
                "enforce_final_target",
                "gamma",
                "tau",
                "beta",
                "query_quantile",
                "capture_diagnostics",
            }:
                variant_name = d.pop("variant")
                if str(variant_name).lower() in (*ABLATION_VARIANTS, "vanilla", "none", "disabled", "hybrid", "proposed", "qwpep"):
                    return cls.from_variant(variant_name, **d)
                d["variant"] = variant_name
            valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
            filtered = {k: v for k, v in d.items() if k in valid_fields}
            return cls(**filtered)
        raise TypeError(f"Unsupported HybridPruningConfig input type: {type(cfg)!r}")

    def resolve_target_count(self, initial_visual_tokens: int) -> int:
        """Return target minimum visual token count ``T_target`` out of ``initial_visual_tokens``."""
        if initial_visual_tokens <= 0:
            return 0
        if self.t_target is not None:
            return max(0, min(int(self.t_target), initial_visual_tokens))
        target = int(round(float(initial_visual_tokens) * float(self.keep_ratio)))
        return max(0, min(target, initial_visual_tokens))

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["checkpoints"] = list(self.checkpoints)
        return d


def resolve_attention_backend(
    preferred: str = "auto",
    dtype: Any = None,
) -> str:
    """Resolve the fastest available FlashAttention-2 / FlashSDP backend without N x N materialization.

    Priority when ``preferred="auto"``:
      1. ``"flash_attention_2"`` if ``flash_attn`` is installed, CUDA Ampere+ (SM >= 8.0) is active,
         and ``dtype`` is float16 or bfloat16.
      2. ``"sdpa"`` on PyTorch >= 2.1 (which dispatches PyTorch's built-in FlashAttention-2 / Memory-Efficient
         CUDA kernels without materializing the N x N matrix).
      3. ``"eager"`` fallback if neither is available.
    """
    req = (preferred or "auto").strip().lower()
    if req in ("eager", "sdpa"):
        return req

    has_cuda = bool(torch is not None and torch.cuda.is_available())
    if has_cuda:
        try:
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
        except Exception:
            pass

    can_fa2 = False
    if has_cuda:
        major, _minor = torch.cuda.get_device_capability(0)
        valid_dtype = dtype is None or (
            torch is not None and dtype in (torch.float16, torch.bfloat16)
        )
        if major >= 8 and valid_dtype:
            try:
                import importlib.util

                can_fa2 = importlib.util.find_spec("flash_attn") is not None
            except Exception:
                can_fa2 = False

    if req == "flash_attention_2":
        return "flash_attention_2" if can_fa2 else ("sdpa" if torch is not None else "eager")

    if can_fa2:
        return "flash_attention_2"
    if torch is not None and hasattr(torch.nn.functional, "scaled_dot_product_attention"):
        return "sdpa"
    return "eager"


def detect_instruction_text_indices(
    input_ids: Any,
    vis_indices: Sequence[int],
    strip_boilerplate: bool = True,
) -> List[int]:
    """Identify user instruction text token positions ``T`` (excluding system & chat-template boilerplate).

    Handles:
      * LLaVA-1.5 / Vicuna prompts: excludes pre-image ``[BOS] [SYSTEM] USER:``, visual tokens,
        leading newline, and trailing ``\\nASSISTANT:``.
      * Qwen2-VL / Qwen2.5-VL ChatML prompts: excludes pre-image ``<|im_start|>system...<|vision_start|>``,
        visual tokens, ``<|vision_end|>``, and trailing ``<|im_end|>\\n<|im_start|>assistant\\n``.
      * Multi-image interleaved prompts and short synthetic unit-test sequences (safe non-empty fallback).
    """
    if input_ids is None:
        return []
    ids = input_ids.detach() if hasattr(input_ids, "detach") else input_ids
    if hasattr(ids, "ndim") and ids.ndim == 2:
        row = ids[0]
    elif hasattr(ids, "ndim") and ids.ndim == 1:
        row = ids
    elif isinstance(ids, (list, tuple)):
        row = ids[0] if (len(ids) > 0 and isinstance(ids[0], (list, tuple))) else ids
    else:
        return []

    tokens = [int(t) for t in (row.tolist() if hasattr(row, "tolist") else list(row))]
    seq_len = len(tokens)
    if seq_len == 0:
        return []

    vis_list = [int(i) for i in (vis_indices.tolist() if hasattr(vis_indices, "tolist") else vis_indices)]
    vis_set = {i for i in vis_list if 0 <= i < seq_len}

    if not vis_set:
        return list(range(seq_len))

    first_vis = min(vis_set)
    last_vis = max(vis_set)

    # All non-visual tokens strictly after the first visual token (excludes pre-image system & role prefix).
    post_vis = [idx for idx in range(first_vis + 1, seq_len) if idx not in vis_set]
    if not post_vis:
        pre_vis = [idx for idx in range(0, first_vis) if idx not in vis_set]
        if len(pre_vis) > 1 and tokens[pre_vis[0]] in (1, 128000, 151644):
            pre_vis = pre_vis[1:]
        return pre_vis if pre_vis else [seq_len - 1]

    if not strip_boilerplate:
        return post_vis

    cleaned = [idx for idx in post_vis if tokens[idx] not in _QWEN_VISION_DELIMITERS]

    # 1. Strip Qwen2-VL / ChatML trailing `<|im_end|>\n<|im_start|>assistant\n` after the final visual token.
    im_end_cut = None
    for pos_in_cleaned, seq_idx in enumerate(cleaned):
        if seq_idx > last_vis and tokens[seq_idx] == _QWEN_IM_END_ID:
            im_end_cut = pos_in_cleaned
            break
    if im_end_cut is not None:
        cleaned = cleaned[:im_end_cut]

    # 2. Strip LLaVA / Llama trailing EOS (2) and `\nASSISTANT:` suffix if present.
    while cleaned and tokens[cleaned[-1]] == 2:
        cleaned = cleaned[:-1]
    cleaned_toks = [tokens[i] for i in cleaned]
    for suffix in _LLAMA_ASSISTANT_SUFFIXES:
        slen = len(suffix)
        if len(cleaned_toks) > slen and tuple(cleaned_toks[-slen:]) == suffix:
            cleaned = cleaned[:-slen]
            break

    # 3. Strip leading newline / SentencePiece space immediately after `<image>`.
    while len(cleaned) > 1 and tokens[cleaned[0]] in _LLAMA_LEADING_WS_IDS:
        cleaned = cleaned[1:]

    return cleaned if cleaned else post_vis


def _side_channel_cross_attention(
    q_text: Any,
    k_vis: Any,
) -> Any:
    """Compute rectangular cross-attention ``[B, L, N_l]`` averaged across query heads (supports MHA & GQA).

    Args:
        q_text: ``[B, H_q, L, d_k]`` text queries (pre-RoPE or post-RoPE).
        k_vis:  ``[B, H_kv, N_l, d_k]`` visual keys (supports ``H_kv == H_q`` and GQA ``H_q % H_kv == 0``).

    Returns:
        Float32 cross-attention tensor ``A`` of shape ``[B, L, N_l]`` where each row sums to 1.
    """
    q_f = q_text.float()
    k_f = k_vis.float()
    bsz, h_q, q_len, d_k = q_f.shape
    h_kv = int(k_f.shape[1])
    n_vis = int(k_f.shape[2])
    scale = d_k ** -0.5

    if h_q == h_kv:
        logits = torch.matmul(q_f, k_f.transpose(-1, -2)) * scale  # [B, H_q, L, N_l]
    elif h_kv > 0 and h_q % h_kv == 0:
        n_rep = h_q // h_kv
        q_grouped = q_f.reshape(bsz, h_kv, n_rep * q_len, d_k)
        logits = torch.matmul(q_grouped, k_f.transpose(-1, -2)).reshape(bsz, h_q, q_len, n_vis) * scale
    else:
        k_rep = k_f.repeat_interleave(max(1, h_q // max(1, h_kv)), dim=1)[:, :h_q]
        logits = torch.matmul(q_f, k_rep.transpose(-1, -2)) * scale

    return torch.softmax(logits, dim=-1).mean(dim=1)  # [B, L, N_l]


def prune_visual_tokens_step(
    hidden_states: Any,
    q_text_raw: Any,
    k_vis_raw: Any,
    v_vis: Any,
    prev_scores: Optional[Any],
    vis_indices: Any,
    T_target: int,
    L_rem: int,
    gamma: float = 1.0,
    tau: float = 0.5,
    beta: float = 0.5,
    eps: float = 1e-8,
    *,
    position_ids: Optional[Any] = None,
    use_query_denoising: bool = True,
    query_quantile: Optional[float] = None,
    use_dynamic_budget: bool = True,
    schedule_alpha: float = 1.0,
    enforce_final_target: bool = False,
    precomputed_attn: Optional[Any] = None,
    force_slice: bool = False,
    capture_diagnostics: bool = False,
    return_details: bool = False,
) -> Any:
    """Execute one prefill checkpoint step of Query-Weighted Progressive Entropy Pruning.

    Implements Steps 1-5 of the EADP + FlowCut Hybrid mathematical specification in FP32
    side-channel precision while keeping FlashAttention-2 / SDPA active in the main path.

    Returns:
        ``(pruned_hidden_states, pruned_scores, new_vis_indices)`` by default, or
        ``(pruned_hidden_states, pruned_scores, new_vis_indices, details)`` when ``return_details=True``.
    """
    if torch is None:
        raise RuntimeError("PyTorch is required for prune_visual_tokens_step.")

    device = hidden_states.device
    seq_len = int(hidden_states.shape[1])
    vis_idx = vis_indices.to(device=device, dtype=torch.long)
    n_l = int(vis_idx.numel())
    t_target_eff = max(0, int(T_target))
    l_rem_eff = max(1, int(L_rem))

    if n_l <= t_target_eff and not force_slice:
        if not return_details:
            return hidden_states, prev_scores, vis_idx
        step_keep = torch.arange(seq_len, dtype=torch.long, device=device)
        keep_local = torch.arange(n_l, dtype=torch.long, device=device)
        details = {
            "P_l": 0,
            "N_before": n_l,
            "N_after": n_l,
            "r_H": 1.0,
            "H_img": 0.0,
            "H_t_mean": 0.0,
            "H_t_min": 0.0,
            "w_t_max": 0.0,
            "step_keep_indices": step_keep,
            "keep_local_idx": keep_local,
            "kept_prev_seq_vis_indices": vis_idx,
            "position_ids": position_ids,
        }
        return hidden_states, prev_scores, vis_idx, details

    # 1. Side-channel rectangular cross-attention: [B, L, N_l] (FlashAttention-2 stays active in main path)
    if precomputed_attn is not None:
        attn = precomputed_attn.float()
    else:
        attn = _side_channel_cross_attention(q_text_raw, k_vis_raw)  # [B, L, N_l]

    # 2. Value-norm weighting (mitigates high-attention / tiny-value sinks before entropy)
    v_norm_raw = torch.linalg.vector_norm(v_vis.float(), ord=2, dim=-1).mean(dim=1)  # [B, N_l]
    if float(gamma) == 0.0:
        v_weight = torch.ones_like(v_norm_raw)
        weighted_attn = attn
    else:
        v_weight = v_norm_raw.clamp_min(eps).pow(float(gamma))
        weighted_attn = attn * v_weight.unsqueeze(1)  # [B, L, N_l]

    p_ti = weighted_attn / (weighted_attn.sum(dim=-1, keepdim=True) + eps)  # [B, L, N_l]

    # 3. Query-side entropy denoising (EADP)
    h_t = -(p_ti * torch.log(p_ti + eps)).sum(dim=-1)  # [B, L]
    q_len = int(p_ti.shape[1])
    if use_query_denoising and q_len > 0:
        logits_q = -h_t / max(float(tau), eps)
        if query_quantile is not None and q_len > 1:
            q_thresh = torch.quantile(h_t, float(query_quantile), dim=-1, keepdim=True)
            min_h = h_t.min(dim=-1, keepdim=True).values
            q_mask = (h_t <= q_thresh) | (h_t <= min_h + eps)
            logits_q = logits_q.masked_fill(~q_mask, float("-inf"))
        w_t = torch.softmax(logits_q, dim=-1)  # [B, L]
        a_bar = torch.bmm(w_t.unsqueeze(1), p_ti).squeeze(1)  # [B, N_l]
    else:
        w_t = torch.full_like(h_t, 1.0 / max(1, q_len))
        a_bar = p_ti.mean(dim=1)  # [B, N_l]

    # 4. Query-localized dynamic pruning budget (FlowCut)
    h_img = -(a_bar * torch.log(a_bar + eps)).sum(dim=-1)  # [B]
    denom = math.log(float(n_l) + eps) if n_l > 1 else 1.0
    r_h = (h_img / max(denom, eps)).clamp(0.0, 1.0) if n_l > 1 else torch.zeros_like(h_img)

    max_prunable = max(0, n_l - t_target_eff)
    if max_prunable == 0:
        p_l_tensor = torch.zeros_like(h_img, dtype=torch.long)
    elif not use_dynamic_budget or (enforce_final_target and l_rem_eff == 1):
        p_l_tensor = torch.full_like(h_img, max_prunable, dtype=torch.long)
    else:
        raw_budget = (
            float(schedule_alpha)
            * (float(max_prunable) / float(l_rem_eff))
            * (1.0 - r_h.pow(2))
        )
        p_l_tensor = torch.clamp(torch.floor(raw_budget).long(), min=0, max=max_prunable)

    # 5. Cumulative score update & top-k visual token retention
    if prev_scores is None or float(beta) == 0.0:
        scores = a_bar
    else:
        scores = float(beta) * prev_scores.float().to(a_bar.device) + (1.0 - float(beta)) * a_bar

    p_l_int = int(p_l_tensor[0].item())
    k_keep = max(0, min(n_l, n_l - p_l_int))

    if k_keep >= n_l:
        keep_local_idx = torch.arange(n_l, dtype=torch.long, device=device)
    elif k_keep == 0:
        keep_local_idx = torch.empty(0, dtype=torch.long, device=device)
    else:
        keep_local_idx = torch.topk(scores[0], k=k_keep, largest=True).indices.sort().values.to(device)

    # 6. Prune hidden_states, remap new visual token indices, and slice position_ids in sync
    kept_prev_seq_vis = vis_idx.index_select(0, keep_local_idx)
    vis_mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
    vis_mask[vis_idx] = True
    non_vis_seq_idx = torch.nonzero(~vis_mask, as_tuple=False).squeeze(-1)

    step_keep_indices = torch.cat([non_vis_seq_idx, kept_prev_seq_vis]).sort().values
    pruned_hidden_states = hidden_states.index_select(1, step_keep_indices)
    pruned_scores = scores.index_select(1, keep_local_idx.to(scores.device))

    new_vis_mask = vis_mask.index_select(0, step_keep_indices)
    new_vis_indices = torch.nonzero(new_vis_mask, as_tuple=False).squeeze(-1)

    pruned_position_ids = position_ids
    if position_ids is not None and torch.is_tensor(position_ids) and position_ids.shape[-1] == seq_len:
        pruned_position_ids = position_ids.index_select(-1, step_keep_indices.to(position_ids.device))

    if not return_details:
        return pruned_hidden_states, pruned_scores, new_vis_indices

    details: Dict[str, Any] = {
        "P_l": p_l_int,
        "N_before": n_l,
        "N_after": int(new_vis_indices.numel()),
        "r_H": float(r_h[0].item()),
        "H_img": float(h_img[0].item()),
        "H_t_mean": float(h_t[0].mean().item()) if h_t.numel() > 0 else 0.0,
        "H_t_min": float(h_t[0].min().item()) if h_t.numel() > 0 else 0.0,
        "w_t_max": float(w_t[0].max().item()) if w_t.numel() > 0 else 0.0,
        "step_keep_indices": step_keep_indices,
        "keep_local_idx": keep_local_idx,
        "kept_prev_seq_vis_indices": kept_prev_seq_vis,
        "position_ids": pruned_position_ids,
    }
    if capture_diagnostics:
        details["H_t"] = h_t.detach().cpu()
        details["w_t"] = w_t.detach().cpu()
        details["a_bar"] = a_bar.detach().cpu()
        details["v_norm"] = v_norm_raw.detach().cpu()
        details["attn_mean"] = attn.mean(dim=1).detach().cpu()
    return pruned_hidden_states, pruned_scores, new_vis_indices, details


def compute_progressive_flops_ratio(
    num_layers: int,
    layer_visual_tokens: Sequence[Union[int, float]],
    n_image_tokens: int = 576,
    n_text_tokens: int = 60,
    hidden_size: int = 4096,
    intermediate_size: int = 11008,
    swiglu: bool = False,
) -> Dict[str, float]:
    """Compute exact theoretical prefill FLOPs & average token retention for progressive schedules.

    Generalizes ``compute_fastv_flops_ratio`` (Paper Section 3.3, Eq. 1-2) to arbitrary
    layer-by-layer visual token counts ``[N^{(0)}, N^{(1)}, ..., N^{(T-1)}]``.
    """
    if num_layers <= 0:
        raise ValueError("num_layers must be positive")
    if len(layer_visual_tokens) != num_layers:
        raise ValueError(
            f"layer_visual_tokens length ({len(layer_visual_tokens)}) must equal num_layers ({num_layers})"
        )

    ffn_mult = 3.0 if swiglu else 2.0

    def _layer_flops(n_seq: float) -> float:
        return (
            4.0 * n_seq * (hidden_size ** 2)
            + 2.0 * (n_seq ** 2) * hidden_size
            + ffn_mult * n_seq * hidden_size * intermediate_size
        )

    n_full = float(n_image_tokens + n_text_tokens)
    baseline_flops = float(num_layers) * _layer_flops(n_full)

    prog_flops = 0.0
    vis_sum = 0.0
    for n_vis_l in layer_visual_tokens:
        clamped_vis = max(0.0, min(float(n_vis_l), float(n_image_tokens)))
        vis_sum += clamped_vis
        prog_flops += _layer_flops(clamped_vis + float(n_text_tokens))

    ratio = prog_flops / baseline_flops if baseline_flops > 0 else 1.0
    reduction = 1.0 - ratio
    avg_vis = vis_sum / float(num_layers)
    avg_vis_retention = avg_vis / float(n_image_tokens) if n_image_tokens > 0 else 1.0
    final_vis = float(layer_visual_tokens[-1]) if layer_visual_tokens else float(n_image_tokens)

    return {
        "baseline_tflops": baseline_flops / 1e12,
        "progressive_tflops": prog_flops / 1e12,
        "fastv_tflops": prog_flops / 1e12,
        "flops_ratio": ratio,
        "flops_ratio_pct": ratio * 100.0,
        "flops_reduction": reduction,
        "flops_reduction_pct": reduction * 100.0,
        "avg_visual_tokens": avg_vis,
        "avg_visual_retention_ratio": avg_vis_retention,
        "avg_visual_retention_pct": avg_vis_retention * 100.0,
        "final_visual_tokens": final_vis,
        "final_visual_retention_pct": (final_vis / float(n_image_tokens) * 100.0) if n_image_tokens > 0 else 100.0,
        "tokens_before": n_full,
        "tokens_after": final_vis + float(n_text_tokens),
    }


def simulate_progressive_trajectory(
    num_layers: int,
    n_image_tokens: int,
    checkpoints: Sequence[int],
    t_target: int,
    r_h_profile: Union[float, Sequence[float]] = 0.80,
    use_dynamic_budget: bool = True,
    schedule_alpha: float = 1.0,
    enforce_final_target: bool = False,
) -> List[int]:
    """Simulate per-layer surviving visual token counts ``[N^{(0)}, ..., N^{(T-1)}]`` in pure Python."""
    active_ckpts = [int(c) for c in sorted(set(checkpoints)) if 1 <= int(c) < num_layers]
    if isinstance(r_h_profile, (int, float)):
        r_h_list = [float(r_h_profile)] * len(active_ckpts)
    else:
        r_h_list = [float(x) for x in r_h_profile]
        if len(r_h_list) < len(active_ckpts):
            pad_val = r_h_list[-1] if r_h_list else 0.80
            r_h_list.extend([pad_val] * (len(active_ckpts) - len(r_h_list)))

    ckpt_to_idx = {c: i for i, c in enumerate(active_ckpts)}
    cur_vis = int(n_image_tokens)
    t_eff = max(0, min(int(t_target), cur_vis))
    layer_counts: List[int] = []

    for layer_idx in range(num_layers):
        if layer_idx in ckpt_to_idx and cur_vis > t_eff:
            rank = ckpt_to_idx[layer_idx]
            l_rem = len(active_ckpts) - rank
            max_prunable = cur_vis - t_eff
            if not use_dynamic_budget or (enforce_final_target and l_rem == 1):
                p_l = max_prunable
            else:
                r_h = max(0.0, min(1.0, r_h_list[rank]))
                raw = float(schedule_alpha) * (float(max_prunable) / float(l_rem)) * (1.0 - r_h * r_h)
                p_l = max(0, min(max_prunable, int(math.floor(raw))))
            cur_vis -= p_l
        layer_counts.append(cur_vis)

    return layer_counts


def calibrate_iso_flops_config(
    base_config: HybridPruningConfig,
    target_keep_ratio: float,
    num_layers: int = 32,
    n_image_tokens: int = 576,
    n_text_tokens: int = 60,
    hidden_size: int = 4096,
    intermediate_size: int = 11008,
    swiglu: bool = False,
    reference_cut_layer: int = 2,
    r_h_profile: Union[float, Sequence[float]] = 0.80,
    floor_ratio_of_target: float = 0.50,
) -> Tuple[HybridPruningConfig, Dict[str, float]]:
    """Calibrate a progressive ``HybridPruningConfig`` to match the exact FLOPs budget of a single Layer-2 cut.

    Ensures fair Section 6 Ablation Ladder comparisons where single-cut methods (``FastV``, ``EADP-only``)
    and progressive methods (``FlowCut-only``, ``Hybrid (Raw)``, ``Hybrid (Full)``) consume the **exact same
    theoretical FLOPs / average visual token budget** at ``target_keep_ratio in [0.50, 0.25, 0.10]``.
    """
    ref_kept = max(0, min(n_image_tokens, int(round(n_image_tokens * float(target_keep_ratio)))))
    ref_layers = [
        n_image_tokens if l < reference_cut_layer else ref_kept
        for l in range(num_layers)
    ]
    ref_flops = compute_progressive_flops_ratio(
        num_layers=num_layers,
        layer_visual_tokens=ref_layers,
        n_image_tokens=n_image_tokens,
        n_text_tokens=n_text_tokens,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        swiglu=swiglu,
    )
    target_flops_ratio = ref_flops["flops_ratio"]

    # Single-cut configs already match the reference budget directly with keep_ratio=target_keep_ratio.
    active_ckpts = [c for c in base_config.checkpoints if 1 <= c < num_layers]
    if not base_config.enabled or not base_config.use_dynamic_budget or len(active_ckpts) <= 1:
        cfg_dict = base_config.to_dict()
        cfg_dict["keep_ratio"] = float(target_keep_ratio)
        cfg_dict["t_target"] = ref_kept
        calibrated = HybridPruningConfig.from_any(cfg_dict)
        traj = simulate_progressive_trajectory(
            num_layers=num_layers,
            n_image_tokens=n_image_tokens,
            checkpoints=calibrated.checkpoints,
            t_target=ref_kept,
            r_h_profile=r_h_profile,
            use_dynamic_budget=calibrated.use_dynamic_budget,
            schedule_alpha=calibrated.schedule_alpha,
            enforce_final_target=calibrated.enforce_final_target,
        )
        info = compute_progressive_flops_ratio(
            num_layers, traj, n_image_tokens, n_text_tokens, hidden_size, intermediate_size, swiglu
        )
        info["reference_flops_ratio_pct"] = ref_flops["flops_ratio_pct"]
        return calibrated, info

    # For progressive dynamic schedules, early layers retain more visual context while deep layers
    # prune down toward a lower floor t_floor = round(ref_kept * floor_ratio_of_target).
    # Binary-search schedule_alpha so total progressive FLOPs match ref_flops["flops_ratio"]!
    t_floor = max(1, int(round(ref_kept * float(floor_ratio_of_target)))) if ref_kept > 0 else 0

    best_alpha = 1.0
    best_err = float("inf")
    best_traj = ref_layers

    lo, hi = 0.05, 16.0
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        traj = simulate_progressive_trajectory(
            num_layers=num_layers,
            n_image_tokens=n_image_tokens,
            checkpoints=active_ckpts,
            t_target=t_floor,
            r_h_profile=r_h_profile,
            use_dynamic_budget=True,
            schedule_alpha=mid,
            enforce_final_target=base_config.enforce_final_target,
        )
        cand = compute_progressive_flops_ratio(
            num_layers, traj, n_image_tokens, n_text_tokens, hidden_size, intermediate_size, swiglu
        )
        err = abs(cand["flops_ratio"] - target_flops_ratio)
        if err < best_err:
            best_err = err
            best_alpha = mid
            best_traj = traj
        # Higher alpha -> more tokens pruned -> lower flops_ratio
        if cand["flops_ratio"] > target_flops_ratio:
            lo = mid
        else:
            hi = mid

    cfg_dict = base_config.to_dict()
    cfg_dict["keep_ratio"] = float(target_keep_ratio)
    cfg_dict["t_target"] = t_floor
    cfg_dict["schedule_alpha"] = round(best_alpha, 5)
    calibrated = HybridPruningConfig.from_any(cfg_dict)
    info = compute_progressive_flops_ratio(
        num_layers, best_traj, n_image_tokens, n_text_tokens, hidden_size, intermediate_size, swiglu
    )
    info["reference_flops_ratio_pct"] = ref_flops["flops_ratio_pct"]
    info["calibrated_t_target"] = float(t_floor)
    info["calibrated_schedule_alpha"] = round(best_alpha, 5)
    return calibrated, info


class ProgressiveEntropyController:
    """FlashAttention-2-native PyTorch hook controller for progressive EADP + FlowCut pruning."""

    def __init__(
        self,
        model: Any,
        config: Optional[Union[HybridPruningConfig, Dict[str, Any]]] = None,
        adapter: Optional[BaseVLMAdapter] = None,
    ):
        if torch is None:
            raise RuntimeError("PyTorch is required to use ProgressiveEntropyController.")
        self.model = model
        self.adapter = resolve_adapter(model, adapter=adapter)
        self.backbone = self.adapter.get_decoder_backbone(model)
        self.config = HybridPruningConfig.from_any(config)
        self.visual_token_ids = self.adapter.get_visual_token_ids(model)
        self.default_image_length = self.adapter.get_default_image_length(model)

        self._handles: List[Any] = []
        self._reset_generation_state()
        self._install_hooks()

    def _reset_generation_state(self) -> None:
        self._detected_vis_indices: Optional[List[int]] = None
        self._detected_text_indices: Optional[List[int]] = None
        self._last_prefill_orig_len: Optional[int] = None
        self._layer_prefill_keep_indices: Dict[int, Any] = {}
        self._layer_prefill_drop_indices: Dict[int, Any] = {}
        self._reset_step_state()
        self.last_stats: Dict[str, Any] = {}
        self.last_diagnostics: List[Dict[str, Any]] = []

    def _reset_step_state(self) -> None:
        self._step_orig_len: Optional[int] = None
        self._active_checkpoints: List[int] = []
        self._tap_to_checkpoint_rank: Dict[int, Tuple[int, int]] = {}
        self._prune_to_checkpoint_rank: Dict[int, Tuple[int, int]] = {}
        self._cur_orig_indices: Optional[Any] = None
        self._cur_vis_mask: Optional[Any] = None
        self._cur_text_mask: Optional[Any] = None
        self._cur_active_vis_orig_indices: Optional[Any] = None  # Used in mode="mask"
        self._prev_scores: Optional[Any] = None
        self._t_target_step: int = 0
        self._n_init_vis: int = 0
        self._n_text_tokens: int = 0
        self._init_vis_orig_tensor: Optional[Any] = None
        self._cur_layer_pos_emb: Any = None
        self._tapped_q: Optional[Any] = None
        self._tapped_k: Optional[Any] = None
        self._tapped_v: Optional[Any] = None
        self._tapped_q_indices: Optional[Any] = None
        self._tapped_k_indices: Optional[Any] = None
        self._tapped_seq_len: int = 0
        self._tapped_full_row: bool = False
        self._step_layer_vis_counts: List[int] = []
        self._step_checkpoint_trace: List[Dict[str, Any]] = []
        self._step_diagnostics: List[Dict[str, Any]] = []
        self._step_side_channel_ms: float = 0.0

    def update_config(
        self,
        config: Optional[Union[HybridPruningConfig, Dict[str, Any]]],
    ) -> "ProgressiveEntropyController":
        self.config = HybridPruningConfig.from_any(config)
        self._reset_generation_state()
        return self

    def disable(self) -> None:
        self.config = HybridPruningConfig(enabled=False, keep_ratio=1.0)
        self._reset_generation_state()

    def remove(self) -> None:
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles.clear()
        self._reset_generation_state()

    def _resolve_initial_indices(self, seq_len: int, device: Any) -> Optional[Tuple[Any, Any]]:
        """Resolve initial ``(vis_indices, text_indices)`` as 1D LongTensors in ``[0, seq_len)``."""
        start = self.config.image_token_start_index
        length = self.config.image_token_length
        vis_list: Optional[List[int]] = None

        if start is not None:
            eff_len = int(length) if length is not None else self.default_image_length
            if 0 <= start and eff_len > 0 and start + eff_len <= seq_len:
                vis_list = list(range(int(start), int(start + eff_len)))
        elif self._detected_vis_indices is not None:
            valid = [i for i in self._detected_vis_indices if 0 <= i < seq_len]
            if length is not None and length < len(valid):
                valid = valid[: int(length)]
            if valid:
                vis_list = valid

        if not vis_list:
            return None

        vis_tensor = torch.tensor(vis_list, dtype=torch.long, device=device)

        if self.config.query_selector == "last_token":
            text_list = [seq_len - 1]
        elif self._detected_text_indices:
            text_list = [i for i in self._detected_text_indices if 0 <= i < seq_len and i not in set(vis_list)]
        else:
            vis_set = set(vis_list)
            first_vis = min(vis_list)
            text_list = [i for i in range(first_vis + 1, seq_len) if i not in vis_set]

        if not text_list:
            vis_set = set(vis_list)
            non_vis = [i for i in range(seq_len) if i not in vis_set]
            text_list = [non_vis[-1]] if non_vis else [seq_len - 1]

        text_tensor = torch.tensor(sorted(set(text_list)), dtype=torch.long, device=device)
        return vis_tensor, text_tensor

    def _slice_attention_mask_prefill(self, attn_mask: Any, keep_indices: Any, orig_len: int) -> Any:
        if attn_mask is None:
            return None
        if isinstance(attn_mask, dict):
            return {
                k: self._slice_attention_mask_prefill(v, keep_indices, orig_len)
                for k, v in attn_mask.items()
            }
        if not torch.is_tensor(attn_mask):
            return attn_mask
        if attn_mask.ndim == 4:
            out = attn_mask
            if out.shape[-2] == orig_len:
                out = out.index_select(-2, keep_indices.to(out.device))
            if out.shape[-1] == orig_len:
                out = out.index_select(-1, keep_indices.to(out.device))
            return out
        if attn_mask.ndim == 2 and attn_mask.shape[-1] == orig_len:
            return attn_mask.index_select(-1, keep_indices.to(attn_mask.device))
        return attn_mask

    def _slice_attention_mask_decode(self, attn_mask: Any, layer_idx: int) -> Any:
        if attn_mask is None or self._last_prefill_orig_len is None:
            return attn_mask
        keep_idx_raw = self._layer_prefill_keep_indices.get(layer_idx)
        if keep_idx_raw is None:
            return attn_mask
        if isinstance(attn_mask, dict):
            return {k: self._slice_attention_mask_decode(v, layer_idx) for k, v in attn_mask.items()}
        if not torch.is_tensor(attn_mask):
            return attn_mask

        orig_len = self._last_prefill_orig_len
        if int(keep_idx_raw.numel()) == orig_len and not self.config.force_slice_at_r0:
            return attn_mask

        keep_idx = keep_idx_raw.to(attn_mask.device)
        kv_len = int(attn_mask.shape[-1])
        if kv_len >= orig_len:
            extra = torch.arange(orig_len, kv_len, dtype=torch.long, device=attn_mask.device)
            col_indices = torch.cat([keep_idx, extra])
            return attn_mask.index_select(-1, col_indices)
        return attn_mask

    def _apply_token_mask(
        self,
        attn_mask: Any,
        drop_indices: Any,
        q_len: int,
        kv_len: int,
        dtype: Any,
        device: Any,
        batch_size: int,
    ) -> Any:
        if drop_indices is None or drop_indices.numel() == 0:
            return attn_mask
        if isinstance(attn_mask, dict):
            return {
                k: self._apply_token_mask(v, drop_indices, q_len, kv_len, dtype, device, batch_size)
                for k, v in attn_mask.items()
            }
        if attn_mask is None:
            mask = _make_causal_additive_mask(q_len, kv_len, dtype=dtype, device=device, batch_size=batch_size)
        else:
            mask = attn_mask.clone()
        min_val = torch.finfo(mask.dtype).min
        valid_drops = drop_indices[drop_indices < mask.shape[-1]].to(mask.device)
        if valid_drops.numel() > 0:
            if mask.ndim == 4:
                mask[:, :, :, valid_drops] = min_val
            elif mask.ndim == 2:
                mask[:, valid_drops] = 0
        return mask

    def _resolve_pos_emb(self, self_attn: Any, hidden_states: Any, kwargs_dict: Dict[str, Any]) -> Any:
        pos_emb = kwargs_dict.get("position_embeddings")
        if pos_emb is not None or self.config.use_pre_rope:
            return pos_emb
        pos_ids = kwargs_dict.get("position_ids")
        if pos_ids is None:
            return None
        rotary = getattr(self.backbone, "rotary_emb", None) or getattr(self_attn, "rotary_emb", None)
        if callable(rotary):
            try:
                return rotary(hidden_states, pos_ids)
            except Exception:
                return None
        return None

    def _get_current_tap_indices(self, cur_seq_len: int, device: Any) -> Optional[Tuple[Any, Any, Any, bool]]:
        """Return ``(q_indices, k_indices, v_indices, is_full_row)`` in current sequence coordinates."""
        if self.config.mode == "inplace":
            if self._cur_vis_mask is None or self._cur_text_mask is None:
                return None
            vis_pos = torch.nonzero(self._cur_vis_mask, as_tuple=False).squeeze(-1)
            text_pos = torch.nonzero(self._cur_text_mask, as_tuple=False).squeeze(-1)
        else:
            if self._cur_active_vis_orig_indices is None or self._cur_text_mask is None:
                return None
            vis_pos = self._cur_active_vis_orig_indices
            text_pos = torch.nonzero(self._cur_text_mask, as_tuple=False).squeeze(-1)

        if vis_pos.numel() == 0:
            return None
        if text_pos.numel() == 0:
            text_pos = torch.tensor([cur_seq_len - 1], dtype=torch.long, device=device)

        if self.config.full_row_softmax and self.config.query_selector == "last_token":
            q_idx = text_pos[-1:]
            k_idx = torch.arange(cur_seq_len, dtype=torch.long, device=device)
            return q_idx, k_idx, vis_pos, True

        return text_pos, vis_pos, vis_pos, False

    def _finalize_prefill_stats(self) -> None:
        num_layers = len(self.backbone.layers)
        counts = list(self._step_layer_vis_counts)
        if len(counts) < num_layers:
            pad_val = counts[-1] if counts else self._n_init_vis
            counts.extend([pad_val] * (num_layers - len(counts)))
        avg_vis = sum(counts) / float(max(1, num_layers))
        avg_ret = avg_vis / float(max(1, self._n_init_vis)) if self._n_init_vis > 0 else 1.0
        final_vis = counts[-1] if counts else self._n_init_vis

        self.last_diagnostics = list(self._step_diagnostics)
        self.last_stats = {
            "adapter": self.adapter.name,
            "variant": self.config.variant,
            "mode": self.config.mode,
            "use_pre_rope": self.config.use_pre_rope,
            "use_query_denoising": self.config.use_query_denoising,
            "use_dynamic_budget": self.config.use_dynamic_budget,
            "gamma": self.config.gamma,
            "tau": self.config.tau,
            "beta": self.config.beta,
            "schedule_alpha": self.config.schedule_alpha,
            "checkpoints": list(self._active_checkpoints),
            "initial_visual_tokens": int(self._n_init_vis),
            "target_visual_tokens": int(self._t_target_step),
            "final_kept_visual_tokens": int(final_vis),
            "dropped_visual_tokens": int(self._n_init_vis - final_vis),
            "avg_visual_tokens": round(avg_vis, 2),
            "avg_retention_ratio": round(avg_ret, 4),
            "final_retention_ratio": round(final_vis / float(max(1, self._n_init_vis)), 4),
            "instruction_text_tokens": int(self._n_text_tokens),
            "orig_seq_len": int(self._step_orig_len or 0),
            "final_seq_len": int((self._step_orig_len or 0) - (self._n_init_vis - final_vis))
            if self.config.mode == "inplace"
            else int(self._step_orig_len or 0),
            "layer_visual_tokens": counts,
            "checkpoint_trace": list(self._step_checkpoint_trace),
            "total_side_channel_ms": round(self._step_side_channel_ms, 4),
        }

    def _install_hooks(self) -> None:
        num_layers = len(self.backbone.layers)

        # 1. Top-level pre-hook on model to detect visual tokens & user instruction text tokens on prefill.
        def _top_pre_hook(_module: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
            input_ids = kwargs.get("input_ids")
            if input_ids is None and len(args) > 0 and torch.is_tensor(args[0]) and args[0].dtype in (
                torch.int32,
                torch.int64,
            ):
                input_ids = args[0]
            if input_ids is not None and hasattr(input_ids, "shape") and input_ids.shape[-1] > 1:
                vis_idx = detect_visual_token_indices(
                    input_ids,
                    visual_token_ids=self.visual_token_ids,
                    default_image_length=self.default_image_length,
                )
                if vis_idx is not None:
                    self._detected_vis_indices = vis_idx
                    self._detected_text_indices = detect_instruction_text_indices(
                        input_ids,
                        vis_indices=vis_idx,
                        strip_boilerplate=self.config.strip_template_boilerplate,
                    )

        self._handles.append(self.model.register_forward_pre_hook(_top_pre_hook, with_kwargs=True))

        # 2. Decoder backbone pre-hook & post-hook for per-forward progressive state lifecycle.
        def _backbone_pre_hook(_module: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
            self._reset_step_state()
            if not self.config.enabled:
                return

            inputs_embeds = kwargs.get("inputs_embeds")
            input_ids = kwargs.get("input_ids")
            if input_ids is None and len(args) > 0 and torch.is_tensor(args[0]):
                input_ids = args[0]

            seq_len = None
            device = None
            if inputs_embeds is not None:
                seq_len = int(inputs_embeds.shape[1])
                device = inputs_embeds.device
            elif input_ids is not None:
                seq_len = int(input_ids.shape[1])
                device = input_ids.device

            if seq_len is None or seq_len <= 1 or device is None:
                return

            resolved = self._resolve_initial_indices(seq_len=seq_len, device=device)
            if resolved is None:
                return
            vis_tensor, text_tensor = resolved

            active_ckpts = [c for c in self.config.checkpoints if 1 <= int(c) < num_layers]
            if not active_ckpts:
                return

            self._step_orig_len = seq_len
            self._last_prefill_orig_len = seq_len
            self._layer_prefill_keep_indices = {}
            self._layer_prefill_drop_indices = {}

            self._active_checkpoints = active_ckpts
            self._tap_to_checkpoint_rank = {c - 1: (i, c) for i, c in enumerate(active_ckpts)}
            self._prune_to_checkpoint_rank = {c: (i, c) for i, c in enumerate(active_ckpts)}

            self._n_init_vis = int(vis_tensor.numel())
            self._n_text_tokens = int(text_tensor.numel())
            self._init_vis_orig_tensor = vis_tensor
            self._t_target_step = self.config.resolve_target_count(self._n_init_vis)

            self._cur_orig_indices = torch.arange(seq_len, dtype=torch.long, device=device)
            vis_mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
            vis_mask[vis_tensor] = True
            self._cur_vis_mask = vis_mask
            self._cur_active_vis_orig_indices = vis_tensor

            text_mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
            text_mask[text_tensor] = True
            self._cur_text_mask = text_mask

        def _backbone_post_hook(_module: Any, _inputs: Any, _output: Any) -> None:
            if self.config.enabled and self._step_orig_len is not None and self._step_orig_len > 1:
                self._finalize_prefill_stats()

        self._handles.append(self.backbone.register_forward_pre_hook(_backbone_pre_hook, with_kwargs=True))
        self._handles.append(self.backbone.register_forward_hook(_backbone_post_hook))

        # 3. Per-layer Q/K/V side-channel projection taps & progressive pruning hooks.
        for layer_idx, decoder_layer in enumerate(self.backbone.layers):
            self_attn = self.adapter.get_layer_attention_module(decoder_layer)
            qkv_projs = self.adapter.get_qkv_projections(self_attn)
            h_q, h_kv, d_k = self.adapter.get_attention_head_config(self.model, self_attn)

            if qkv_projs is not None:
                q_proj, k_proj, v_proj = qkv_projs

                def _make_q_hook(idx: int, n_hq: int, head_d: int):
                    def _q_hook(_mod: Any, _inp: Any, q_out: Any) -> None:
                        if (
                            not self.config.enabled
                            or self._step_orig_len is None
                            or idx not in self._tap_to_checkpoint_rank
                        ):
                            return
                        t0 = time.perf_counter()
                        bsz, cur_s, total_d = q_out.shape
                        tap = self._get_current_tap_indices(cur_s, q_out.device)
                        if tap is None:
                            return
                        q_idx, k_idx, _v_idx, is_full_row = tap
                        eff_d = head_d if (n_hq * head_d == total_d) else (total_d // n_hq)
                        q_sliced = q_out.detach().index_select(1, q_idx)
                        self._tapped_q = q_sliced.view(bsz, int(q_idx.numel()), n_hq, eff_d).transpose(1, 2)
                        self._tapped_q_indices = q_idx
                        self._tapped_k_indices = k_idx
                        self._tapped_seq_len = cur_s
                        self._tapped_full_row = is_full_row
                        self._step_side_channel_ms += (time.perf_counter() - t0) * 1000.0

                    return _q_hook

                def _make_k_hook(idx: int, n_hkv: int, head_d: int):
                    def _k_hook(_mod: Any, _inp: Any, k_out: Any) -> None:
                        if (
                            not self.config.enabled
                            or self._step_orig_len is None
                            or idx not in self._tap_to_checkpoint_rank
                        ):
                            return
                        t0 = time.perf_counter()
                        bsz, cur_s, total_d = k_out.shape
                        tap = self._get_current_tap_indices(cur_s, k_out.device)
                        if tap is None:
                            return
                        _q_idx, k_idx, _v_idx, _is_full = tap
                        eff_d = head_d if (n_hkv * head_d == total_d) else (total_d // n_hkv)
                        k_sliced = k_out.detach().index_select(1, k_idx)
                        self._tapped_k = k_sliced.view(bsz, int(k_idx.numel()), n_hkv, eff_d).transpose(1, 2)
                        self._step_side_channel_ms += (time.perf_counter() - t0) * 1000.0

                    return _k_hook

                def _make_v_hook(idx: int, n_hkv: int, head_d: int):
                    def _v_hook(_mod: Any, _inp: Any, v_out: Any) -> None:
                        if (
                            not self.config.enabled
                            or self._step_orig_len is None
                            or idx not in self._tap_to_checkpoint_rank
                        ):
                            return
                        t0 = time.perf_counter()
                        bsz, cur_s, total_d = v_out.shape
                        tap = self._get_current_tap_indices(cur_s, v_out.device)
                        if tap is None:
                            return
                        _q_idx, _k_idx, v_idx, _is_full = tap
                        eff_d = head_d if (n_hkv * head_d == total_d) else (total_d // n_hkv)
                        v_sliced = v_out.detach().index_select(1, v_idx)
                        self._tapped_v = v_sliced.view(bsz, int(v_idx.numel()), n_hkv, eff_d).transpose(1, 2)
                        self._step_side_channel_ms += (time.perf_counter() - t0) * 1000.0

                    return _v_hook

                self._handles.append(q_proj.register_forward_hook(_make_q_hook(layer_idx, h_q, d_k)))
                self._handles.append(k_proj.register_forward_hook(_make_k_hook(layer_idx, h_kv, d_k)))
                self._handles.append(v_proj.register_forward_hook(_make_v_hook(layer_idx, h_kv, d_k)))
            elif self_attn is not None:
                # Fallback for lightweight mock self_attn modules without explicit q_proj/k_proj/v_proj
                def _make_fallback_attn_pre_hook(idx: int, n_hq: int):
                    def _fallback_pre(mod: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
                        if (
                            not self.config.enabled
                            or self._step_orig_len is None
                            or idx not in self._tap_to_checkpoint_rank
                        ):
                            return
                        hs = args[0] if (len(args) > 0 and torch.is_tensor(args[0])) else kwargs.get("hidden_states")
                        if hs is None:
                            return
                        bsz, cur_s, total_d = hs.shape
                        tap = self._get_current_tap_indices(cur_s, hs.device)
                        if tap is None:
                            return
                        q_idx, k_idx, v_idx, is_full_row = tap
                        eff_h = n_hq if (total_d % n_hq == 0) else 1
                        eff_d = total_d // eff_h
                        self._tapped_q = (
                            hs.detach().index_select(1, q_idx).view(bsz, int(q_idx.numel()), eff_h, eff_d).transpose(1, 2)
                        )
                        self._tapped_k = (
                            hs.detach().index_select(1, k_idx).view(bsz, int(k_idx.numel()), eff_h, eff_d).transpose(1, 2)
                        )
                        self._tapped_v = (
                            hs.detach().index_select(1, v_idx).view(bsz, int(v_idx.numel()), eff_h, eff_d).transpose(1, 2)
                        )
                        self._tapped_q_indices = q_idx
                        self._tapped_k_indices = k_idx
                        self._tapped_seq_len = cur_s
                        self._tapped_full_row = is_full_row

                    return _fallback_pre

                self._handles.append(
                    self_attn.register_forward_pre_hook(_make_fallback_attn_pre_hook(layer_idx, h_q), with_kwargs=True)
                )

            def _make_layer_pre_hook(idx: int):
                def _layer_pre_hook(_mod: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]):
                    if not self.config.enabled:
                        return None

                    hs_in_args = len(args) > 0 and torch.is_tensor(args[0])
                    hidden_states = args[0] if hs_in_args else kwargs.get("hidden_states")
                    if hidden_states is None:
                        return None

                    batch_size, cur_seq_len = int(hidden_states.shape[0]), int(hidden_states.shape[1])
                    device = hidden_states.device
                    dtype = hidden_states.dtype

                    # --- Prefill Path ---
                    if self._step_orig_len is not None and self._step_orig_len > 1 and self._cur_orig_indices is not None:
                        orig_len = self._step_orig_len
                        pruned_this_layer = False

                        # Execute progressive checkpoint pruning before entering layer `idx`
                        if idx in self._prune_to_checkpoint_rank and self._tapped_q is not None:
                            t0 = time.perf_counter()
                            rank_idx, ckpt_layer = self._prune_to_checkpoint_rank[idx]
                            l_rem = len(self._active_checkpoints) - rank_idx

                            q_tap = self._tapped_q
                            k_tap = self._tapped_k
                            v_tap = self._tapped_v
                            q_idx = self._tapped_q_indices
                            k_idx = self._tapped_k_indices
                            tap_seq_len = self._tapped_seq_len
                            is_full_row = self._tapped_full_row

                            self._tapped_q = None
                            self._tapped_k = None
                            self._tapped_v = None

                            if not self.config.use_pre_rope and self._cur_layer_pos_emb is not None:
                                q_tap, k_tap = self.adapter.apply_rope_slice(
                                    q_tap,
                                    k_tap,
                                    self._cur_layer_pos_emb,
                                    q_idx,
                                    k_idx,
                                    tap_seq_len,
                                    model=self.model,
                                )

                            if self.config.mode == "inplace":
                                cur_vis_indices = torch.nonzero(self._cur_vis_mask, as_tuple=False).squeeze(-1)
                            else:
                                cur_vis_indices = self._cur_active_vis_orig_indices

                            precomputed_attn = None
                            k_for_step = k_tap
                            if is_full_row:
                                full_attn = _side_channel_cross_attention(q_tap, k_tap)  # [B, 1, tap_seq_len]
                                precomputed_attn = full_attn.index_select(-1, cur_vis_indices.to(full_attn.device))
                                k_for_step = k_tap.index_select(2, cur_vis_indices.to(k_tap.device))

                            pruned_hs, new_scores, _new_vis_idx, details = prune_visual_tokens_step(
                                hidden_states=hidden_states,
                                q_text_raw=q_tap,
                                k_vis_raw=k_for_step,
                                v_vis=v_tap,
                                prev_scores=self._prev_scores,
                                vis_indices=cur_vis_indices,
                                T_target=self._t_target_step,
                                L_rem=l_rem,
                                gamma=self.config.gamma,
                                tau=self.config.tau,
                                beta=self.config.beta,
                                eps=self.config.eps,
                                use_query_denoising=self.config.use_query_denoising,
                                query_quantile=self.config.query_quantile,
                                use_dynamic_budget=self.config.use_dynamic_budget,
                                schedule_alpha=self.config.schedule_alpha,
                                enforce_final_target=self.config.enforce_final_target,
                                precomputed_attn=precomputed_attn,
                                force_slice=self.config.force_slice_at_r0,
                                capture_diagnostics=self.config.capture_diagnostics,
                                return_details=True,
                            )
                            self._prev_scores = new_scores

                            if self.config.mode == "inplace":
                                step_keep = details["step_keep_indices"]
                                if int(step_keep.numel()) < cur_seq_len or self.config.force_slice_at_r0:
                                    hidden_states = pruned_hs
                                    cur_seq_len = int(hidden_states.shape[1])
                                    self._cur_orig_indices = self._cur_orig_indices.index_select(0, step_keep)
                                    self._cur_vis_mask = self._cur_vis_mask.index_select(0, step_keep)
                                    self._cur_text_mask = self._cur_text_mask.index_select(0, step_keep)
                                    pruned_this_layer = True
                            else:
                                # Mask mode: keep sequence length orig_len, update surviving visual subset
                                keep_local = details["keep_local_idx"]
                                self._cur_active_vis_orig_indices = cur_vis_indices.index_select(0, keep_local)

                            dt_ms = (time.perf_counter() - t0) * 1000.0
                            self._step_side_channel_ms += dt_ms
                            trace_item = {
                                "checkpoint_layer": ckpt_layer,
                                "L_rem": l_rem,
                                "N_before": details["N_before"],
                                "N_after": details["N_after"],
                                "pruned_P_l": details["P_l"],
                                "r_H": round(details["r_H"], 4),
                                "H_t_mean": round(details["H_t_mean"], 4),
                                "H_t_min": round(details["H_t_min"], 4),
                                "w_t_max": round(details["w_t_max"], 4),
                                "step_ms": round(dt_ms, 4),
                            }
                            self._step_checkpoint_trace.append(trace_item)
                            if self.config.capture_diagnostics:
                                diag_item = dict(trace_item)
                                for k_diag in ("H_t", "w_t", "a_bar", "v_norm", "attn_mean"):
                                    if k_diag in details:
                                        diag_item[k_diag] = details[k_diag]
                                if self.config.mode == "inplace" and self._init_vis_orig_tensor is not None:
                                    surv_orig = self._cur_orig_indices[self._cur_vis_mask]
                                    patch_mask = torch.isin(self._init_vis_orig_tensor, surv_orig).detach().cpu()
                                    diag_item["surviving_patch_mask"] = patch_mask
                                elif self.config.mode == "mask" and self._init_vis_orig_tensor is not None:
                                    patch_mask = (
                                        torch.isin(self._init_vis_orig_tensor, self._cur_active_vis_orig_indices)
                                        .detach()
                                        .cpu()
                                    )
                                    diag_item["surviving_patch_mask"] = patch_mask
                                self._step_diagnostics.append(diag_item)

                        # Record surviving visual token count entering layer `idx`
                        if self.config.mode == "inplace":
                            n_vis_here = int(self._cur_vis_mask.sum().item())
                            self._step_layer_vis_counts.append(n_vis_here)
                            self._layer_prefill_keep_indices[idx] = self._cur_orig_indices

                            need_slice = (
                                int(self._cur_orig_indices.numel()) < orig_len
                                or pruned_this_layer
                                or (self.config.force_slice_at_r0 and idx >= self._active_checkpoints[0])
                            )
                            if not need_slice:
                                if idx in self._tap_to_checkpoint_rank:
                                    self._cur_layer_pos_emb = self._resolve_pos_emb(
                                        self_attn, hidden_states, kwargs
                                    )
                                return None

                            new_args = list(args)
                            new_kwargs = dict(kwargs)
                            if pruned_this_layer:
                                if hs_in_args:
                                    new_args[0] = hidden_states
                                else:
                                    new_kwargs["hidden_states"] = hidden_states

                            keep_orig = self._cur_orig_indices
                            new_seq_len = int(keep_orig.numel())

                            if "position_ids" in new_kwargs and new_kwargs["position_ids"] is not None:
                                new_kwargs["position_ids"] = self.adapter.slice_position_ids(
                                    new_kwargs["position_ids"], keep_orig, orig_len
                                )
                            if "position_embeddings" in new_kwargs and new_kwargs["position_embeddings"] is not None:
                                new_kwargs["position_embeddings"] = self.adapter.slice_position_embeddings(
                                    new_kwargs["position_embeddings"], keep_orig, orig_len
                                )
                            if idx in self._tap_to_checkpoint_rank:
                                self._cur_layer_pos_emb = self._resolve_pos_emb(
                                    self_attn, hidden_states, new_kwargs
                                )

                            if "attention_mask" in new_kwargs and new_kwargs["attention_mask"] is not None:
                                new_kwargs["attention_mask"] = self._slice_attention_mask_prefill(
                                    new_kwargs["attention_mask"], keep_orig, orig_len
                                )

                            cache_pos = new_kwargs.get("cache_position")
                            if cache_pos is not None and torch.is_tensor(cache_pos) and cache_pos.shape[0] == orig_len:
                                new_kwargs["cache_position"] = cache_pos[:new_seq_len]

                            return tuple(new_args), new_kwargs

                        # Mask mode prefill path
                        n_vis_here = int(self._cur_active_vis_orig_indices.numel())
                        self._step_layer_vis_counts.append(n_vis_here)
                        if idx in self._tap_to_checkpoint_rank:
                            self._cur_layer_pos_emb = self._resolve_pos_emb(
                                self_attn, hidden_states, kwargs
                            )

                        all_vis_mask = self._cur_vis_mask.clone()
                        active_mask = torch.zeros(orig_len, dtype=torch.bool, device=device)
                        active_mask[self._cur_active_vis_orig_indices] = True
                        dropped_vis_mask = all_vis_mask & (~active_mask)
                        drop_indices = torch.nonzero(dropped_vis_mask, as_tuple=False).squeeze(-1)
                        self._layer_prefill_drop_indices[idx] = drop_indices

                        if drop_indices.numel() == 0:
                            return None
                        new_kwargs = dict(kwargs)
                        new_kwargs["attention_mask"] = self._apply_token_mask(
                            new_kwargs.get("attention_mask"),
                            drop_indices=drop_indices,
                            q_len=cur_seq_len,
                            kv_len=orig_len,
                            dtype=dtype,
                            device=device,
                            batch_size=batch_size,
                        )
                        return args, new_kwargs

                    # --- Decode Path (cur_seq_len == 1 with KV Cache) ---
                    if cur_seq_len == 1 and self._last_prefill_orig_len is not None:
                        if self.config.mode == "inplace":
                            if idx not in self._layer_prefill_keep_indices:
                                return None
                            if "attention_mask" in kwargs and kwargs["attention_mask"] is not None:
                                new_kwargs = dict(kwargs)
                                new_kwargs["attention_mask"] = self._slice_attention_mask_decode(
                                    new_kwargs["attention_mask"], layer_idx=idx
                                )
                                return args, new_kwargs
                            return None
                        else:
                            drop_idx = self._layer_prefill_drop_indices.get(idx)
                            if drop_idx is None or drop_idx.numel() == 0:
                                return None
                            new_kwargs = dict(kwargs)
                            attn_mask = new_kwargs.get("attention_mask")
                            kv_len = None
                            if torch.is_tensor(attn_mask):
                                kv_len = int(attn_mask.shape[-1])
                            else:
                                pkv = (
                                    new_kwargs.get("past_key_values")
                                    or new_kwargs.get("past_key_value")
                                    or new_kwargs.get("cache")
                                )
                                if pkv is not None and hasattr(pkv, "get_seq_length"):
                                    kv_len = int(pkv.get_seq_length(idx)) + 1
                            if kv_len is not None:
                                new_kwargs["attention_mask"] = self._apply_token_mask(
                                    attn_mask,
                                    drop_indices=drop_idx,
                                    q_len=1,
                                    kv_len=kv_len,
                                    dtype=dtype,
                                    device=device,
                                    batch_size=batch_size,
                                )
                                return args, new_kwargs

                    return None

                return _layer_pre_hook

            self._handles.append(
                decoder_layer.register_forward_pre_hook(_make_layer_pre_hook(layer_idx), with_kwargs=True)
            )


def attach_progressive_pruning(
    model: Any,
    config: Optional[Union[HybridPruningConfig, Dict[str, Any]]] = None,
    adapter: Optional[BaseVLMAdapter] = None,
) -> ProgressiveEntropyController:
    """Attach (or update) a ``ProgressiveEntropyController`` on a HuggingFace VLM.

    Automatically detaches any active legacy ``FastVController`` on ``model`` so both
    controllers never conflict on the same forward pass.
    """
    legacy_ctrl = getattr(model, "_fastv_controller", None)
    if legacy_ctrl is not None and hasattr(legacy_ctrl, "remove"):
        legacy_ctrl.remove()
        delattr(model, "_fastv_controller")

    existing = getattr(model, "_progressive_controller", None)
    if isinstance(existing, ProgressiveEntropyController) and adapter is None:
        existing.update_config(config)
        return existing
    if isinstance(existing, ProgressiveEntropyController):
        existing.remove()
    controller = ProgressiveEntropyController(model, config=config, adapter=adapter)
    model._progressive_controller = controller
    return controller


def set_progressive_config(
    model: Any,
    config: Optional[Union[HybridPruningConfig, Dict[str, Any]]],
) -> ProgressiveEntropyController:
    """Convenience alias for attaching or updating progressive hybrid pruning on ``model``."""
    return attach_progressive_pruning(model, config=config)


def disable_progressive_pruning(model: Any) -> None:
    """Disable progressive pruning on ``model`` (restores vanilla decoding while keeping hooks ready)."""
    existing = getattr(model, "_progressive_controller", None)
    if isinstance(existing, ProgressiveEntropyController):
        existing.disable()


def remove_progressive_pruning(model: Any) -> None:
    """Completely detach all progressive pruning hooks from ``model``."""
    existing = getattr(model, "_progressive_controller", None)
    if isinstance(existing, ProgressiveEntropyController):
        existing.remove()
        delattr(model, "_progressive_controller")


__all__ = [
    "ABLATION_VARIANTS",
    "DEFAULT_CHECKPOINTS",
    "HybridPruningConfig",
    "ProgressiveEntropyController",
    "attach_progressive_pruning",
    "calibrate_iso_flops_config",
    "compute_progressive_flops_ratio",
    "detect_instruction_text_indices",
    "disable_progressive_pruning",
    "prune_visual_tokens_step",
    "remove_progressive_pruning",
    "resolve_attention_backend",
    "set_progressive_config",
    "simulate_progressive_trajectory",
]
