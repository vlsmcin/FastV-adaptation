"""Unit tests for Query-Weighted Progressive Entropy Pruning (EADP + FlowCut Hybrid).

Covers:
  * Pure-Python tests (run everywhere):
      - All 5 Ablation Ladder presets & HybridPruningConfig validation
      - System / chat-template boilerplate stripping (LLaVA, Qwen2.5-VL, interleaved)
      - Progressive layer-wise FLOPs & exact single-cut FastV equivalence
      - Iso-FLOPs budget calibration across 50%, 25%, and 10% retention targets
  * PyTorch tests (run automatically whenever torch is installed):
      - Pre-entropy Value-norm attention sink mitigation (gamma=1.0 vs gamma=0.0)
      - EADP query-side entropy denoising (soft tau & optional quantile mask)
      - FlowCut dynamic entropy budget P_l, EMA cumulative scoring, & multi-image index remap
      - ProgressiveEntropyController with real q_proj/k_proj/v_proj, GQA (H_q != H_kv),
        Qwen2-VL 3D M-RoPE preservation, FlashAttention-2 non-disruption, and per-layer
        DynamicCache multi-step decoding
      - keep_ratio=1.0 parity, progressive inplace-vs-mask equivalence, and all 5 variants
"""

from __future__ import annotations

import os
import sys
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from FastV import (
    ABLATION_VARIANTS,
    DEFAULT_CHECKPOINTS,
    HybridPruningConfig,
    attach_fastv,
    attach_progressive_pruning,
    calibrate_iso_flops_config,
    compute_fastv_flops_ratio,
    compute_progressive_flops_ratio,
    detect_instruction_text_indices,
    disable_progressive_pruning,
    prune_visual_tokens_step,
    remove_progressive_pruning,
    simulate_progressive_trajectory,
)

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TestProgressivePurePython(unittest.TestCase):
    def test_ablation_variant_presets_and_config_validation(self) -> None:
        self.assertEqual(
            ABLATION_VARIANTS,
            ("fastv", "flowcut_only", "eadp_only", "hybrid_raw", "hybrid_full"),
        )
        self.assertEqual(DEFAULT_CHECKPOINTS, (2, 4, 6, 8, 12, 16))

        c_fastv = HybridPruningConfig.from_variant("fastv", keep_ratio=0.25)
        self.assertEqual(c_fastv.checkpoints, (2,))
        self.assertFalse(c_fastv.use_pre_rope)
        self.assertFalse(c_fastv.use_query_denoising)
        self.assertFalse(c_fastv.use_dynamic_budget)
        self.assertEqual(c_fastv.gamma, 0.0)
        self.assertEqual(c_fastv.query_selector, "last_token")
        self.assertTrue(c_fastv.full_row_softmax)
        self.assertEqual(c_fastv.resolve_target_count(576), 144)

        c_flow = HybridPruningConfig.from_variant("flowcut_only", keep_ratio=0.5)
        self.assertEqual(c_flow.checkpoints, DEFAULT_CHECKPOINTS)
        self.assertFalse(c_flow.use_pre_rope)
        self.assertFalse(c_flow.use_query_denoising)
        self.assertTrue(c_flow.use_dynamic_budget)
        self.assertEqual(c_flow.gamma, 1.0)
        self.assertEqual(c_flow.beta, 0.5)

        c_eadp = HybridPruningConfig.from_variant("eadp_only", keep_ratio=0.1)
        self.assertEqual(c_eadp.checkpoints, (2,))
        self.assertTrue(c_eadp.use_query_denoising)
        self.assertFalse(c_eadp.use_dynamic_budget)
        self.assertEqual(c_eadp.gamma, 0.0)
        self.assertEqual(c_eadp.resolve_target_count(576), 58)

        c_raw = HybridPruningConfig.from_variant("hybrid_raw", keep_ratio=0.5)
        self.assertEqual(c_raw.checkpoints, DEFAULT_CHECKPOINTS)
        self.assertFalse(c_raw.use_pre_rope)
        self.assertEqual(c_raw.gamma, 0.0)
        self.assertTrue(c_raw.use_query_denoising)
        self.assertTrue(c_raw.use_dynamic_budget)

        c_full = HybridPruningConfig.from_variant("hybrid_full", keep_ratio=0.5)
        self.assertEqual(c_full.checkpoints, DEFAULT_CHECKPOINTS)
        self.assertTrue(c_full.use_pre_rope)
        self.assertEqual(c_full.gamma, 1.0)
        self.assertEqual(c_full.tau, 0.5)
        self.assertEqual(c_full.beta, 0.5)
        self.assertTrue(c_full.use_query_denoising)
        self.assertTrue(c_full.use_dynamic_budget)

        # Round-trip dict conversion
        reloaded = HybridPruningConfig.from_any(c_full.to_dict())
        self.assertEqual(reloaded, c_full)
        shorthand = HybridPruningConfig.from_any({"variant": "hybrid_full", "keep_ratio": 0.25})
        self.assertEqual(shorthand.keep_ratio, 0.25)
        self.assertTrue(shorthand.use_pre_rope)

        # Validation errors
        with self.assertRaises(ValueError):
            HybridPruningConfig(keep_ratio=1.5)
        with self.assertRaises(ValueError):
            HybridPruningConfig(tau=0.0)
        with self.assertRaises(ValueError):
            HybridPruningConfig(beta=-0.1)
        with self.assertRaises(ValueError):
            HybridPruningConfig(gamma=-1.0)
        with self.assertRaises(ValueError):
            HybridPruningConfig(checkpoints=(0, 2))
        with self.assertRaises(ValueError):
            HybridPruningConfig(query_quantile=0.0)
        with self.assertRaises(ValueError):
            HybridPruningConfig.from_variant("nonexistent_variant")

    def test_detect_instruction_text_indices_llava_qwen_and_interleaved(self) -> None:
        # 1. LLaVA prompt: [BOS, sys..., USER:] + [32000]*4 + [\n, q1, q2, q3] + [\n, A, SS, IST, ANT, :]
        llava_ids = (
            [1, 319, 13563, 3148, 1001, 29901]  # indices 0..5 (system + USER:)
            + [32000, 32000, 32000, 32000]      # indices 6..9 (visual)
            + [13, 5618, 526, 1438]             # index 10 is '\n', indices 11..13 are user question!
            + [13, 319, 1799, 9047, 13566, 29901]  # indices 14..19 ("\nASSISTANT:")
        )
        vis_llava = [6, 7, 8, 9]
        inst_llava = detect_instruction_text_indices(llava_ids, vis_llava, strip_boilerplate=True)
        self.assertEqual(inst_llava, [11, 12, 13])

        # 2. Qwen2.5-VL ChatML prompt:
        # [<|im_start|>, sys..., <|vision_start|>] + [151655]*3 + [<|vision_end|>, q1, q2] + [<|im_end|>, \n, <|im_start|>, assistant, \n]
        qwen_ids = (
            [151644, 8948, 198, 151645, 198, 151644, 872, 198, 151652]  # 0..8
            + [151655, 151655, 151655]                                  # 9..11 (visual)
            + [151653, 3838, 374]                                       # 12 is <|vision_end|>, 13..14 are question!
            + [151645, 198, 151644, 77091, 198]                         # 15..19 (<|im_end|>\n<|im_start|>assistant\n)
        )
        vis_qwen = [9, 10, 11]
        inst_qwen = detect_instruction_text_indices(qwen_ids, vis_qwen, strip_boilerplate=True)
        self.assertEqual(inst_qwen, [13, 14])

        # 3. Interleaved multi-image ChatML prompt
        interleaved_ids = [151644, 151652, 151655, 151655, 151653, 901, 151652, 151655, 151653, 902, 151645, 198]
        vis_inter = [2, 3, 7]
        inst_inter = detect_instruction_text_indices(interleaved_ids, vis_inter, strip_boilerplate=True)
        self.assertEqual(inst_inter, [5, 9])

        # 4. Short synthetic sequence without boilerplate falls back cleanly
        short_ids = [1, 2, 32000, 32000, 40, 41]
        self.assertEqual(detect_instruction_text_indices(short_ids, [2, 3]), [4, 5])

    def test_progressive_flops_matches_fastv_single_cut_and_monotonic(self) -> None:
        ref = compute_fastv_flops_ratio(
            num_layers=32,
            fastv_k=2,
            fastv_r=0.5,
            n_image_tokens=576,
            n_text_tokens=60,
            hidden_size=4096,
            intermediate_size=11008,
        )
        single_cut_layers = [576, 576] + [288] * 30
        prog = compute_progressive_flops_ratio(
            num_layers=32,
            layer_visual_tokens=single_cut_layers,
            n_image_tokens=576,
            n_text_tokens=60,
            hidden_size=4096,
            intermediate_size=11008,
        )
        self.assertAlmostEqual(ref["flops_ratio_pct"], prog["flops_ratio_pct"], places=7)
        self.assertAlmostEqual(ref["baseline_tflops"], prog["baseline_tflops"], places=7)

        traj = simulate_progressive_trajectory(
            num_layers=32,
            n_image_tokens=576,
            checkpoints=DEFAULT_CHECKPOINTS,
            t_target=144,
            r_h_profile=[0.85, 0.80, 0.72, 0.65, 0.55, 0.45],
            use_dynamic_budget=True,
        )
        self.assertEqual(len(traj), 32)
        self.assertEqual(traj[0], 576)
        self.assertEqual(traj[1], 576)
        # Non-increasing across all 32 layers and bounded below by t_target=144
        for a, b in zip(traj, traj[1:]):
            self.assertGreaterEqual(a, b)
        self.assertGreaterEqual(traj[-1], 144)

    def test_iso_flops_calibration_across_budgets(self) -> None:
        for budget in (0.50, 0.25, 0.10):
            base_full = HybridPruningConfig.from_variant("hybrid_full", keep_ratio=budget)
            cal_cfg, info = calibrate_iso_flops_config(
                base_full,
                target_keep_ratio=budget,
                num_layers=32,
                n_image_tokens=576,
                n_text_tokens=60,
                r_h_profile=0.78,
            )
            self.assertLess(abs(info["flops_ratio_pct"] - info["reference_flops_ratio_pct"]), 1.2)
            self.assertTrue(cal_cfg.use_pre_rope)
            self.assertEqual(cal_cfg.gamma, 1.0)


if HAS_TORCH:

    class _MockDynamicCache:
        def __init__(self):
            self._lengths: dict[int, int] = {}

        def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int):
            self._lengths[layer_idx] = self._lengths.get(layer_idx, 0) + int(key_states.shape[-2])
            return key_states, value_states

        def get_seq_length(self, layer_idx: int = 0) -> int:
            return self._lengths.get(layer_idx, 0)

    class _RealisticGQASelfAttn(nn.Module):
        """Realistic decoder self-attention with q_proj/k_proj/v_proj, GQA (H_q != H_kv), and RoPE."""

        def __init__(
            self,
            layer_idx: int,
            hidden_size: int = 32,
            num_heads: int = 4,
            num_kv_heads: int = 2,
            attn_impl: str = "flash_attention_2",
        ):
            super().__init__()
            self.layer_idx = layer_idx
            self.hidden_size = hidden_size
            self.num_heads = num_heads
            self.num_key_value_heads = num_kv_heads
            self.head_dim = hidden_size // num_heads
            self.q_proj = nn.Linear(hidden_size, num_heads * self.head_dim, bias=False)
            self.k_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False)
            self.v_proj = nn.Linear(hidden_size, num_kv_heads * self.head_dim, bias=False)
            self.o_proj = nn.Linear(num_heads * self.head_dim, hidden_size, bias=False)
            self.config = type(
                "_Cfg",
                (),
                {
                    "_attn_implementation": attn_impl,
                    "num_attention_heads": num_heads,
                    "num_key_value_heads": num_kv_heads,
                    "head_dim": self.head_dim,
                    "hidden_size": hidden_size,
                },
            )()
            self.seen_impls: list[str] = []
            self.seen_oa_flags: list[bool] = []
            self.seen_q_lens: list[int] = []
            self.seen_pos_ids: list[torch.Tensor] = []
            self.seen_mask_shapes: list[tuple[int, ...] | None] = []
            # Cached KV tensors so decode steps execute real attention against cached keys
            self._k_cache: torch.Tensor | None = None
            self._v_cache: torch.Tensor | None = None

        def reset_kv(self) -> None:
            self._k_cache = None
            self._v_cache = None

        @staticmethod
        def _rotate_half(x: torch.Tensor) -> torch.Tensor:
            half = x.shape[-1] // 2
            return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

        def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
            past_key_values: _MockDynamicCache | None = None,
            output_attentions: bool = False,
            **kwargs,
        ):
            self.seen_impls.append(self.config._attn_implementation)
            self.seen_oa_flags.append(bool(output_attentions))
            bsz, q_len, _ = hidden_states.shape
            self.seen_q_lens.append(q_len)
            self.seen_mask_shapes.append(tuple(attention_mask.shape) if attention_mask is not None else None)
            if position_ids is not None:
                assert position_ids.shape[-1] == q_len
                self.seen_pos_ids.append(position_ids.detach().clone())

            q = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

            if position_embeddings is not None:
                cos, sin = position_embeddings
                assert cos.shape[-2] == q_len
                if cos.ndim == 4 and cos.shape[0] == 3:
                    cos, sin = cos[0], sin[0]
                cos_u = cos.unsqueeze(1)
                sin_u = sin.unsqueeze(1)
                q = (q * cos_u) + (self._rotate_half(q) * sin_u)
                k = (k * cos_u) + (self._rotate_half(k) * sin_u)

            if past_key_values is not None:
                past_key_values.update(k, v, self.layer_idx)
                self._k_cache = k if self._k_cache is None else torch.cat([self._k_cache, k], dim=-2)
                self._v_cache = v if self._v_cache is None else torch.cat([self._v_cache, v], dim=-2)
                k_eff, v_eff = self._k_cache, self._v_cache
            else:
                k_eff, v_eff = k, v

            n_rep = self.num_heads // self.num_key_value_heads
            k_rep = k_eff.repeat_interleave(n_rep, dim=1)
            v_rep = v_eff.repeat_interleave(n_rep, dim=1)

            kv_len = int(k_rep.shape[-2])
            scores = torch.matmul(q, k_rep.transpose(-1, -2)) * (self.head_dim ** -0.5)
            if attention_mask is not None:
                if attention_mask.ndim == 4:
                    assert attention_mask.shape[-1] == kv_len
                    assert attention_mask.shape[-2] == q_len
                    scores = scores + attention_mask
                elif attention_mask.ndim == 2:
                    assert attention_mask.shape[-1] == kv_len
            elif q_len > 1:
                causal = torch.triu(
                    torch.full((q_len, kv_len), torch.finfo(scores.dtype).min, device=scores.device, dtype=scores.dtype),
                    diagonal=1,
                )
                scores = scores + causal.view(1, 1, q_len, kv_len)

            probs = torch.softmax(scores, dim=-1)
            attn_out = torch.matmul(probs, v_rep).transpose(1, 2).contiguous().view(bsz, q_len, self.hidden_size)
            return self.o_proj(attn_out)

    class _RealisticDecoderLayer(nn.Module):
        def __init__(self, layer_idx: int, hidden_size: int = 32, num_heads: int = 4, num_kv_heads: int = 2):
            super().__init__()
            self.input_layernorm = nn.LayerNorm(hidden_size)
            self.self_attn = _RealisticGQASelfAttn(layer_idx, hidden_size, num_heads, num_kv_heads)
            self.mlp = nn.Linear(hidden_size, hidden_size, bias=False)

        def forward(
            self,
            hidden_states: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
            past_key_values: _MockDynamicCache | None = None,
            cache_position: torch.Tensor | None = None,
            **kwargs,
        ):
            normed = self.input_layernorm(hidden_states)
            attn_out = self.self_attn(
                normed,
                attention_mask=attention_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
                past_key_values=past_key_values,
                **kwargs,
            )
            h = hidden_states + attn_out
            return h + 0.1 * torch.tanh(self.mlp(h))

    class _RealisticBackbone(nn.Module):
        def __init__(self, config: object, num_layers: int = 6, mrope: bool = False):
            super().__init__()
            self.config = config
            self.mrope = mrope
            self.layers = nn.ModuleList(
                [_RealisticDecoderLayer(i, hidden_size=32, num_heads=4, num_kv_heads=2) for i in range(num_layers)]
            )

        def forward(
            self,
            inputs_embeds: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            past_key_values: _MockDynamicCache | None = None,
            start_pos: int = 0,
        ):
            bsz, seq_len, _ = inputs_embeds.shape
            device = inputs_embeds.device
            head_dim = 8
            pos_1d = torch.arange(start_pos, start_pos + seq_len, device=device)
            angles = pos_1d.float().unsqueeze(-1) * (0.1 * torch.arange(1, head_dim + 1, device=device).float())
            cos_base = torch.cos(angles).unsqueeze(0).expand(bsz, seq_len, head_dim)
            sin_base = torch.sin(angles).unsqueeze(0).expand(bsz, seq_len, head_dim)

            if self.mrope:
                position_ids = pos_1d.view(1, 1, seq_len).expand(3, bsz, seq_len).clone()
                position_embeddings = (
                    cos_base.unsqueeze(0).expand(3, bsz, seq_len, head_dim).clone(),
                    sin_base.unsqueeze(0).expand(3, bsz, seq_len, head_dim).clone(),
                )
            else:
                position_ids = pos_1d.unsqueeze(0).expand(bsz, seq_len).clone()
                position_embeddings = (cos_base.clone(), sin_base.clone())

            cache_position = pos_1d.clone()
            hidden_states = inputs_embeds
            for layer in self.layers:
                hidden_states = layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings,
                    past_key_values=past_key_values,
                    cache_position=cache_position,
                )
            return hidden_states

    class _RealisticVLMWrapper(nn.Module):
        def __init__(self, num_layers: int = 6, mrope: bool = False):
            super().__init__()
            self.mrope = mrope
            model_type = "qwen2_5_vl" if mrope else "llava"
            self.config = type(
                "_ModelCfg",
                (),
                {
                    "num_hidden_layers": num_layers,
                    "model_type": model_type,
                    "image_token_index": 32000,
                    "image_token_id": 151655 if mrope else 32000,
                    "hidden_size": 32,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 8,
                    "rope_scaling": {"mrope_section": [1, 1, 2]},
                    "_attn_implementation": "flash_attention_2",
                },
            )()
            self.model = nn.Module()
            backbone = _RealisticBackbone(self.config, num_layers=num_layers, mrope=mrope)
            self.model.language_model = backbone
            self._backbone = backbone

        def reset_kv(self) -> None:
            for layer in self._backbone.layers:
                layer.self_attn.reset_kv()

        def forward(
            self,
            input_ids: torch.Tensor,
            inputs_embeds: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            past_key_values: _MockDynamicCache | None = None,
            start_pos: int = 0,
        ):
            return self._backbone(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                start_pos=start_pos,
            )

    class TestProgressiveTorchHooks(unittest.TestCase):
        def test_prune_step_value_norm_sink_mitigation(self) -> None:
            # 4 visual tokens at indices [1, 2, 3, 4]; token 0 in visual space is an attention sink
            # (huge key dot-product -> high raw attention, but near-zero Value vector norm 1e-4!).
            hidden_states = torch.randn(1, 7, 16)
            vis_indices = torch.tensor([1, 2, 3, 4], dtype=torch.long)

            q_text = torch.ones(1, 2, 2, 8)
            k_vis = torch.zeros(1, 2, 4, 8)
            k_vis[:, :, 0, :] = 3.0   # Sink token gets highest raw attention
            k_vis[:, :, 1, :] = 1.5   # True grounded visual token gets 2nd highest raw attention

            v_vis = torch.ones(1, 2, 4, 8)
            v_vis[:, :, 0, :] = 1e-4  # Sink token carries negligible semantic value!
            v_vis[:, :, 1, :] = 2.0   # Grounded token carries strong value representation

            # Without Value-norm pre-weighting (gamma=0.0): sink token 0 dominates!
            _, scores_no_v, _, det_no_v = prune_visual_tokens_step(
                hidden_states, q_text, k_vis, v_vis, None, vis_indices,
                T_target=1, L_rem=1, gamma=0.0, use_dynamic_budget=False, return_details=True,
            )
            self.assertEqual(det_no_v["keep_local_idx"].tolist(), [0])

            # With Value-norm sink mitigation (gamma=1.0): sink token 0 is suppressed, grounded token 1 wins!
            _, scores_with_v, new_vis, det_with_v = prune_visual_tokens_step(
                hidden_states, q_text, k_vis, v_vis, None, vis_indices,
                T_target=1, L_rem=1, gamma=1.0, use_dynamic_budget=False, return_details=True,
            )
            self.assertEqual(det_with_v["keep_local_idx"].tolist(), [1])
            self.assertEqual(new_vis.tolist(), [1])  # Remapped position in pruned sequence of length 4

        def test_prune_step_query_entropy_denoising_and_quantile(self) -> None:
            # 6 visual tokens; L=5 query tokens:
            # Query 0 (entity word): sharply localized on visual token 4 (very low entropy H_0)
            # Queries 1..4 (noisy function words): nearly uniform, slightly biased toward distractor token 0
            hidden_states = torch.randn(1, 10, 16)
            vis_indices = torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.long)

            k_vis = torch.eye(6, 8).unsqueeze(0).unsqueeze(0).expand(1, 2, 6, 8).clone()
            v_vis = torch.ones(1, 2, 6, 8)

            q_text = torch.zeros(1, 2, 5, 8)
            q_text[:, :, 0, 4] = 8.0   # Entity query -> sharp focus on visual token 4
            q_text[:, :, 1:, 0] = 0.7  # 4 noisy queries -> mild bias toward visual token 0

            # Without EADP query entropy denoising (FlowCut-only uniform query average): 4 noisy tokens outweigh 1 entity!
            _, _, _, det_uniform = prune_visual_tokens_step(
                hidden_states, q_text, k_vis, v_vis, None, vis_indices,
                T_target=1, L_rem=1, gamma=1.0, tau=0.25,
                use_query_denoising=False, use_dynamic_budget=False, return_details=True,
            )
            self.assertEqual(det_uniform["keep_local_idx"].tolist(), [0])

            # With EADP soft entropy denoising: low-entropy entity query 0 receives dominant weight -> keeps token 4!
            _, _, _, det_eadp = prune_visual_tokens_step(
                hidden_states, q_text, k_vis, v_vis, None, vis_indices,
                T_target=1, L_rem=1, gamma=1.0, tau=0.25,
                use_query_denoising=True, use_dynamic_budget=False,
                capture_diagnostics=True, return_details=True,
            )
            self.assertEqual(det_eadp["keep_local_idx"].tolist(), [4])
            self.assertGreater(float(det_eadp["w_t"][0, 0].item()), 0.70)

            # Optional quantile mask ablation (q=0.4 masks out the 3 highest-entropy noisy tokens before softmax)
            _, _, _, det_quant = prune_visual_tokens_step(
                hidden_states, q_text, k_vis, v_vis, None, vis_indices,
                T_target=1, L_rem=1, gamma=1.0, tau=0.5,
                use_query_denoising=True, query_quantile=0.4, use_dynamic_budget=False,
                capture_diagnostics=True, return_details=True,
            )
            self.assertEqual(det_quant["keep_local_idx"].tolist(), [4])
            self.assertEqual(int((det_quant["w_t"][0] == 0.0).sum().item()), 3)

        def test_prune_step_dynamic_budget_ema_and_multi_image_remap(self) -> None:
            # Interleaved multi-image visual indices: [2, 3, 4, 5] and [8, 9, 10, 11] (N_l = 8)
            hidden_states = torch.randn(1, 14, 16)
            vis_indices = torch.tensor([2, 3, 4, 5, 8, 9, 10, 11], dtype=torch.long)
            pos_3d = torch.arange(14).view(1, 1, 14).expand(3, 1, 14).clone()

            # Case A: Perfectly uniform keys/values -> r_H = 1.0 -> P_l = 0 (waits to prune!)
            q_u = torch.ones(1, 2, 3, 8)
            k_u = torch.ones(1, 2, 8, 8)
            v_u = torch.ones(1, 2, 8, 8)
            hs_u, _, vis_u, det_u = prune_visual_tokens_step(
                hidden_states, q_u, k_u, v_u, None, vis_indices,
                T_target=2, L_rem=2, return_details=True,
            )
            self.assertEqual(det_u["P_l"], 0)
            self.assertEqual(hs_u.shape[1], 14)
            self.assertEqual(vis_u.tolist(), vis_indices.tolist())

            # Case B: Sharply localized on visual index 1 (seq pos 3) and 6 (seq pos 10) -> r_H << 1 -> P_l > 0
            k_sharp = torch.zeros(1, 2, 8, 8)
            k_sharp[:, :, 1, 0] = 20.0
            k_sharp[:, :, 6, 0] = 19.5
            q_sharp = torch.zeros(1, 2, 3, 8)
            q_sharp[:, :, :, 0] = 5.0
            prev_scores = torch.tensor([[0.0, 0.4, 0.0, 0.0, 0.9, 0.0, 0.4, 0.0]])  # EMA boosts local idx 4 (seq pos 8)

            hs_p, sc_p, new_vis, det_p = prune_visual_tokens_step(
                hidden_states, q_sharp, k_sharp, v_u, prev_scores, vis_indices,
                T_target=4, L_rem=1, beta=0.8, position_ids=pos_3d, return_details=True,
            )
            self.assertGreater(det_p["P_l"], 0)
            self.assertEqual(int(new_vis.numel()), 8 - det_p["P_l"])
            # Verify remapped new_vis_indices strictly point to the surviving visual vectors in pruned hidden_states!
            kept_orig_seq_vis = vis_indices[det_p["keep_local_idx"]]
            self.assertTrue(torch.equal(hs_p[:, new_vis, :], hidden_states[:, kept_orig_seq_vis, :]))
            # Verify 3D M-RoPE position_ids were sliced in sync (preserving original spatial IDs!)
            self.assertEqual(det_p["position_ids"].shape[-1], hs_p.shape[1])
            self.assertTrue(torch.equal(det_p["position_ids"][0, 0, new_vis], kept_orig_seq_vis))

        def test_progressive_controller_flash_attn_preserved_gqa_mrope_and_kv_cache(self) -> None:
            torch.manual_seed(7)
            model = _RealisticVLMWrapper(num_layers=6, mrope=True)
            cfg = HybridPruningConfig(
                enabled=True,
                variant="hybrid_full",
                checkpoints=(1, 3, 5),
                keep_ratio=0.25,
                schedule_alpha=2.5,
                capture_diagnostics=True,
            )
            ctrl = attach_progressive_pruning(model, cfg)

            # 3 prefix + 8 visual (151655) + 4 instruction + 5 Qwen ChatML trailer = 20 tokens
            input_ids = torch.tensor(
                [[151644, 872, 151652] + [151655] * 8 + [151653, 101, 102, 103] + [151645, 198, 151644, 77091, 198]]
            )
            embeds = torch.randn(1, 20, 32)
            embeds[:, 5, :] *= 5.0  # Salient visual patch ensures non-uniform localization (r_H < 1)
            mask_2d = torch.ones(1, 20, dtype=torch.long)
            cache = _MockDynamicCache()

            out = model(input_ids=input_ids, inputs_embeds=embeds, attention_mask=mask_2d, past_key_values=cache)
            stats = ctrl.last_stats

            # 1. Boilerplate stripping isolated only [101, 102, 103] (3 instruction tokens)
            self.assertEqual(stats["instruction_text_tokens"], 3)
            self.assertEqual(stats["checkpoints"], [1, 3, 5])
            self.assertLess(stats["final_kept_visual_tokens"], 8)
            self.assertGreaterEqual(stats["final_kept_visual_tokens"], 2)

            # 2. FlashAttention-2 was NEVER switched to eager and output_attentions was NEVER True!
            for layer in model._backbone.layers:
                self.assertEqual(layer.self_attn.seen_impls[-1], "flash_attention_2")
                self.assertFalse(any(layer.self_attn.seen_oa_flags))

            # 3. Monotonically non-increasing sequence & KV-cache lengths across layers 0..5
            layer_vis = stats["layer_visual_tokens"]
            self.assertEqual(len(layer_vis), 6)
            for l_idx in range(6):
                expected_seq = 12 + layer_vis[l_idx]  # 12 non-visual + surviving visual
                self.assertEqual(cache.get_seq_length(l_idx), expected_seq)
            self.assertEqual(out.shape[1], 12 + layer_vis[-1])

            # 4. Original 3D M-RoPE position_ids preserved (final token still has original position_id == 19!)
            last_layer_pos_ids = model._backbone.layers[-1].self_attn.seen_pos_ids[-1]
            self.assertEqual(tuple(last_layer_pos_ids.shape), (3, 1, 12 + layer_vis[-1]))
            self.assertEqual(int(last_layer_pos_ids[0, 0, -1].item()), 19)

            # 5. Multi-step autoregressive decoding (cur_seq_len == 1) with progressive per-layer KV lengths
            for step in range(1, 4):
                dec_ids = torch.tensor([[500 + step]])
                dec_embeds = torch.randn(1, 1, 32)
                dec_mask_2d = torch.ones(1, 20 + step, dtype=torch.long)
                dec_out = model(
                    input_ids=dec_ids,
                    inputs_embeds=dec_embeds,
                    attention_mask=dec_mask_2d,
                    past_key_values=cache,
                    start_pos=19 + step,
                )
                self.assertEqual(tuple(dec_out.shape), (1, 1, 32))
                for l_idx in range(6):
                    expected_kv = 12 + layer_vis[l_idx] + step
                    self.assertEqual(cache.get_seq_length(l_idx), expected_kv)
                    self.assertEqual(model._backbone.layers[l_idx].self_attn.seen_mask_shapes[-1], (1, expected_kv))

        def test_progressive_r0_parity_inplace_vs_mask_equivalence_and_all_5_variants(self) -> None:
            torch.manual_seed(42)
            model = _RealisticVLMWrapper(num_layers=5, mrope=False)
            input_ids = torch.tensor([[1, 2] + [32000] * 8 + [10, 11, 12]])
            embeds = torch.randn(1, 13, 32)
            embeds[:, 4, :] *= 5.0  # Salient visual patch ensures deterministic progressive pruning
            causal_4d = torch.triu(torch.full((13, 13), torch.finfo(embeds.dtype).min), diagonal=1).view(1, 1, 13, 13)

            # 1. Vanilla reference
            vanilla_out = model(input_ids=input_ids, inputs_embeds=embeds, attention_mask=causal_4d)

            # 2. keep_ratio=1.0 with force_slice_at_r0=True exercises full progressive slicing and matches vanilla!
            attach_progressive_pruning(
                model,
                HybridPruningConfig(
                    enabled=True,
                    checkpoints=(1, 2, 4),
                    keep_ratio=1.0,
                    force_slice_at_r0=True,
                ),
            )
            r0_out = model(input_ids=input_ids, inputs_embeds=embeds, attention_mask=causal_4d)
            self.assertTrue(torch.allclose(vanilla_out, r0_out, atol=1e-5))

            # 3. Progressive multi-checkpoint inplace vs mask exact equivalence on final token representation!
            attach_progressive_pruning(
                model,
                HybridPruningConfig(
                    enabled=True,
                    checkpoints=(1, 2, 4),
                    keep_ratio=0.25,
                    schedule_alpha=2.5,
                    mode="inplace",
                ),
            )
            inplace_out = model(input_ids=input_ids, inputs_embeds=embeds, attention_mask=causal_4d)
            self.assertLess(inplace_out.shape[1], 13)

            attach_progressive_pruning(
                model,
                HybridPruningConfig(
                    enabled=True,
                    checkpoints=(1, 2, 4),
                    keep_ratio=0.25,
                    schedule_alpha=2.5,
                    mode="mask",
                ),
            )
            mask_out = model(input_ids=input_ids, inputs_embeds=embeds, attention_mask=causal_4d)
            self.assertEqual(mask_out.shape[1], 13)
            self.assertTrue(torch.allclose(inplace_out[:, -1, :], mask_out[:, -1, :], atol=1e-5))

            # 4. All 5 canonical Ablation Ladder variants execute cleanly end-to-end
            for var_name in ABLATION_VARIANTS:
                ctrl = attach_progressive_pruning(
                    model,
                    HybridPruningConfig.from_variant(var_name, keep_ratio=0.5, checkpoints=(1, 2, 4)),
                )
                out_v = model(input_ids=input_ids, inputs_embeds=embeds)
                self.assertEqual(out_v.shape[0], 1)
                self.assertEqual(ctrl.last_stats["variant"], var_name)
                self.assertGreaterEqual(len(ctrl.last_stats["checkpoint_trace"]), 1)

            # 5. Controller mutual exclusivity & clean detachment
            disable_progressive_pruning(model)
            self.assertTrue(torch.allclose(vanilla_out, model(input_ids=input_ids, inputs_embeds=embeds, attention_mask=causal_4d), atol=1e-5))
            attach_fastv(model, {"use_fastv": False})
            self.assertFalse(hasattr(model, "_progressive_controller"))
            self.assertTrue(hasattr(model, "_fastv_controller"))
            attach_progressive_pruning(model, HybridPruningConfig.from_variant("hybrid_full"))
            self.assertFalse(hasattr(model, "_fastv_controller"))
            remove_progressive_pruning(model)
            self.assertFalse(hasattr(model, "_progressive_controller"))


if __name__ == "__main__":
    unittest.main()
