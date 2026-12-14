"""FastV HuggingFace LLaVA Demo (modern transformers >=4.45 / 5.x compatible).

Runs LLaVA-1.5 with plug-and-play FastV visual token pruning via PyTorch hooks
(no vendored transformers fork required). Supports 4-bit/8-bit/fp16 loading,
KV-cache pruning, and optional side-by-side Vanilla vs FastV comparison.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from io import BytesIO

import requests
import torch
from PIL import Image
from transformers import TextStreamer

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from FastV import (
    ABLATION_VARIANTS,
    FastVConfig,
    HybridPruningConfig,
    compute_fastv_flops_ratio,
    compute_progressive_flops_ratio,
    load_vlm_model,
    prepare_vlm_inputs,
    resolve_handler,
)


def load_image(image_source: str) -> Image.Image:
    if image_source.startswith(("http://", "https://")):
        resp = requests.get(image_source, timeout=30)
        resp.raise_for_status()
        return Image.open(BytesIO(resp.content)).convert("RGB")
    return Image.open(image_source).convert("RGB")


def run_generation(
    model,
    processor,
    controller,
    inputs,
    fastv_cfg: FastVConfig | HybridPruningConfig,
    max_new_tokens: int,
    min_new_tokens: int,
    use_cache: bool,
    stream: bool = True,
):
    controller.update_config(fastv_cfg)
    streamer = TextStreamer(processor.tokenizer, skip_prompt=True) if stream else None

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            min_new_tokens=min_new_tokens,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=use_cache,
            streamer=streamer,
            return_dict_in_generate=True,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    peak_mem_gib = (
        torch.cuda.max_memory_allocated() / (1024 ** 3)
        if torch.cuda.is_available()
        else 0.0
    )
    prompt_len = int(inputs["input_ids"].shape[1])
    generated_ids = output.sequences[0, prompt_len:]
    num_tokens = int(generated_ids.shape[0])
    time_per_token = elapsed / max(1, num_tokens)
    decoded = processor.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    return {
        "text": decoded,
        "elapsed_s": elapsed,
        "num_tokens": num_tokens,
        "time_per_token_s": time_per_token,
        "peak_gpu_mem_gib": peak_mem_gib,
        "fastv_stats": dict(controller.last_stats),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FastV HuggingFace LLaVA Demo")
    parser.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="HF model ID (defaults to auto-selection via FASTV_MODEL_SIZE / GPU VRAM).",
    )
    parser.add_argument(
        "--quantization",
        type=str,
        default=os.environ.get("FASTV_QUANTIZATION", "4bit"),
        choices=["4bit", "8bit", "bf16", "fp16", "none"],
        help="Quantization / precision mode (default: 4bit).",
    )
    parser.add_argument(
        "--image",
        type=str,
        default="http://images.cocodataset.org/val2017/000000039769.jpg",
        help="Image URL or local file path.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="What are these? Describe the image in details",
        help="User prompt.",
    )
    parser.add_argument(
        "--fastv-k",
        type=int,
        default=int(os.environ.get("FASTV_K", "3")),
        help="Pruning layer K (default: 3).",
    )
    parser.add_argument(
        "--fastv-r",
        type=float,
        default=float(os.environ.get("FASTV_R", "0.75")),
        help="Visual token pruning ratio R in [0, 1] (default: 0.75).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="inplace",
        choices=["inplace", "mask"],
        help="FastV pruning mode (default: inplace).",
    )
    parser.add_argument(
        "--scorer",
        type=str,
        default="fastv_mean",
        help="Visual token importance scorer from FastV.scoring.SCORERS (default: fastv_mean).",
    )
    parser.add_argument(
        "--scorer-kwargs",
        type=str,
        default="{}",
        help="Optional JSON dict of keyword arguments passed to the scorer (e.g. weights/norm).",
    )
    parser.add_argument(
        "--progressive-variant",
        type=str,
        default=None,
        choices=[*ABLATION_VARIANTS],
        help=(
            "Enable Query-Weighted Progressive Entropy Pruning (EADP + FlowCut Hybrid) with one of "
            f"the 5 ablation variants: {list(ABLATION_VARIANTS)}."
        ),
    )
    parser.add_argument(
        "--keep-ratio",
        type=float,
        default=None,
        help="Target visual token retention ratio in [0, 1] for progressive pruning (defaults to 1 - fastv_r).",
    )
    parser.add_argument(
        "--checkpoints",
        type=str,
        default="2,4,6,8,12,16",
        help="Comma-separated 1-indexed checkpoint layers for progressive pruning (default: 2,4,6,8,12,16).",
    )
    parser.add_argument("--gamma", type=float, default=None, help="Override Value-norm exponent gamma.")
    parser.add_argument("--tau", type=float, default=None, help="Override query entropy temperature tau.")
    parser.add_argument("--beta", type=float, default=None, help="Override cumulative EMA decay beta.")
    parser.add_argument(
        "--attn-implementation",
        type=str,
        default=None,
        choices=["auto", "flash_attention_2", "sdpa", "eager"],
        help="Attention backend (defaults to 'auto' when --progressive-variant is active, else 'eager').",
    )
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--min-new-tokens", type=int, default=200)
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable KV cache (re-prunes visual tokens at every step like original paper).",
    )
    parser.add_argument(
        "--compare-baseline",
        action="store_true",
        default=os.environ.get("FASTV_COMPARE_BASELINE", "0") == "1",
        help="Run Vanilla decoding first and compare latency, memory, and FLOPs against FastV.",
    )
    parser.add_argument("--no-stream", action="store_true", help="Disable token streaming.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    gpu_memory_gib = (
        torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if torch.cuda.is_available()
        else 0.0
    )
    handler = resolve_handler(args.model_id)
    model_id = handler.resolve_model_id(
        model_id=args.model_id,
        requested_size=os.environ.get("FASTV_MODEL_SIZE", ""),
        gpu_memory_gib=gpu_memory_gib,
    )
    if torch.cuda.is_available():
        if args.quantization == "bf16" or (
            handler.name == "qwen2_vl"
            and args.quantization != "fp16"
            and torch.cuda.is_bf16_supported()
        ):
            dtype = torch.bfloat16
        else:
            dtype = torch.float16
    else:
        dtype = torch.float32
    use_cache = not args.no_cache
    use_progressive = args.progressive_variant is not None

    if use_progressive:
        ckpts = tuple(int(x.strip()) for x in args.checkpoints.split(",") if x.strip())
        keep_ratio = args.keep_ratio if args.keep_ratio is not None else max(0.0, 1.0 - float(args.fastv_r))
        overrides = {"mode": args.mode}
        if args.gamma is not None:
            overrides["gamma"] = args.gamma
        if args.tau is not None:
            overrides["tau"] = args.tau
        if args.beta is not None:
            overrides["beta"] = args.beta
        active_config: FastVConfig | HybridPruningConfig = HybridPruningConfig.from_variant(
            args.progressive_variant,
            keep_ratio=keep_ratio,
            checkpoints=ckpts,
            **overrides,
        )
        disabled_config: FastVConfig | HybridPruningConfig = HybridPruningConfig(enabled=False, keep_ratio=1.0)
        attn_impl = args.attn_implementation or "auto"
    else:
        scorer_kwargs = json.loads(args.scorer_kwargs) if args.scorer_kwargs else {}
        active_config = FastVConfig(
            use_fastv=True,
            fastv_k=args.fastv_k,
            fastv_r=args.fastv_r,
            mode=args.mode,
            scorer=args.scorer,
            scorer_kwargs=scorer_kwargs,
        )
        disabled_config = FastVConfig(use_fastv=False)
        attn_impl = args.attn_implementation or ("sdpa" if handler.name == "qwen2_vl" else "eager")

    print(
        f"Loading model: {model_id} (handler={handler.name}, quantization={args.quantization}, "
        f"dtype={dtype}, attn={attn_impl}, GPU={gpu_memory_gib:.2f} GiB)"
    )
    model, processor, controller = load_vlm_model(
        model_id=model_id,
        handler=handler,
        quantization=args.quantization,
        dtype=dtype,
        attn_implementation=attn_impl,
        fastv_config=None if use_progressive else active_config,
        progressive_config=active_config if use_progressive else None,
        device_map={"": "cuda:0"} if torch.cuda.is_available() else None,
    )

    raw_image = load_image(args.image)
    device = next(model.parameters()).device
    vis_ids = controller.adapter.get_visual_token_ids(model)
    image_token_id = int(vis_ids[0]) if vis_ids else 32000
    inputs, image_span = prepare_vlm_inputs(
        processor=processor,
        prompt=args.prompt,
        image=raw_image,
        device=device,
        dtype=dtype,
        handler=handler,
        image_token_index=image_token_id,
    )

    text_cfg = getattr(model.config, "text_config", model.config)
    num_layers = int(getattr(text_cfg, "num_hidden_layers", 32))
    hidden_size = int(getattr(text_cfg, "hidden_size", 4096))
    intermediate_size = int(getattr(text_cfg, "intermediate_size", 11008))
    img_len = image_span[1] if image_span else 576
    text_len = max(1, int(inputs["input_ids"].shape[1]) - img_len)

    flops_info = compute_fastv_flops_ratio(
        num_layers=num_layers,
        fastv_k=args.fastv_k,
        fastv_r=args.fastv_r,
        n_image_tokens=img_len,
        n_text_tokens=text_len,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        swiglu=(handler.name == "qwen2_vl"),
    )

    baseline_res = None
    if args.compare_baseline:
        print("\n----------------------------Vanilla Baseline-------------------------------")
        baseline_res = run_generation(
            model=model,
            processor=processor,
            controller=controller,
            inputs=inputs,
            fastv_cfg=disabled_config,
            max_new_tokens=args.max_new_tokens,
            min_new_tokens=args.min_new_tokens,
            use_cache=use_cache,
            stream=not args.no_stream,
        )
        print(f"Baseline Total time: {baseline_res['elapsed_s']:.3f}s")
        print(f"Baseline Time/token: {baseline_res['time_per_token_s']:.4f}s/token")
        print(f"Baseline Peak GPU memory: {baseline_res['peak_gpu_mem_gib']:.2f} GiB")

    header = "Progressive Entropy Pruning (EADP + FlowCut)" if use_progressive else "FastV"
    print(f"\n----------------------------{header}-------------------------------")
    print(active_config.to_dict())
    print(f"GPU memory: {gpu_memory_gib:.2f} GiB")
    print(f"Model: {model_id}")
    print(f"Detected image span: {image_span}")

    fastv_res = run_generation(
        model=model,
        processor=processor,
        controller=controller,
        inputs=inputs,
        fastv_cfg=active_config,
        max_new_tokens=args.max_new_tokens,
        min_new_tokens=args.min_new_tokens,
        use_cache=use_cache,
        stream=not args.no_stream,
    )

    if use_progressive and "layer_visual_tokens" in fastv_res["fastv_stats"]:
        flops_info = compute_progressive_flops_ratio(
            num_layers=num_layers,
            layer_visual_tokens=fastv_res["fastv_stats"]["layer_visual_tokens"],
            n_image_tokens=img_len,
            n_text_tokens=text_len,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            swiglu=(handler.name == "qwen2_vl"),
        )
    print(
        f"Theoretical FLOPs ratio: {flops_info['flops_ratio_pct']:.1f}% "
        f"(reduction: {flops_info['flops_reduction_pct']:.1f}%)"
    )

    print(f"Total time taken: {fastv_res['elapsed_s']:.4f} seconds")
    print(f"Time per token: {fastv_res['time_per_token_s']:.5f} seconds/token")
    print(f"Peak GPU memory: {fastv_res['peak_gpu_mem_gib']:.2f} GiB")
    if fastv_res["fastv_stats"]:
        print(f"FastV stats: {fastv_res['fastv_stats']}")
    if baseline_res is not None:
        speedup = baseline_res["elapsed_s"] / max(1e-6, fastv_res["elapsed_s"])
        mem_saved = baseline_res["peak_gpu_mem_gib"] - fastv_res["peak_gpu_mem_gib"]
        print(f"Speedup vs Vanilla: {speedup:.2f}x | Peak GPU memory delta: {mem_saved:+.2f} GiB")


if __name__ == "__main__":
    main()
