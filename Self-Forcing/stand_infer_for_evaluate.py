import argparse
import json
import os
from typing import Dict, List, Optional

import torch
import torch.distributed as dist
from einops import rearrange
from omegaconf import OmegaConf
from torchvision.io import write_video
from tqdm import tqdm

from demo_utils.memory import DynamicSwapInstaller, get_cuda_free_memory_gb, gpu
from pipeline import CausalDiffusionInferencePipeline, CausalInferencePipeline
from utils.misc import set_seed


DIMENSION_TO_FOLDER = {
    "subject_consistency": "subject_consistency",
    "motion_smoothness": "subject_consistency",
    "dynamic_degree": "subject_consistency",
    "background_consistency": "scene",
    "scene": "scene",
    "aesthetic_quality": "overall_consistency",
    "imaging_quality": "overall_consistency",
    "overall_consistency": "overall_consistency",
    "object_class": "object_class",
    "multiple_objects": "multiple_objects",
    "color": "color",
    "spatial_relationship": "spatial_relationship",
    "temporal_style": "temporal_style",
    "human_action": "human_action",
    "temporal_flickering": "temporal_flickering",
    "appearance_style": "appearance_style",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Standard VBench inference for Self-Forcing."
    )
    parser.add_argument(
        "--config_path",
        type=str,
        default="configs/self_forcing_dmd.yaml",
        help="Path to the Self-Forcing config file.",
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default="checkpoints/self_forcing_dmd.pt",
        help="Path to the checkpoint file.",
    )
    parser.add_argument(
        "--vbench_full_info_path",
        type=str,
        default="../VBench/vbench/VBench_full_info.json",
        help="Path to VBench_full_info.json. Raw prompts are loaded from here by default.",
    )
    parser.add_argument(
        "--extended_prompt_path",
        type=str,
        default=None,
        help=(
            "Optional extended prompt file. If provided, the model will use these prompts "
            "for generation, but output filenames still use the raw standard VBench prompts."
        ),
    )
    parser.add_argument(
        "--output_folder",
        type=str,
        required=True,
        help="Folder to save videos using standard VBench naming.",
    )
    parser.add_argument(
        "--num_output_frames",
        type=int,
        default=21,
        help="Number of latent frames to generate.",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=5,
        help="Number of samples to generate for each VBench prompt.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base random seed. Each prompt uses a deterministic offset from this base seed.",
    )
    parser.add_argument(
        "--start_index",
        type=int,
        default=0,
        help="Inclusive prompt start index for partial generation / resume.",
    )
    parser.add_argument(
        "--end_index",
        type=int,
        default=-1,
        help="Exclusive prompt end index. Use -1 to process to the end.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=16,
        help="FPS used when saving output videos.",
    )
    parser.add_argument(
        "--use_ema",
        action="store_true",
        help="Whether to load the EMA generator weights.",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip a prompt when all expected output files already exist.",
    )
    return parser.parse_args()


def load_standard_prompt_entries(vbench_full_info_path: str) -> List[Dict]:
    with open(vbench_full_info_path, encoding="utf-8") as f:
        full_info = json.load(f)
    return full_info


def load_extended_prompts(extended_prompt_path: Optional[str]) -> Optional[List[str]]:
    if extended_prompt_path is None:
        return None
    with open(extended_prompt_path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


def init_distributed():
    if "LOCAL_RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        world_size = dist.get_world_size()
        rank = dist.get_rank()
    else:
        local_rank = 0
        world_size = 1
        rank = 0
        device = torch.device("cuda")
    return device, local_rank, rank, world_size


def build_pipeline(config_path: str, checkpoint_path: str, use_ema: bool, device: torch.device):
    config = OmegaConf.load(config_path)
    default_config = OmegaConf.load("configs/default_config.yaml")
    config = OmegaConf.merge(default_config, config)

    if hasattr(config, "denoising_step_list"):
        pipeline = CausalInferencePipeline(config, device=device)
    else:
        pipeline = CausalDiffusionInferencePipeline(config, device=device)

    if checkpoint_path:
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        weight_key = "generator_ema" if use_ema else "generator"
        pipeline.generator.load_state_dict(state_dict[weight_key])

    return pipeline.to(dtype=torch.bfloat16)


def get_storage_folder(dimensions: List[str]) -> str:
    folders = {DIMENSION_TO_FOLDER[dimension] for dimension in dimensions}
    assert len(folders) == 1, f"Dimensions mapped to multiple folders: {dimensions} -> {folders}"
    return next(iter(folders))


def expected_output_paths(output_folder: str, prompt: str, num_samples: int) -> List[str]:
    return [
        os.path.join(output_folder, f"{prompt}-{sample_idx}.mp4")
        for sample_idx in range(num_samples)
    ]


def main():
    args = parse_args()

    device, local_rank, rank, world_size = init_distributed()

    prompt_entries = load_standard_prompt_entries(args.vbench_full_info_path)
    raw_prompts = [entry["prompt_en"] for entry in prompt_entries]
    extended_prompts = load_extended_prompts(args.extended_prompt_path)
    if extended_prompts is not None:
        assert len(extended_prompts) == len(raw_prompts), (
            "Extended prompt file length must match the number of raw VBench prompts. "
            f"Got {len(extended_prompts)} vs {len(raw_prompts)}."
        )

    end_index = len(raw_prompts) if args.end_index == -1 else min(args.end_index, len(raw_prompts))
    assert 0 <= args.start_index < end_index <= len(raw_prompts), (
        f"Invalid prompt range: start_index={args.start_index}, end_index={args.end_index}, "
        f"num_prompts={len(raw_prompts)}."
    )

    if rank == 0:
        os.makedirs(args.output_folder, exist_ok=True)
        for folder_name in sorted(set(DIMENSION_TO_FOLDER.values())):
            os.makedirs(os.path.join(args.output_folder, folder_name), exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    print(f"Free VRAM {get_cuda_free_memory_gb(gpu)} GB")
    low_memory = get_cuda_free_memory_gb(gpu) < 40
    torch.set_grad_enabled(False)

    pipeline = build_pipeline(args.config_path, args.checkpoint_path, args.use_ema, device)
    if low_memory:
        DynamicSwapInstaller.install_model(pipeline.text_encoder, device=gpu)
    else:
        pipeline.text_encoder.to(device=gpu)
    pipeline.generator.to(device=gpu)
    pipeline.vae.to(device=gpu)

    if rank == 0:
        manifest_path = os.path.join(args.output_folder, "generation_manifest.json")
        manifest = {
            "config_path": args.config_path,
            "checkpoint_path": args.checkpoint_path,
            "vbench_full_info_path": args.vbench_full_info_path,
            "extended_prompt_path": args.extended_prompt_path,
            "num_output_frames": args.num_output_frames,
            "num_samples": args.num_samples,
            "fps": args.fps,
            "seed": args.seed,
            "start_index": args.start_index,
            "end_index": end_index,
            "use_ema": args.use_ema,
            "layout": "vbench_standard_dimension_folders",
            "dimension_to_folder": DIMENSION_TO_FOLDER,
        }
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)

    prompt_indices = list(range(args.start_index, end_index))
    prompt_indices = prompt_indices[rank::world_size]

    iterator = tqdm(prompt_indices, disable=(rank != 0))
    for idx in iterator:
        entry = prompt_entries[idx]
        raw_prompt = entry["prompt_en"]
        folder_name = get_storage_folder(entry["dimension"])
        target_dir = os.path.join(args.output_folder, folder_name)
        generation_prompt = extended_prompts[idx] if extended_prompts is not None else raw_prompt
        output_paths = expected_output_paths(target_dir, raw_prompt, args.num_samples)

        if args.skip_existing and all(os.path.exists(path) for path in output_paths):
            continue

        # Make each prompt deterministic so resume / chunked generation remains stable.
        set_seed(args.seed + idx)

        sampled_noise = torch.randn(
            [args.num_samples, args.num_output_frames, 16, 60, 104],
            device=device,
            dtype=torch.bfloat16,
        )

        video, _ = pipeline.inference(
            noise=sampled_noise,
            text_prompts=[generation_prompt] * args.num_samples,
            return_latents=True,
            initial_latent=None,
            low_memory=low_memory,
        )
        video = 255.0 * rearrange(video, "b t c h w -> b t h w c").cpu()
        pipeline.vae.model.clear_cache()

        for sample_idx, output_path in enumerate(output_paths):
            if args.skip_existing and os.path.exists(output_path):
                continue
            write_video(output_path, video[sample_idx], fps=args.fps)

    if dist.is_initialized():
        dist.barrier()


if __name__ == "__main__":
    main()
