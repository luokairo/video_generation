import argparse
import csv
import math
import os
import re
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", os.path.join(tempfile.gettempdir(), "xdg-cache"))

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
from einops import rearrange
from torch.utils.data import DataLoader, SequentialSampler, Subset
from torch.utils.data.distributed import DistributedSampler
from torchvision import transforms
from torchvision.io import write_video
from tqdm import tqdm


def parse_prompt_indices(value):
    if not value:
        return None

    indices = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            start, end = item.split("-", 1)
            start, end = int(start), int(end)
            if end < start:
                raise ValueError(f"Invalid prompt index range: {item}")
            indices.extend(range(start, end + 1))
        else:
            indices.append(int(item))
    return indices


def slugify(value, max_len=80):
    value = re.sub(r"[^a-zA-Z0-9._-]+", "_", value.strip())
    value = value.strip("._")
    return value[:max_len] if value else "prompt"


def build_dataset(args):
    from utils.dataset import TextDataset, TextImagePairDataset

    if args.i2v:
        transform = transforms.Compose(
            [
                transforms.Resize((480, 832)),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )
        dataset = TextImagePairDataset(args.data_path, transform=transform)
    else:
        dataset = TextDataset(
            prompt_path=args.data_path,
            extended_prompt_path=args.extended_prompt_path,
        )

    selected_indices = parse_prompt_indices(args.prompt_indices)
    if selected_indices is not None:
        bad = [idx for idx in selected_indices if idx < 0 or idx >= len(dataset)]
        if bad:
            raise ValueError(f"Prompt indices out of range: {bad[:10]}")
        dataset = Subset(dataset, selected_indices)
    elif args.max_prompts is not None:
        dataset = Subset(dataset, list(range(min(args.max_prompts, len(dataset)))))

    return dataset


def get_chunk_ranges(num_latents, chunk_size, independent_first_frame, latent_to_pixel_stride, num_pixel_frames):
    latent_ranges = []
    start = 0
    if independent_first_frame and num_latents > 0:
        latent_ranges.append((0, 1))
        start = 1

    while start < num_latents:
        end = min(start + chunk_size, num_latents)
        latent_ranges.append((start, end))
        start = end

    chunk_ranges = []
    for chunk_idx, (latent_start, latent_end) in enumerate(latent_ranges):
        if latent_start == 0:
            pixel_start = 0
        else:
            pixel_start = 1 + (latent_start - 1) * latent_to_pixel_stride

        pixel_end = 1 + (latent_end - 1) * latent_to_pixel_stride
        pixel_end = min(pixel_end, num_pixel_frames)
        chunk_ranges.append(
            {
                "chunk_idx": chunk_idx,
                "latent_start": latent_start,
                "latent_end": latent_end,
                "pixel_start": pixel_start,
                "pixel_end": pixel_end,
            }
        )

    return chunk_ranges


def find_chunk_for_target_frame(target_frame, chunk_ranges):
    for chunk in chunk_ranges:
        if chunk["pixel_start"] <= target_frame < chunk["pixel_end"]:
            return chunk
    return chunk_ranges[-1]


def load_raft_model(model_name, weights_name, checkpoint_path, device):
    from torchvision.models.optical_flow import (
        Raft_Large_Weights,
        Raft_Small_Weights,
        raft_large,
        raft_small,
    )

    if model_name == "large":
        model_fn = raft_large
        weights_enum = Raft_Large_Weights
    else:
        model_fn = raft_small
        weights_enum = Raft_Small_Weights

    if weights_name == "default":
        weights = weights_enum.DEFAULT
    elif weights_name == "none":
        weights = None
    else:
        weights = weights_enum[weights_name]

    model = model_fn(weights=weights, progress=True)
    if checkpoint_path:
        state_dict = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(state_dict)

    model = model.to(device).eval()
    transform = weights.transforms() if weights is not None else None
    return model, transform


def estimate_flows(frames_uint8, raft_model, raft_transform, device, batch_size):
    frames = frames_uint8.permute(0, 3, 1, 2).float().div(255.0)
    flows = []
    for start in tqdm(range(0, frames.shape[0] - 1, batch_size), desc="RAFT flow"):
        end = min(start + batch_size, frames.shape[0] - 1)
        image1 = frames[start:end].to(device)
        image2 = frames[start + 1 : end + 1].to(device)

        if raft_transform is not None:
            image1, image2 = raft_transform(image1, image2)
        else:
            image1 = image1.mul(2).sub(1).contiguous()
            image2 = image2.mul(2).sub(1).contiguous()

        with torch.inference_mode():
            pred = raft_model(image1, image2)[-1]
        flows.append(pred.detach().cpu())

    return torch.cat(flows, dim=0)


def compute_pair_stats(flows, chunk_ranges):
    pair_stats = []
    magnitudes = torch.linalg.vector_norm(flows, dim=1)

    for pair_idx in range(flows.shape[0]):
        mag = magnitudes[pair_idx]
        flow = flows[pair_idx]
        chunk = find_chunk_for_target_frame(pair_idx + 1, chunk_ranges)
        is_boundary = chunk["chunk_idx"] > 0 and pair_idx + 1 == chunk["pixel_start"]
        quantiles = torch.quantile(mag.flatten(), torch.tensor([0.5, 0.9, 0.95]))
        pair_stats.append(
            {
                "pair_idx": pair_idx,
                "frame0": pair_idx,
                "frame1": pair_idx + 1,
                "target_chunk": chunk["chunk_idx"],
                "is_chunk_boundary": is_boundary,
                "mean_magnitude": float(mag.mean()),
                "median_magnitude": float(quantiles[0]),
                "p90_magnitude": float(quantiles[1]),
                "p95_magnitude": float(quantiles[2]),
                "max_magnitude": float(mag.max()),
                "mean_u": float(flow[0].mean()),
                "mean_v": float(flow[1].mean()),
            }
        )

    return pair_stats, magnitudes


def compute_chunk_stats(pair_stats, chunk_ranges):
    rows = []
    for chunk in chunk_ranges:
        chunk_pairs = [row for row in pair_stats if row["target_chunk"] == chunk["chunk_idx"]]
        intra_pairs = [row for row in chunk_pairs if not row["is_chunk_boundary"]]
        boundary_pairs = [row for row in chunk_pairs if row["is_chunk_boundary"]]

        def mean_or_nan(rows_for_mean, key):
            if not rows_for_mean:
                return float("nan")
            return float(np.mean([row[key] for row in rows_for_mean]))

        rows.append(
            {
                **chunk,
                "num_flow_pairs": len(chunk_pairs),
                "mean_magnitude": mean_or_nan(chunk_pairs, "mean_magnitude"),
                "intra_mean_magnitude": mean_or_nan(intra_pairs, "mean_magnitude"),
                "boundary_mean_magnitude": mean_or_nan(boundary_pairs, "mean_magnitude"),
                "p90_magnitude": mean_or_nan(chunk_pairs, "p90_magnitude"),
                "max_magnitude": max([row["max_magnitude"] for row in chunk_pairs], default=float("nan")),
            }
        )
    return rows


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def flow_to_rgb(flow, clip_mag):
    flow_np = flow.permute(1, 2, 0).numpy()
    mag, angle = cv2.cartToPolar(flow_np[..., 0], flow_np[..., 1], angleInDegrees=True)
    hsv = np.zeros((*mag.shape, 3), dtype=np.uint8)
    hsv[..., 0] = (angle / 2).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(mag / max(clip_mag, 1e-6) * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def save_summary_plot(path, pair_stats, chunk_stats, chunk_ranges):
    pair_idx = [row["pair_idx"] for row in pair_stats]
    mean_mag = [row["mean_magnitude"] for row in pair_stats]
    p90_mag = [row["p90_magnitude"] for row in pair_stats]

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), constrained_layout=True)
    for ax in axes[:2]:
        for chunk in chunk_ranges:
            ax.axvspan(
                max(0, chunk["pixel_start"] - 1),
                max(0, chunk["pixel_end"] - 1),
                alpha=0.08 if chunk["chunk_idx"] % 2 == 0 else 0.14,
                color="tab:blue",
            )
            if chunk["chunk_idx"] > 0:
                ax.axvline(chunk["pixel_start"] - 1, linestyle="--", color="black", linewidth=0.8, alpha=0.5)

    axes[0].plot(pair_idx, mean_mag, marker="o", linewidth=1.5)
    axes[0].set_title("Mean RAFT Flow Magnitude Per Pixel-Frame Pair")
    axes[0].set_xlabel("Flow pair index: frame i -> i+1")
    axes[0].set_ylabel("Mean magnitude (px)")
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(pair_idx, p90_mag, marker="o", linewidth=1.5, color="tab:orange")
    axes[1].set_title("P90 RAFT Flow Magnitude Per Pixel-Frame Pair")
    axes[1].set_xlabel("Flow pair index: frame i -> i+1")
    axes[1].set_ylabel("P90 magnitude (px)")
    axes[1].grid(True, alpha=0.25)

    chunk_ids = [row["chunk_idx"] for row in chunk_stats]
    intra = [row["intra_mean_magnitude"] for row in chunk_stats]
    boundary = [row["boundary_mean_magnitude"] for row in chunk_stats]
    axes[2].bar([idx - 0.18 for idx in chunk_ids], intra, width=0.36, label="intra chunk")
    axes[2].bar([idx + 0.18 for idx in chunk_ids], boundary, width=0.36, label="boundary into chunk")
    axes[2].set_title("Chunk-Level Mean Flow")
    axes[2].set_xlabel("Latent chunk index")
    axes[2].set_ylabel("Mean magnitude (px)")
    axes[2].set_xticks(chunk_ids)
    axes[2].legend()
    axes[2].grid(True, axis="y", alpha=0.25)

    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_chunk_magnitude_grid(path, magnitudes, chunk_stats, chunk_ranges):
    cols = min(4, len(chunk_ranges))
    rows = math.ceil(len(chunk_ranges) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.4 * cols, 3.7 * rows), squeeze=False, constrained_layout=True)
    vmax = float(torch.quantile(magnitudes.flatten(), 0.95))

    for idx, chunk in enumerate(chunk_ranges):
        ax = axes[idx // cols][idx % cols]
        pair_indices = [
            pair_idx
            for pair_idx in range(magnitudes.shape[0])
            if find_chunk_for_target_frame(pair_idx + 1, chunk_ranges)["chunk_idx"] == chunk["chunk_idx"]
        ]
        if pair_indices:
            mean_map = magnitudes[pair_indices].mean(dim=0).numpy()
            ax.imshow(mean_map, cmap="magma", vmin=0, vmax=max(vmax, 1e-6))
        ax.set_title(
            f"chunk {chunk['chunk_idx']} | latent [{chunk['latent_start']},{chunk['latent_end']})\n"
            f"pixel [{chunk['pixel_start']},{chunk['pixel_end']}) | mean {chunk_stats[idx]['mean_magnitude']:.2f}"
        )
        ax.axis("off")

    for idx in range(len(chunk_ranges), rows * cols):
        axes[idx // cols][idx % cols].axis("off")

    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_chunk_contact_sheets(output_dir, flows, chunk_ranges, pair_stats, max_cols=4):
    clip_mag = float(torch.quantile(torch.linalg.vector_norm(flows, dim=1).flatten(), 0.95))
    pair_by_idx = {row["pair_idx"]: row for row in pair_stats}

    for chunk in chunk_ranges:
        pair_indices = [
            pair_idx
            for pair_idx in range(flows.shape[0])
            if find_chunk_for_target_frame(pair_idx + 1, chunk_ranges)["chunk_idx"] == chunk["chunk_idx"]
        ]
        if not pair_indices:
            continue

        cols = min(max_cols, len(pair_indices))
        rows = math.ceil(len(pair_indices) / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 3.3 * rows), squeeze=False, constrained_layout=True)

        for grid_idx, pair_idx in enumerate(pair_indices):
            ax = axes[grid_idx // cols][grid_idx % cols]
            ax.imshow(flow_to_rgb(flows[pair_idx], clip_mag))
            row = pair_by_idx[pair_idx]
            boundary_label = " boundary" if row["is_chunk_boundary"] else ""
            ax.set_title(
                f"{pair_idx}->{pair_idx + 1}{boundary_label}\n"
                f"mean {row['mean_magnitude']:.2f} | p90 {row['p90_magnitude']:.2f}"
            )
            ax.axis("off")

        for grid_idx in range(len(pair_indices), rows * cols):
            axes[grid_idx // cols][grid_idx % cols].axis("off")

        fig.savefig(output_dir / f"chunk_{chunk['chunk_idx']:02d}_flow_contact.png", dpi=160)
        plt.close(fig)


def analyze_video(entry, args, raft_model, raft_transform, raft_device, local_rank):
    frames_payload = torch.load(entry["frames_path"], map_location="cpu")
    frames_uint8 = frames_payload["frames"]
    output_dir = Path(entry["analysis_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    flows = estimate_flows(
        frames_uint8=frames_uint8,
        raft_model=raft_model,
        raft_transform=raft_transform,
        device=raft_device,
        batch_size=args.flow_batch_size,
    )

    chunk_ranges = get_chunk_ranges(
        num_latents=entry["num_latents"],
        chunk_size=entry["chunk_size"],
        independent_first_frame=entry["independent_first_frame"],
        latent_to_pixel_stride=args.latent_to_pixel_stride,
        num_pixel_frames=frames_uint8.shape[0],
    )
    pair_stats, magnitudes = compute_pair_stats(flows, chunk_ranges)
    chunk_stats = compute_chunk_stats(pair_stats, chunk_ranges)

    write_csv(output_dir / "per_pair_flow_stats.csv", pair_stats)
    write_csv(output_dir / "per_chunk_flow_stats.csv", chunk_stats)
    save_summary_plot(output_dir / "flow_summary.png", pair_stats, chunk_stats, chunk_ranges)
    save_chunk_magnitude_grid(output_dir / "chunk_mean_magnitude_grid.png", magnitudes, chunk_stats, chunk_ranges)
    save_chunk_contact_sheets(output_dir, flows, chunk_ranges, pair_stats)

    if args.save_all_flow_frames:
        frame_dir = output_dir / "flow_rgb_frames"
        frame_dir.mkdir(parents=True, exist_ok=True)
        clip_mag = float(torch.quantile(torch.linalg.vector_norm(flows, dim=1).flatten(), 0.95))
        for pair_idx in range(flows.shape[0]):
            rgb = flow_to_rgb(flows[pair_idx], clip_mag)
            cv2.imwrite(str(frame_dir / f"flow_{pair_idx:03d}_{pair_idx + 1:03d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    metadata = {
        "prompt": entry["prompt"],
        "video_path": entry["video_path"],
        "num_pixel_frames": int(frames_uint8.shape[0]),
        "num_latent_frames": int(entry["num_latents"]),
        "chunk_size": int(entry["chunk_size"]),
        "latent_to_pixel_stride": int(args.latent_to_pixel_stride),
    }
    with open(output_dir / "metadata.txt", "w", encoding="utf-8") as handle:
        for key, value in metadata.items():
            handle.write(f"{key}: {value}\n")

    if not args.keep_frame_tensors:
        os.remove(entry["frames_path"])

    if local_rank == 0:
        print(f"Saved RAFT analysis to {output_dir}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, required=True, help="Path to the config file")
    parser.add_argument("--checkpoint_path", type=str, help="Path to the checkpoint file")
    parser.add_argument("--data_path", type=str, required=True, help="Path to the prompt dataset")
    parser.add_argument("--extended_prompt_path", type=str, help="Path to the extended prompt")
    parser.add_argument("--output_folder", type=str, required=True, help="Output folder")
    parser.add_argument("--num_output_frames", type=int, default=21, help="Number of latent frames to generate")
    parser.add_argument("--i2v", action="store_true", help="Whether to perform I2V")
    parser.add_argument("--use_ema", action="store_true", help="Whether to use EMA parameters")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--num_samples", type=int, default=1, help="Number of samples per prompt")
    parser.add_argument("--save_with_index", action="store_true", help="Save videos using prompt index")

    parser.add_argument("--prompt_indices", type=str, help="Comma-separated prompt ids/ranges, e.g. 0,4,10-12")
    parser.add_argument("--max_prompts", type=int, help="Analyze the first N prompts if prompt_indices is not set")
    parser.add_argument("--chunk_size", type=int, help="Override latent chunk size; defaults to config num_frame_per_block")
    parser.add_argument("--latent_to_pixel_stride", type=int, default=4, help="WAN VAE temporal stride")

    parser.add_argument("--raft_model", choices=["large", "small"], default="large")
    parser.add_argument("--raft_weights", type=str, default="default", help="default, none, or a torchvision RAFT weight enum name")
    parser.add_argument("--raft_checkpoint", type=str, help="Optional local RAFT state_dict checkpoint")
    parser.add_argument("--raft_device", type=str, default="cuda", help="cuda, cpu, or cuda:N")
    parser.add_argument("--flow_batch_size", type=int, default=2, help="RAFT frame-pair batch size")
    parser.add_argument("--keep_frame_tensors", action="store_true", help="Keep temporary uint8 frame tensors")
    parser.add_argument("--save_all_flow_frames", action="store_true", help="Also save every pairwise flow RGB image")
    return parser.parse_args()


def main():
    args = parse_args()

    from demo_utils.memory import DynamicSwapInstaller, get_cuda_free_memory_gb, gpu
    from omegaconf import OmegaConf
    from pipeline import CausalDiffusionInferencePipeline, CausalInferencePipeline
    from utils.misc import set_seed

    if "LOCAL_RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        set_seed(args.seed + local_rank)
    else:
        local_rank = 0
        device = torch.device("cuda")
        set_seed(args.seed)

    print(f"Free VRAM {get_cuda_free_memory_gb(gpu)} GB")
    low_memory = get_cuda_free_memory_gb(gpu) < 40
    torch.set_grad_enabled(False)

    config = OmegaConf.load(args.config_path)
    default_config = OmegaConf.load("configs/default_config.yaml")
    config = OmegaConf.merge(default_config, config)
    chunk_size = args.chunk_size or getattr(config, "num_frame_per_block", 1)

    if hasattr(config, "denoising_step_list"):
        pipeline = CausalInferencePipeline(config, device=device)
    else:
        pipeline = CausalDiffusionInferencePipeline(config, device=device)

    if args.checkpoint_path:
        state_dict = torch.load(args.checkpoint_path, map_location="cpu")
        key = "generator_ema" if args.use_ema else "generator"
        pipeline.generator.load_state_dict(state_dict[key])
        del state_dict

    pipeline = pipeline.to(dtype=torch.bfloat16)
    if low_memory:
        DynamicSwapInstaller.install_model(pipeline.text_encoder, device=gpu)
    else:
        pipeline.text_encoder.to(device=gpu)
    pipeline.generator.to(device=gpu)
    pipeline.vae.to(device=gpu)

    dataset = build_dataset(args)
    print(f"Number of prompts selected on this run: {len(dataset)}")

    if dist.is_initialized():
        sampler = DistributedSampler(dataset, shuffle=False, drop_last=False)
    else:
        sampler = SequentialSampler(dataset)
    dataloader = DataLoader(dataset, batch_size=1, sampler=sampler, num_workers=0, drop_last=False)

    if local_rank == 0:
        os.makedirs(args.output_folder, exist_ok=True)
        os.makedirs(os.path.join(args.output_folder, "frame_tensors"), exist_ok=True)
    if dist.is_initialized():
        dist.barrier()

    analysis_entries = []
    for _, batch_data in tqdm(enumerate(dataloader), disable=(local_rank != 0)):
        idx = batch_data["idx"].item()
        batch = batch_data if isinstance(batch_data, dict) else batch_data[0]

        if args.i2v:
            prompt = batch["prompts"][0]
            prompts = [prompt] * args.num_samples
            image = batch["image"].squeeze(0).unsqueeze(0).unsqueeze(2).to(device=device, dtype=torch.bfloat16)
            initial_latent = pipeline.vae.encode_to_latent(image).to(device=device, dtype=torch.bfloat16)
            initial_latent = initial_latent.repeat(args.num_samples, 1, 1, 1, 1)
            sampled_noise = torch.randn(
                [args.num_samples, args.num_output_frames - 1, 16, 60, 104],
                device=device,
                dtype=torch.bfloat16,
            )
        else:
            prompt = batch["prompts"][0]
            extended_prompt = batch["extended_prompts"][0] if "extended_prompts" in batch else None
            prompts = [extended_prompt or prompt] * args.num_samples
            initial_latent = None
            sampled_noise = torch.randn(
                [args.num_samples, args.num_output_frames, 16, 60, 104],
                device=device,
                dtype=torch.bfloat16,
            )

        if isinstance(pipeline, CausalInferencePipeline):
            video, latents = pipeline.inference(
                noise=sampled_noise,
                text_prompts=prompts,
                return_latents=True,
                initial_latent=initial_latent,
                low_memory=low_memory,
            )
        else:
            video, latents = pipeline.inference(
                noise=sampled_noise,
                text_prompts=prompts,
                return_latents=True,
                initial_latent=initial_latent,
            )

        video = rearrange(video, "b t c h w -> b t h w c").cpu()
        video_uint8 = video.mul(255.0).clamp(0, 255).to(torch.uint8)
        pipeline.vae.model.clear_cache()

        model_name = "ema" if args.use_ema else "regular"
        for seed_idx in range(args.num_samples):
            if args.save_with_index:
                stem = f"{idx}-{seed_idx}_{model_name}"
            else:
                stem = f"{slugify(prompt)}-{seed_idx}"

            output_path = os.path.join(args.output_folder, f"{stem}.mp4")
            write_video(output_path, video_uint8[seed_idx], fps=16)

            frames_path = os.path.join(args.output_folder, "frame_tensors", f"{stem}.pt")
            torch.save(
                {
                    "frames": video_uint8[seed_idx],
                    "prompt": prompt,
                    "video_path": output_path,
                },
                frames_path,
            )

            analysis_entries.append(
                {
                    "prompt": prompt,
                    "video_path": output_path,
                    "frames_path": frames_path,
                    "analysis_dir": os.path.join(args.output_folder, "raft_analysis", stem),
                    "num_latents": int(latents.shape[1]),
                    "chunk_size": int(chunk_size),
                    "independent_first_frame": bool(getattr(config, "independent_first_frame", False)) and initial_latent is None,
                }
            )

        del sampled_noise, latents, video, video_uint8
        if initial_latent is not None:
            del initial_latent
        torch.cuda.empty_cache()

    del pipeline
    torch.cuda.empty_cache()
    if dist.is_initialized():
        dist.barrier()

    if args.raft_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("RAFT device is CUDA but torch.cuda.is_available() is False")
    raft_device = torch.device(args.raft_device)
    raft_model, raft_transform = load_raft_model(
        model_name=args.raft_model,
        weights_name=args.raft_weights,
        checkpoint_path=args.raft_checkpoint,
        device=raft_device,
    )

    for entry in analysis_entries:
        analyze_video(entry, args, raft_model, raft_transform, raft_device, local_rank)

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
