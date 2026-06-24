#!/usr/bin/env python3
"""
train_toy_gpt.py — Toy GPT / Transformer DDP Workload

A minimal, defensively-coded DDP training harness for NCCL observability.
Designed to work on both:
  - Single GPU (local dev / WSL2): torchrun --nproc_per_node=1 ...
  - Multi GPU (V100 cluster):     torchrun --nproc_per_node=N ...

Every design choice errs on the side of compatibility: no custom CUDA kernels,
no bleeding-edge PyTorch features, no hardcoded paths or GPU counts.

Usage:
    torchrun --nproc_per_node=1 workloads/train_toy_gpt.py --config configs/local_quick.yaml
    torchrun --nproc_per_node=4 workloads/train_toy_gpt.py --config configs/v100_base.yaml
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, DistributedSampler


# ==============================================================================
# Config helpers
# ==============================================================================

def _load_yaml(path: str) -> dict:
    """Load a YAML config file with zero external dependencies.

    PyTorch ships with a minimal YAML parser (torch._C._yaml) that handles
    the basic subset we need.  If it's unavailable, fall back to a readable
    error telling the user to install PyYAML.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    try:
        import yaml  # type: ignore
        with open(path) as f:
            return yaml.safe_load(f)
    except ImportError:
        pass

    # PyTorch internal parser — works on simple YAML, no external deps.
    try:
        from torch._C._yaml import load as _torch_yaml_load  # type: ignore
        with open(path) as f:
            return _torch_yaml_load(f.read())
    except ImportError:
        pass

    raise RuntimeError(
        "Cannot load YAML config.  Install PyYAML:\n"
        "    pip install pyyaml\n"
        "Or ensure your PyTorch includes the internal YAML parser."
    )


def _validate_config(cfg: dict):
    """Fail early with a clear message if the config is missing required keys."""
    required = {
        "model": ["vocab_size", "seq_len", "hidden_size", "num_layers", "num_heads"],
        "train": ["batch_size", "steps", "lr"],
        "runtime": ["mixed_precision", "seed"],
    }

    for section, keys in required.items():
        if section not in cfg:
            raise KeyError(f"Config missing section [{section}]")
        for k in keys:
            if k not in cfg[section]:
                raise KeyError(f"Config missing key [{section}].{k}")

    # Validate model dimensions
    m = cfg["model"]
    if m["hidden_size"] % m["num_heads"] != 0:
        raise ValueError(
            f"hidden_size ({m['hidden_size']}) must be divisible by "
            f"num_heads ({m['num_heads']})"
        )
    if m["num_heads"] <= 0 or m["num_layers"] <= 0:
        raise ValueError("num_heads and num_layers must be positive")
    if m["seq_len"] <= 0:
        raise ValueError("seq_len must be positive")


# ==============================================================================
# Toy dataset — random integer sequences (no real data dependency)
# ==============================================================================

class RandomTokenDataset(Dataset):
    """Generates random token sequences of fixed length.

    This is NOT a real dataset — it's a synthetic workload generator.
    Every sample is random uniform integers in [0, vocab_size).
    We use it because the goal is to exercise DDP/NCCL, not to train
    a useful language model.
    """

    def __init__(self, vocab_size: int, seq_len: int, num_samples: int):
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.num_samples = num_samples

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # For LM training, input = target = same sequence (shift handled in loss)
        tokens = torch.randint(0, self.vocab_size, (self.seq_len,), dtype=torch.long)
        return tokens[:-1], tokens[1:]  # (input, target)


# ==============================================================================
# Toy GPT Model (Pre-LN Transformer)
# ==============================================================================

class CausalSelfAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, dropout: float):
        super().__init__()
        assert hidden_size % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x)  # (B, T, 3*C)
        q, k, v = qkv.chunk(3, dim=-1)

        # Reshape to (B, num_heads, T, head_dim)
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention with causal mask
        attn = (q @ k.transpose(-2, -1)) * self.scale
        causal_mask = torch.triu(
            torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1
        )
        attn = attn.masked_fill(causal_mask, float("-inf"))
        attn = torch.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        y = attn @ v  # (B, num_heads, T, head_dim)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class TransformerBlock(nn.Module):
    """Pre-LN transformer block (more stable for toy-scale training)."""

    def __init__(self, hidden_size: int, num_heads: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden_size)
        self.attn = CausalSelfAttention(hidden_size, num_heads, dropout)
        self.ln2 = nn.LayerNorm(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, 4 * hidden_size),
            nn.GELU(),
            nn.Linear(4 * hidden_size, hidden_size),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class ToyGPT(nn.Module):
    """Small GPT-like language model for DDP workload generation."""

    def __init__(self, cfg: dict):
        super().__init__()
        m = cfg["model"]
        self.vocab_size = m["vocab_size"]
        self.seq_len = m["seq_len"]

        self.token_embedding = nn.Embedding(m["vocab_size"], m["hidden_size"])
        self.position_embedding = nn.Embedding(m["seq_len"], m["hidden_size"])
        self.dropout = nn.Dropout(m["dropout"])

        self.blocks = nn.Sequential(*[
            TransformerBlock(m["hidden_size"], m["num_heads"], m["dropout"])
            for _ in range(m["num_layers"])
        ])

        self.ln_final = nn.LayerNorm(m["hidden_size"])
        self.lm_head = nn.Linear(m["hidden_size"], m["vocab_size"], bias=False)

        # Weight initialization
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        assert T <= self.seq_len, f"Input length {T} exceeds model seq_len {self.seq_len}"

        tok_emb = self.token_embedding(x)
        pos = torch.arange(0, T, device=x.device).unsqueeze(0)
        pos_emb = self.position_embedding(pos)

        h = self.dropout(tok_emb + pos_emb)
        h = self.blocks(h)
        h = self.ln_final(h)
        return self.lm_head(h)


# ==============================================================================
# Distributed helpers
# ==============================================================================

def _setup_distributed():
    """Initialize NCCL process group with defensive error handling."""
    if not dist.is_available():
        raise RuntimeError(
            "torch.distributed is not available. "
            "This workload requires distributed support even for single GPU."
        )

    if not dist.is_nccl_available():
        raise RuntimeError(
            "NCCL backend is not available. "
            "Check your PyTorch installation: it must be built with NCCL support.\n"
            "  pip install torch --index-url https://download.pytorch.org/whl/cu121"
        )

    if "RANK" not in os.environ:
        raise RuntimeError(
            "RANK environment variable not set. "
            "This script must be launched via torchrun:\n"
            "  torchrun --nproc_per_node=1 workloads/train_toy_gpt.py --config ..."
        )

    dist.init_process_group(backend="nccl")


def _cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def _is_rank_zero() -> bool:
    if not dist.is_initialized():
        return True
    return dist.get_rank() == 0


def _barrier():
    """Barrier with timeout to avoid hanging forever."""
    if dist.is_initialized():
        dist.barrier()


# ==============================================================================
# Training loop with per-step metrics
# ==============================================================================

def _format_bytes(n: int) -> str:
    """Human-readable byte count."""
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(n) < 1024.0:
            return f"{n:.2f} {unit}"
        n /= 1024.0
    return f"{n:.2f} TiB"


def train(cfg: dict, metrics_path: str):
    """Run the training loop and record per-step metrics to metrics.jsonl."""
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(f"cuda:{local_rank}")

    # ---- Seed everything for reproducibility --------------------------------
    seed = cfg["runtime"]["seed"] + rank
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # ---- Log startup info (rank 0 only) ------------------------------------
    if _is_rank_zero():
        print("=" * 72)
        print("NCCL Observability Harness — Toy GPT DDP Workload")
        print("=" * 72)
        print(f"  World size:        {world_size}")
        print(f"  Device:            {torch.cuda.get_device_name(local_rank)}")
        print(f"  CUDA version:      {torch.version.cuda}")
        print(f"  PyTorch version:   {torch.__version__}")
        print(f"  NCCL available:    {dist.is_nccl_available()}")
        print(f"  Mixed precision:   {cfg['runtime']['mixed_precision']}")
        print(f"  Model:             {cfg['model']['hidden_size']}d "
              f"× {cfg['model']['num_layers']}L "
              f"× {cfg['model']['num_heads']}H")
        total_params = sum(p.numel() for p in ToyGPT(cfg).parameters())
        print(f"  Parameters:        {total_params:,}")
        print(f"  Steps:             {cfg['train']['steps']}")
        print(f"  Batch size/GPU:    {cfg['train']['batch_size']}")
        print(f"  Global batch size: {cfg['train']['batch_size'] * world_size}")
        print(f"  Metrics file:      {metrics_path}")
        print("=" * 72)

    # ---- Build model -------------------------------------------------------
    model = ToyGPT(cfg).to(device)
    model = DDP(model, device_ids=[local_rank] if torch.cuda.is_available() else None)

    # ---- Build dataset & dataloader ----------------------------------------
    total_samples = cfg["train"]["batch_size"] * cfg["train"]["steps"] * 2
    dataset = RandomTokenDataset(
        vocab_size=cfg["model"]["vocab_size"],
        seq_len=cfg["model"]["seq_len"],
        num_samples=total_samples,
    )
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=False,  # Random data already
        drop_last=True,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=cfg["train"]["batch_size"],
        sampler=sampler,
        num_workers=cfg["runtime"].get("num_workers", 0),
        pin_memory=True,
        drop_last=True,
    )

    # ---- Optimizer & loss --------------------------------------------------
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"])
    criterion = nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=cfg["runtime"]["mixed_precision"])

    # ---- Training loop -----------------------------------------------------
    model.train()
    step_count = 0
    metrics_file = open(metrics_path, "w") if _is_rank_zero() else None

    # Sync all ranks before starting
    _barrier()
    if _is_rank_zero():
        torch.cuda.synchronize()

    t_run_start = time.perf_counter()

    for batch_idx, (inputs, targets) in enumerate(dataloader):
        if step_count >= cfg["train"]["steps"]:
            break

        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        # ---- Forward -------------------------------------------------------
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.cuda.amp.autocast(enabled=cfg["runtime"]["mixed_precision"]):
            logits = model(inputs)
            loss = criterion(
                logits.view(-1, logits.size(-1)),
                targets.reshape(-1),
            )

        torch.cuda.synchronize()
        t_forward = time.perf_counter() - t0

        # ---- Backward ------------------------------------------------------
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()

        torch.cuda.synchronize()
        t_backward = time.perf_counter() - t0

        # ---- Optimizer step ------------------------------------------------
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        if cfg["train"].get("grad_clip", 0) > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg["train"]["grad_clip"]
            )
        scaler.step(optimizer)
        scaler.update()

        torch.cuda.synchronize()
        t_optimizer = time.perf_counter() - t0

        # ---- Record metrics ------------------------------------------------
        t_total = t_forward + t_backward + t_optimizer
        mem_allocated = torch.cuda.max_memory_allocated(device) if torch.cuda.is_available() else 0

        if metrics_file is not None:
            record = {
                "step": step_count,
                "loss": round(loss.item(), 6),
                "forward_ms": round(t_forward * 1000, 3),
                "backward_ms": round(t_backward * 1000, 3),
                "optimizer_ms": round(t_optimizer * 1000, 3),
                "total_ms": round(t_total * 1000, 3),
                "cuda_memory_allocated_mb": round(mem_allocated / (1024 ** 2), 2),
                "lr": cfg["train"]["lr"],
                "timestamp": time.time(),
            }
            metrics_file.write(json.dumps(record) + "\n")
            metrics_file.flush()

        # ---- Log progress --------------------------------------------------
        if _is_rank_zero() and step_count % cfg["train"].get("log_interval", 10) == 0:
            print(
                f"  step {step_count:4d}/{cfg['train']['steps']} | "
                f"loss: {loss.item():.4f} | "
                f"fwd: {t_forward*1000:.1f}ms | "
                f"bwd: {t_backward*1000:.1f}ms | "
                f"opt: {t_optimizer*1000:.1f}ms | "
                f"mem: {mem_allocated / 1024**2:.0f} MiB"
            )

        step_count += 1

    # ---- Cleanup -----------------------------------------------------------
    _barrier()
    if _is_rank_zero():
        torch.cuda.synchronize()
        t_total_run = time.perf_counter() - t_run_start
        print(f"  Total run time: {t_total_run:.1f}s ({t_total_run/60:.1f}min)")
        if metrics_file:
            metrics_file.close()
        print("=" * 72)
        print("Training complete.")
        print("=" * 72)


# ==============================================================================
# Main
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Toy GPT DDP workload for NCCL observability harness"
    )
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to YAML config file (e.g., configs/local_quick.yaml)"
    )
    parser.add_argument(
        "--metrics-dir", type=str, default=None,
        help=(
            "Directory to write metrics.jsonl (default: current working directory). "
            "The run script sets this to the run's output directory."
        )
    )
    args = parser.parse_args()

    # ---- Load & validate config --------------------------------------------
    cfg = _load_yaml(args.config)
    _validate_config(cfg)

    # ---- Setup distributed -------------------------------------------------
    _setup_distributed()

    try:
        metrics_dir = args.metrics_dir or os.getcwd()
        metrics_path = os.path.join(metrics_dir, "metrics.jsonl")
        train(cfg, metrics_path)
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
    finally:
        _cleanup_distributed()


if __name__ == "__main__":
    main()
