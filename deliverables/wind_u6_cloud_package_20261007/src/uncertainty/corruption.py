from __future__ import annotations

from dataclasses import dataclass

import torch

from .types import WindBatch


@dataclass(frozen=True)
class CorruptionConfig:
    point_probability: float = 0.05
    block_probability: float = 0.35
    anomaly_probability: float = 0.03
    anomaly_scale: float = 3.0


@dataclass
class CorruptionResult:
    corrupted_numeric: torch.Tensor
    clean_numeric: torch.Tensor
    repair_mask: torch.Tensor
    corruption_kind: torch.Tensor  # 0 none, 1 point mask, 2 block mask, 3 anomaly


def corrupt_history(batch: WindBatch, config: CorruptionConfig,
                    generator: torch.Generator) -> CorruptionResult:
    clean = batch.numeric.detach().clone()
    corrupted = clean.clone()
    trusted = batch.observed_mask.bool() & batch.numeric_mask.bool()
    repair = torch.zeros_like(trusted)
    kind = torch.zeros_like(clean, dtype=torch.int8)
    random = torch.rand(clean.shape, generator=generator, device=clean.device)
    point = (random < config.point_probability) & trusted
    corrupted[point] = 0.0; repair |= point; kind[point] = 1
    bsz, steps, fields = clean.shape
    for b in range(bsz):
        for f in range(fields):
            if torch.rand((), generator=generator, device=clean.device).item() < config.block_probability:
                length = int(torch.randint(1, 3, (), generator=generator, device=clean.device).item())
                start = int(torch.randint(0, steps - length + 1, (), generator=generator, device=clean.device).item())
                selected = trusted[b, start:start + length, f]
                corrupted[b, start:start + length, f][selected] = 0.0
                repair[b, start:start + length, f][selected] = True
                kind[b, start:start + length, f][selected] = 2
    anomaly_draw = torch.rand(clean.shape, generator=generator, device=clean.device)
    anomaly = (anomaly_draw < config.anomaly_probability) & trusted & ~repair
    noise = torch.randn(clean.shape, generator=generator, device=clean.device) * config.anomaly_scale
    corrupted[anomaly] = clean[anomaly] + noise[anomaly]
    repair |= anomaly; kind[anomaly] = 3
    return CorruptionResult(corrupted, clean, repair, kind)
