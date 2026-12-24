from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class _PoolingBranch(nn.Module):
    def __init__(self, dimension: int, heads: int, factor: int):
        super().__init__()
        self.dimension, self.heads, self.factor = dimension, heads, factor
        self.q = nn.Conv1d(dimension, dimension, 3, padding=1)
        self.k = nn.Conv1d(dimension, dimension, 3, padding=1)
        self.v = nn.Linear(dimension, dimension)
        self.out = nn.Linear(dimension, dimension)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape; h = self.heads; dh = d // h
        xm = x * mask.unsqueeze(-1)
        q = self.q(xm.transpose(1, 2)).transpose(1, 2)
        k = self.k(xm.transpose(1, 2)).transpose(1, 2)
        v = self.v(xm)
        k, pmask = _masked_pool(k, mask, self.factor)
        v, _ = _masked_pool(v, mask, self.factor)
        p = k.shape[1]
        q = q.view(b,t,h,dh).transpose(1,2)
        k = k.view(b,p,h,dh).transpose(1,2)
        v = v.view(b,p,h,dh).transpose(1,2)
        scores = torch.matmul(q, k.transpose(-1,-2)) / math.sqrt(dh)
        valid = pmask[:,None,None,:]
        scores = scores.masked_fill(~valid, -1e4)
        weights = torch.softmax(scores, dim=-1) * valid
        weights = weights / weights.sum(-1,keepdim=True).clamp_min(1e-8)
        out = torch.matmul(weights,v).transpose(1,2).reshape(b,t,d)
        return self.out(out) * mask.unsqueeze(-1)


def _masked_pool(x: torch.Tensor, mask: torch.Tensor, factor: int) -> tuple[torch.Tensor, torch.Tensor]:
    b,t,d=x.shape
    pad=(-t)%factor
    if pad:
        x=F.pad(x,(0,0,0,pad)); mask=F.pad(mask,(0,pad),value=False)
    groups=x.shape[1]//factor
    xv=x.view(b,groups,factor,d); mv=mask.view(b,groups,factor)
    weights=mv.unsqueeze(-1).to(x.dtype)
    pooled=(xv*weights).sum(2)/weights.sum(2).clamp_min(1.0)
    return pooled,mv.any(2)


class MultiScalePoolingAttention(nn.Module):
    def __init__(self, dimension: int=64, heads: int=4,
                 pool_factors: tuple[int,...]=(1,2,4,8), dropout: float=0.1):
        super().__init__()
        if dimension % heads:
            raise ValueError("dimension must be divisible by heads")
        self.pool_factors=tuple(pool_factors)
        self.branches=nn.ModuleList([_PoolingBranch(dimension,heads,f) for f in self.pool_factors])
        self.bottleneck=nn.Linear(dimension*len(self.pool_factors),dimension)
        self.dropout=nn.Dropout(dropout)

    def forward(self, hidden: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
        outputs=[branch(hidden,token_mask.bool()) for branch in self.branches]
        result=self.dropout(self.bottleneck(torch.cat(outputs,dim=-1)))
        return result*token_mask.unsqueeze(-1)
