from __future__ import annotations

import torch
from torch import nn


class CalendarEncoder(nn.Module):
    def __init__(self, input_dimension: int=10, output_dimension: int=64):
        super().__init__()
        self.network=nn.Sequential(nn.Linear(input_dimension,output_dimension),nn.GELU(),
                                   nn.Linear(output_dimension,output_dimension))

    def forward(self, calendar: torch.Tensor) -> torch.Tensor:
        scaled=calendar.clone()
        if scaled.shape[-1]>=4:
            scaled[...,0]=(scaled[...,0]-2000.0)/50.0
            scaled[...,1]=scaled[...,1]/12.0
            scaled[...,2]=scaled[...,2]/31.0
            scaled[...,3]=scaled[...,3]/366.0
        return self.network(scaled)
