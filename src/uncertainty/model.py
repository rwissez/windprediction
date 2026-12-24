from __future__ import annotations

import torch
from torch import nn

from .calendar_encoder import CalendarEncoder
from .dropout import MCDropout
from .iterative_fem import IterativeFEM
from .schema import FeatureSchema
from .types import WindBatch, WindU6Output
from .weibull import HurdleWeibullParams


class WindU6(nn.Module):
    def __init__(self, schema: FeatureSchema, dimension: int=64, heads: int=4,
                 layers: int=6, dropout: float=0.1, uem_samples: int=4,
                 metar_tokens: int=16, lstm_backbone: bool=False,
                 lstm_hidden: int=64, lstm_layers: int=2,
                 lstm_residual_scale: float=0.25):
        super().__init__()
        self.schema=schema; self.dimension=dimension
        fields=len(schema.numeric_fields)
        encoder_inputs=fields*4+2*len(schema.circular_fields)
        self.numeric_encoder=nn.Sequential(nn.Linear(max(1,encoder_inputs),dimension),nn.GELU(),MCDropout(dropout))
        self.lstm_backbone = bool(lstm_backbone)
        self.lstm_residual_scale = float(lstm_residual_scale)
        if self.lstm_backbone:
            self.lstm = nn.LSTM(dimension, int(lstm_hidden), num_layers=int(lstm_layers),
                                batch_first=True, dropout=dropout if int(lstm_layers) > 1 else 0.0)
            self.lstm_lead = nn.Linear(int(lstm_hidden), 72)
            # Start as the original Wind-U6 path; the LSTM correction is
            # learned gradually instead of randomly shifting the scale head.
            nn.init.zeros_(self.lstm_lead.weight)
            nn.init.zeros_(self.lstm_lead.bias)
        self.category_embeddings=nn.ModuleList([
            nn.Embedding(max(v.values(),default=1)+1,dimension,padding_idx=0)
            for v in (schema.category_vocab[f] for f in schema.categorical_fields)
        ])
        self.metar_embedding=nn.Embedding(max(schema.metar_vocab.values(),default=1)+1,dimension,padding_idx=0)
        self.calendar_encoder=CalendarEncoder(10,dimension)
        self.input_norm=nn.LayerNorm(dimension)
        self.input_dropout=MCDropout(dropout)
        self.fem=IterativeFEM(dimension,fields,layers,heads,dropout,uem_samples)
        self.lead_queries=nn.Parameter(torch.randn(72,dimension)*0.02)
        self.decoder=nn.MultiheadAttention(dimension,heads,dropout=dropout,batch_first=True)
        self.output_dropout=MCDropout(dropout)
        self.forecast_head=nn.Linear(dimension,3)

    def _encode_categories(self,batch: WindBatch) -> torch.Tensor:
        result=torch.zeros((*batch.numeric.shape[:2],self.dimension),device=batch.numeric.device)
        for i,embedding in enumerate(self.category_embeddings):
            result=result+embedding(batch.categorical[...,i])
        tokens=self.metar_embedding(batch.metar_tokens)
        valid=batch.metar_tokens.ne(0).unsqueeze(-1)
        result=result+(tokens*valid).sum(-2)/valid.sum(-2).clamp_min(1)
        return result

    def forward(self,batch: WindBatch) -> WindU6Output:
        age=batch.age if batch.age is not None else torch.zeros_like(batch.numeric)
        circular=batch.circular
        if circular is None:
            circular=torch.zeros((*batch.numeric.shape[:2],2*len(self.schema.circular_fields)),device=batch.numeric.device)
        values=torch.cat([batch.numeric,batch.numeric_mask.float(),batch.quality,age,circular],dim=-1)
        if values.shape[-1]==0:
            values=torch.zeros((*batch.numeric.shape[:2],1),device=batch.numeric.device)
        history=self.numeric_encoder(values)+self._encode_categories(batch)+self.calendar_encoder(batch.calendar_history)
        history=self.input_dropout(self.input_norm(history))*batch.token_mask.unsqueeze(-1)
        enhanced=self.fem(history,batch.token_mask,batch.quality)
        queries=self.lead_queries.unsqueeze(0).expand(batch.numeric.shape[0],-1,-1)
        queries=queries+self.calendar_encoder(batch.calendar_future)
        decoded,_=self.decoder(queries,enhanced.hidden,enhanced.hidden,key_padding_mask=~batch.token_mask)
        logits=self.forecast_head(self.output_dropout(decoded))
        # Optional LSTM base: use the base model as a lead-specific residual on
        # the Weibull scale logit.  The FEM/attention head remains responsible
        # for repairs and uncertainty, while the backbone supplies temporal
        # dynamics learned from the 72-point history.
        if self.lstm_backbone:
            lengths=batch.token_mask.long().sum(dim=1).clamp_min(1)-1
            packed_out,_=self.lstm(history)
            base_hidden=packed_out[torch.arange(packed_out.size(0),device=packed_out.device),lengths]
            base_residual=self.lstm_lead(base_hidden).unsqueeze(-1)
            logits=logits.clone()
            logits[...,1:2]=logits[...,1:2] + self.lstm_residual_scale*base_residual
        forecast=HurdleWeibullParams.from_logits(logits[...,0],logits[...,1],logits[...,2])
        return WindU6Output(forecast,enhanced.repairs,enhanced.gates,enhanced.hidden)
