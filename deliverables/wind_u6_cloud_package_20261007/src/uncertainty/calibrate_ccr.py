from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class CalibrationCandidate:
    coefficient: float
    metrics: dict[str,float]
    eligible: bool


@dataclass
class CalibrationSearchResult:
    best: CalibrationCandidate
    candidates: list[CalibrationCandidate]
    used_parabola: bool


def _eligible(metrics: dict[str,float],base: dict[str,float]) -> bool:
    return (metrics["mae"]<=base["mae"]*1.02 and metrics["crps"]<=base["crps"]*1.02
            and metrics["width90"]<=base["width90"]*1.5 and np.isfinite(metrics["ece"]))


def bounded_ccr_search(evaluate: Callable[[float],dict[str,float]],base_metrics: dict[str,float],
                       max_linear: int=8,step: float=.1) -> CalibrationSearchResult:
    candidates=[CalibrationCandidate(0.0,dict(base_metrics),True)]
    sign=1.0 if base_metrics.get("rece",0)>=0 else -1.0
    evaluated=0
    def add(coefficient: float) -> CalibrationCandidate:
        nonlocal evaluated
        metrics=evaluate(float(coefficient)); evaluated+=1
        candidate=CalibrationCandidate(float(coefficient),metrics,_eligible(metrics,base_metrics)); candidates.append(candidate)
        return candidate
    start=add(sign*.5); toward=add(start.coefficient-sign*step) if max_linear>1 else start
    bracket=[]
    if toward.metrics["ece"]<start.metrics["ece"]:
        direction=-sign*step; trajectory=[start,toward]; current=toward
    else:
        away=add(start.coefficient+sign*step) if max_linear>2 else start
        if away.metrics["ece"]<start.metrics["ece"]:
            direction=sign*step; trajectory=[start,away]; current=away
        else:
            trajectory=[toward,start,away]; current=start; bracket=trajectory[-3:]
    while evaluated<max_linear and not bracket:
        nxt=add(current.coefficient+direction); trajectory.append(nxt)
        if nxt.metrics["ece"]>current.metrics["ece"]:
            bracket=trajectory[-3:]
            break
        current=nxt
    used=False
    if len(bracket)>=3:
        three=bracket[-3:]; x=np.array([c.coefficient for c in three]); y=np.array([c.metrics["ece"] for c in three])
        if len(np.unique(x))==3 and np.isfinite(y).all():
            a,b,_=np.polyfit(x,y,2)
            vertex=-b/(2*a) if a>0 else np.nan
            if np.isfinite(vertex) and x.min()<=vertex<=x.max() and all(abs(vertex-c.coefficient)>1e-7 for c in candidates):
                metrics=evaluate(float(vertex)); candidates.append(CalibrationCandidate(float(vertex),metrics,_eligible(metrics,base_metrics))); used=True
    eligible=[c for c in candidates if c.eligible]
    best=min(eligible,key=lambda c:c.metrics["ece"]) if eligible else candidates[0]
    return CalibrationSearchResult(best,candidates,used)
