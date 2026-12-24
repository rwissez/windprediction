import pandas as pd
import torch

from src.uncertainty.losses import JointLossConfig, compute_joint_loss
from src.uncertainty.types import RepairDistribution, WindU6Output
from src.uncertainty.weibull import HurdleWeibullParams
from src.train_uncertainty_model import _filter_index_for_usable_history, _record_epoch


def test_joint_loss_respects_masks_weights_and_zero_denominators():
    shape=torch.full((1,2),2.0,requires_grad=True)
    forecast=HurdleWeibullParams(shape,torch.ones(1,2)*3,torch.ones(1,2)*.1)
    repair=RepairDistribution(torch.zeros(1,2,1),torch.zeros(1,2,1))
    output=WindU6Output(forecast,[repair]*6,[torch.zeros(1,2,1)]*6,torch.zeros(1,2,4))
    target=torch.tensor([[1.,9.]])
    loss=compute_joint_loss(output,target,torch.tensor([[True,True]]),torch.tensor([[1.,0.]]),
        torch.ones(1,2,1),torch.ones(1,2,1),torch.zeros(1,2,1,dtype=torch.bool),
        torch.ones(1,2,1,dtype=torch.bool),JointLossConfig())
    assert torch.isfinite(loss.total)
    assert loss.repair.item()==0 and loss.identity.item()==1
    loss.total.backward()
    assert torch.isfinite(shape.grad).all()


def test_record_epoch_flushes_csv_and_console(tmp_path, capsys):
    logs = []
    row = {"epoch": 1, "train_loss": 2.5, "validation_nll": 2.0}

    _record_epoch(logs, tmp_path, row)

    assert pd.read_csv(tmp_path / "training_log.csv").to_dict("records") == [row]
    assert '"epoch": 1' in capsys.readouterr().out


def test_filter_index_excludes_samples_with_all_numeric_history_missing():
    index = pd.DataFrame(
        {
            "sample_id": ["good", "empty"],
            "issue_time_utc": ["2020-01-02T00:00:00Z", "2020-01-03T00:00:00Z"],
            "development_role": ["train", "train"],
        }
    )
    history = pd.DataFrame(
        {
            "sample_id": ["good", "good", "empty", "empty"],
            "tmpf": [1.0, float("nan"), float("nan"), float("nan")],
            "sknt": [float("nan"), 2.0, float("nan"), float("nan")],
        }
    )

    kept, excluded = _filter_index_for_usable_history(index, history, ["tmpf", "sknt"])

    assert kept.sample_id.tolist() == ["good"]
    assert excluded.sample_id.tolist() == ["empty"]
    assert excluded.exclusion_reason.tolist() == ["all_history_numeric_fields_missing"]
