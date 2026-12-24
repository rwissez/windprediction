from pathlib import Path

from src.recover_calibration_artifacts import parse_epoch_log


def test_parse_epoch_log_ignores_non_json_and_keeps_calibration_epochs(tmp_path: Path):
    path = tmp_path / "calibration.log"
    path.write_text(
        "noise\n"
        '{"stage":"calibration_epoch","coefficient":-0.5,"epoch":1,"nll":2.7,"soft_ece":0.04,"mean_confidence":0.2,"objective":2.69}\n'
        '{"other":true}\n',
        encoding="utf-8",
    )

    frame = parse_epoch_log(path)

    assert len(frame) == 1
    assert frame.iloc[0].coefficient == -0.5
    assert frame.iloc[0].epoch == 1
