"""Unexecuted preliminary screening for irregular all-field observations.

Example (run only when explicitly requested):
    python src/prepare_uncertainty_data.py --input data/interim/cnc_merged_raw.csv

No resampling, interpolation, model fitting, probabilistic uncertainty estimates,
or overwriting existing outputs. Requires pandas and numpy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NUMERIC = (
    'tmpf dwpf relh drct sknt p01i alti mslp vsby gust skyl1 skyl2 skyl3 '
    'skyl4 ice_accretion_1hr ice_accretion_3hr ice_accretion_6hr '
    'peak_wind_gust peak_wind_drct feel snowdepth'
).split()
NONNEGATIVE = set(('sknt p01i vsby gust skyl1 skyl2 skyl3 skyl4 '
                  'ice_accretion_1hr ice_accretion_3hr ice_accretion_6hr '
                  'peak_wind_gust snowdepth').split())
TRACE_FIELDS = {'p01i', 'ice_accretion_1hr', 'ice_accretion_3hr', 'ice_accretion_6hr'}
MISSING = {'', 'M', 'NA', 'N/A', 'NAN', 'NULL', 'NONE'}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(source: Path, output: Path, gap_minutes: float) -> None:
    if not 0 < gap_minutes <= 60:
        raise ValueError('gap-minutes must be >0 and <=60; larger gaps are excluded')
    if output.exists():
        raise FileExistsError(f'Refusing existing output directory: {output}')
    frame = pd.read_csv(source, dtype=str, keep_default_na=False)
    if not {'station', 'valid', 'sknt'}.issubset(frame):
        raise ValueError('Input must contain station, valid and sknt')
    original = list(frame.columns)
    if any(c.startswith('qc__') for c in original):
        raise ValueError('Use original observations, not already screened output')
    # Keep source lexemes in the row table, so masking is fully auditable.
    for c in original:
        frame[f'qc__raw__{c}'] = frame[c]
    frame['qc__source_row'] = np.arange(2, len(frame) + 2)
    frame['qc__time'] = pd.to_datetime(frame.valid, errors='coerce', utc=True)
    good_key = frame.qc__time.notna() & ~frame.station.str.strip().str.upper().isin(MISSING)
    rejected = frame.loc[~good_key].copy()
    rejected['qc__reject_reason'] = 'invalid_time_or_station'
    frame = frame.loc[good_key].copy()
    frame['qc__partition'] = np.where(
        frame.qc__time.dt.year.between(2024, 2026), 'test',
        np.where(frame.qc__time.dt.year < 2024, 'development', 'outside_scope'))
    # Never choose arbitrarily among conflicting reports at an identical key.
    frame = frame.drop_duplicates(subset=original, keep='first')
    duplicate = frame.duplicated(['station', 'qc__time'], keep=False)
    conflicts = frame.loc[duplicate].copy()
    conflicts['qc__reject_reason'] = 'conflicting_duplicate_timestamp'
    frame = frame.loc[~duplicate].sort_values(['station', 'qc__time']).reset_index(drop=True)
    audit = []
    for field in NUMERIC:
        if field not in original:
            continue
        raw = frame[field].str.strip()
        missing = raw.str.upper().isin(MISSING)
        trace = raw.str.upper().eq('T') & (field in TRACE_FIELDS)
        numeric = pd.to_numeric(raw, errors='coerce')
        nonfinite = numeric.notna() & ~np.isfinite(numeric)
        parse_error = numeric.isna() & ~missing & ~trace
        invalid = nonfinite | parse_error
        if field in NONNEGATIVE:
            invalid |= numeric.lt(0)
        if field in {'alti', 'mslp'}:
            invalid |= numeric.le(0)
        if field in {'tmpf', 'dwpf', 'feel'}:
            invalid |= numeric.lt(-459.67)  # Absolute zero in Fahrenheit.
        if field == 'relh':
            invalid |= numeric.lt(0) | numeric.gt(100)
        if field in {'drct', 'peak_wind_drct'}:
            invalid |= numeric.lt(0) | numeric.gt(360)
        frame[field] = numeric.mask(invalid | trace)
        frame[f'qc__invalid__{field}'] = invalid
        frame[f'qc__observed__{field}'] = frame[field].notna()
        if field in TRACE_FIELDS:
            frame[f'qc__trace__{field}'] = trace  # Censored quantity, not exact zero.
        # Missingness is not a known measurement variance. A trained, calibrated
        # repair model must populate a separate output, never this original data.
        frame[f'qc__uncertainty_status__{field}'] = np.where(
            frame[field].notna(), 'unestimated_observation', 'unknown_missing_or_invalid')
        audit.append({'field': field, 'invalid_count': int(invalid.sum()),
                      'trace_count': int(trace.sum()), 'missing_count': int(missing.sum())})
    # Cross-variable inconsistency is a flag; it does not prove which sensor is wrong.
    if {'dwpf', 'tmpf'}.issubset(original):
        frame['qc__dewpoint_above_temperature'] = frame.dwpf > frame.tmpf + 1.0
    if {'gust', 'sknt'}.issubset(original):
        frame['qc__gust_below_speed_review'] = (frame.gust > 0) & (frame.gust < frame.sknt)
    for field in original:
        if field not in NUMERIC:
            frame[field] = frame[field].mask(frame[field].str.strip().str.upper().isin(MISSING))
    dt = frame.groupby('station', sort=False).qc__time.diff().dt.total_seconds().div(60)
    boundary = (frame.station.ne(frame.station.shift()) |
                frame.qc__partition.ne(frame.qc__partition.shift()) |
                dt.isna() | dt.gt(gap_minutes) | dt.le(0))
    frame['qc__segment'] = boundary.cumsum()
    frame['qc__delta_minutes'] = dt.mask(boundary)
    frame['qc__long_gap_before'] = dt.gt(gap_minutes)
    group = frame.groupby('qc__segment', sort=False)
    frame['qc__segment_rows'] = group['valid'].transform('size')
    frame['qc__sequence_candidate'] = (frame.qc__segment_rows >= 2) & frame.qc__partition.ne('outside_scope')
    # Per-feature time since last available value, strictly causal and segment-local.
    for field in NUMERIC:
        if field in original:
            last = frame.qc__time.where(frame[field].notna()).groupby(frame.qc__segment).ffill()
            frame[f'qc__age_minutes__{field}'] = (frame.qc__time - last).dt.total_seconds().div(60)
    segments = group.agg(station=('station', 'first'), partition=('qc__partition', 'first'),
                         first_time=('qc__time', 'min'), last_time=('qc__time', 'max'),
                         rows=('valid', 'size'))
    segments['duration_minutes'] = (segments.last_time - segments.first_time).dt.total_seconds() / 60
    # Profiling only: test summaries must never fit a transform or select a model.
    profiles = []
    for (station, year), rows in frame.groupby(['station', frame.qc__time.dt.year]):
        for field in original:
            profiles.append({'station': station, 'year': int(year), 'field': field,
                             'rows': len(rows), 'valid_count': int(rows[field].notna().sum())})
    numeric_roles = {c: 'numeric_with_mask_and_age' for c in original if c in NUMERIC}
    roles = {**{c: 'categorical_or_text_requires_train_only_encoder' for c in original}, **numeric_roles}
    roles.update({'station': 'station_embedding', 'valid': 'time_encoding'})
    if 'peak_wind_time' in roles:
        roles['peak_wind_time'] = 'event_time_parse_with_report_time_and_availability_check'
    if 'metar' in roles:
        roles['metar'] = 'historical_text_encoder_only_after_issue_time_availability_audit'
    manifest = {'source': str(source.resolve()), 'source_sha256': sha256(source),
                'source_columns': original, 'feature_roles': roles,
                'test_years': [2024, 2025, 2026], 'development_years': '<2024',
                'gap_boundary_minutes': gap_minutes, 'gap_comparison': '>',
                'resampling': False, 'repair_performed': False, 'model_fitted': False,
                'uncertainty': 'unestimated; QC flags are not calibrated variances',
                'note': 'sequence_candidate is preliminary, not a 24h training window',
                'rows_by_partition': frame.qc__partition.value_counts().to_dict(),
                'hard_rule_counts': audit,
                'unit_reference': 'https://mesonet.agron.iastate.edu/request/download.phtml',
                'snowdepth_unit': 'retain source unit pending confirmation; do not convert',
                'unknown_fields': [c for c in original if c not in NUMERIC and c not in
                                   {'station','valid','metar','peak_wind_time','wxcodes',
                                    'skyc1','skyc2','skyc3','skyc4'}]}
    output.mkdir(parents=True)
    written_partitions = []
    for partition, rows in frame.groupby('qc__partition'):
        filename = f'{partition}_screened.csv'
        rows.to_csv(output / filename, index=False)
        written_partitions.append((filename, list(rows.columns)))
    quarantined = pd.concat([rejected, conflicts], ignore_index=True)
    quarantined.to_csv(output / 'quarantined_rows.csv', index=False)
    segments.to_csv(output / 'segments.csv')
    coverage = pd.DataFrame(profiles)
    coverage.to_csv(output / 'year_field_coverage.csv', index=False)
    schemas = [
        *written_partitions,
        ('quarantined_rows.csv', list(quarantined.columns)),
        ('segments.csv', ['qc__segment', *segments.columns.tolist()]),
        ('year_field_coverage.csv', list(coverage.columns)),
        ('csv_schema.csv', ['file', 'column', 'description']),
    ]
    descriptions = {
        'qc__partition': 'development before 2024; test for 2024-2026',
        'qc__segment': 'sequence segment; never crosses a gap above the configured threshold',
        'qc__sequence_candidate': 'preliminary segment membership, not final daily-window eligibility',
        'qc__reject_reason': 'reason the source row was quarantined',
    }
    schema_rows = [
        {'file': filename, 'column': column, 'description': descriptions.get(column, '')}
        for filename, columns in schemas for column in columns
    ]
    pd.DataFrame(schema_rows).to_csv(output / 'csv_schema.csv', index=False)
    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'data/interim/cnc_merged_raw.csv')
    parser.add_argument('--output', type=Path, default=ROOT / 'output_results/uncertainty_v1/screening')
    parser.add_argument('--gap-minutes', type=float, default=60)
    args = parser.parse_args()
    prepare(args.input, args.output, args.gap_minutes)


if __name__ == '__main__':
    main()
