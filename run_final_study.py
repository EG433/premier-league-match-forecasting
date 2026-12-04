"""Run the frozen notebook protocol one stage at a time. See the README."""
import argparse
import json
import os
import random
import pickle
import hashlib
import time
import shutil
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


def display(value):
    print(value.to_string() if hasattr(value, 'to_string') else value, flush=True)


def score(probabilities, labels):
    return {'matches': len(labels),
            'log_loss': -np.log(np.clip((probabilities * labels).sum(axis=1), 1e-15, 1)).mean(),
            'brier_score': ((probabilities - labels) ** 2).sum(axis=1).mean()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['audit', 'development', 'freeze', 'test'], required=True)
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    notebook_path = Path('premier_league_final.ipynb')
    notebook = json.loads(notebook_path.read_text(encoding='utf-8'))
    # Execute only the existing cleaning cells, not the original model fits.
    for i in [2, 4, 6, 8, 11, 13, 14, 16, 25]:
        exec(compile(''.join(notebook['cells'][i]['source']), f'cleaning cell {i}', 'exec'))
    # Later notebook sections read completed results; they are not part of model fitting.
    for i, cell in enumerate(notebook['cells'][69:86], 69):
        if cell['cell_type'] != 'code':
            continue
        source = ''.join(cell['source'])
        if 'RUN_EARLIER_DEVELOPMENT = False' in source:
            source = source.replace('RUN_EARLIER_DEVELOPMENT = False',
                                    f'RUN_EARLIER_DEVELOPMENT = {args.stage == "development"}')
            source = source.replace('RUN_DEVELOPMENT_REPRODUCTION = False',
                                    f'RUN_DEVELOPMENT_REPRODUCTION = {args.stage == "development"}')
            source = source.replace('RUN_FINAL_REFIT = False', f'RUN_FINAL_REFIT = {args.stage == "freeze"}')
            source = source.replace('RUN_RESERVED_TEST = False', f'RUN_RESERVED_TEST = {args.stage == "test"}')
        # Progress reporting does not change initialization, batching, or fitting.
        source = source.replace('    random.seed(run_seed)',
            '    print("GRU length/units/rate/seed:", fitted["length"], units, rate, run_seed, flush=True)\n    random.seed(run_seed)')
        print(f'Running protocol cell {i}, stage={args.stage}', flush=True)
        exec(compile(source, f'protocol cell {i}', 'exec'))
    if args.stage == 'freeze':
        provenance = {
            'recorded_utc': datetime.now(timezone.utc).isoformat(),
            'frozen_models_sha256': hashlib.sha256((protocol_dir / 'frozen_models.pkl').read_bytes()).hexdigest(),
            'fitting_notebook_sha256': hashlib.sha256(notebook_path.read_bytes()).hexdigest(),
            'test_not_yet_evaluated': not (protocol_dir / 'test_evaluation_started.json').exists(),
        }
        (protocol_dir / 'before_test_provenance.json').write_text(json.dumps(provenance, indent=2))
        shutil.copy2(notebook_path, protocol_dir / 'fitting_notebook_snapshot.ipynb')
    if args.stage == 'audit':
        source = clean.loc[clean['season'].le('2023/24')].copy()
        tables = {}
        counts = []
        for length in [5, 10]:
            tables[length], columns = build_history_table(source, length)
            for label, seasons in [
                ('earlier fitting', sorted(source.loc[source['season'].lt('2022/23'), 'season'].unique())),
                ('2022/23 check', ['2022/23']),
                ('original fitting', sorted(source.loc[source['season'].le('2022/23'), 'season'].unique())),
                ('2023/24 check', ['2023/24']),
                ('final fitting', sorted(source['season'].unique()))]:
                part = tables[length].loc[tables[length]['season'].isin(seasons)]
                counts.append({'period': label, 'length': length, 'fixtures': len(part),
                               'eligible': int(part['has_history'].sum()),
                               'fallback': int((~part['has_history']).sum()), 'features': len(columns)})
        left, right = tables[5], tables[10]
        if left['match_id'].tolist() != right['match_id'].tolist():
            raise ValueError('History lengths have different fixture IDs.')
        audit = left[['match_id', 'season', 'has_history']].rename(columns={'has_history': 'eligible_5'})
        audit['eligible_10'] = right['has_history'].to_numpy()
        audit['status_changed'] = audit['eligible_5'] != audit['eligible_10']
        audit.to_csv(protocol_dir / 'development_eligibility.csv', index=False)
        pd.DataFrame(counts).to_csv(protocol_dir / 'development_eligibility_summary.csv', index=False)
        display(pd.DataFrame(counts))
        print('Development status changes:', int(audit['status_changed'].sum()), flush=True)
    print(f'Completed stage: {args.stage}', flush=True)
