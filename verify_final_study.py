"""Independent checks of saved results; never refits or predicts."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
R = ROOT / 'protocol_results'


def verify():
    manifest = json.loads((R / 'frozen_manifest.json').read_text())
    marker = json.loads((R / 'test_evaluation_started.json').read_text())
    if marker['status'] != 'complete' or marker['plan_id'] != manifest['plan_id']:
        raise ValueError('Test evaluation is incomplete or uses a different protocol.')
    provenance = json.loads((R / 'before_test_provenance.json').read_text())
    if provenance['frozen_models_sha256'] != hashlib.sha256((R / 'frozen_models.pkl').read_bytes()).hexdigest():
        raise ValueError('Frozen model artifacts changed after the pre-test fingerprint.')
    p = pd.read_csv(R / 'test_predictions.csv')
    scores = pd.read_csv(R / 'test_scores.csv')
    bins = pd.read_csv(R / 'test_reliability_bins.csv')
    eligibility = pd.read_csv(R / 'test_eligibility.csv')
    seeds = manifest['selection']['plan']['seeds']
    groups = ['season', 'length', 'model', 'seed']
    if len(p) != 760 * 2 * (2 + len(seeds)):
        raise ValueError('Unexpected prediction-table size.')
    for keys, g in p.groupby(groups, dropna=False):
        season, length, model, seed = keys
        if len(g) != 380 or g['match_id'].duplicated().any():
            raise ValueError('Unexpected season cohort or duplicate IDs.')
        probabilities = g[['p_H', 'p_D', 'p_A']].to_numpy()
        if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
            raise ValueError('Invalid probability value.')
        if not np.allclose(probabilities.sum(axis=1), 1, atol=1e-12):
            raise ValueError('Probabilities do not sum to one.')
        fallback = np.array(manifest['fallbacks'][str(length)])
        if not np.allclose(probabilities[g['used_fallback']], fallback, atol=1e-12):
            raise ValueError('Fallback differs from frozen training frequencies.')
        for cohort, mask in [('Full', np.ones(len(g), dtype=bool)),
                              ('Common eligible', g['common_eligible'].to_numpy())]:
            q = probabilities[mask]
            y = (g.loc[mask, 'result'].to_numpy()[:, None] == np.array(['H', 'D', 'A'])).astype(float)
            observed = [-np.log((q*y).sum(axis=1)).mean(), ((q-y)**2).sum(axis=1).mean()]
            selected = scores.loc[scores['season'].eq(season) & scores['length'].eq(length)
                                  & scores['model'].eq(model) & scores['cohort'].eq(cohort)
                                  & (scores['seed'].eq(seed) if model == 'GRU' else scores['seed'].isna())]
            if len(selected) != 1 or not np.allclose(
                    selected[['log_loss', 'brier_score']].iloc[0], observed, atol=1e-12, rtol=0):
                raise ValueError('Saved scores do not match independent calculation.')
            for j, outcome in enumerate(['H', 'D', 'A']):
                selected_bins = bins.loc[bins['season'].eq(season) & bins['length'].eq(length)
                                         & bins['model'].eq(model) & bins['cohort'].eq(cohort)
                                         & bins['outcome'].eq(outcome)
                                         & (bins['seed'].eq(seed) if model == 'GRU' else bins['seed'].isna())]
                if len(selected_bins) != 10 or selected_bins['count'].sum() != len(q):
                    raise ValueError('Reliability counts do not cover the scored cohort.')
                assignments = np.minimum((q[:, j]*10).astype(int), 9)
                for number, (_, row) in enumerate(selected_bins.iterrows()):
                    members = assignments == number
                    if row['count'] != members.sum() or row['events'] != y[members, j].sum():
                        raise ValueError('Bin counts or event totals differ.')
                    if members.any() and not np.allclose(
                            [row['mean_predicted'], row['observed_rate']],
                            [q[members, j].mean(), y[members, j].mean()], atol=1e-12):
                        raise ValueError('Reliability means differ.')
    for season, group in p.groupby('season'):
        reference = set(eligibility.loc[eligibility['season'].eq(season), 'match_id'])
        for _, subset in group.groupby(['length', 'model', 'seed'], dropna=False):
            if set(subset['match_id']) != reference:
                raise ValueError('Models or history lengths do not share fixture IDs.')
    # Check block intervals independently using weekly sums/counts rather than
    # concatenating sampled fixture rows as the analysis script does.
    intervals = pd.read_csv(R / 'test_block_intervals.csv')
    for season in ['2024/25', '2025/26']:
        data = p.loc[p['season'].eq(season)]
        ref = data.loc[data['model'].eq('Logistic') & data['length'].eq(5)].copy()
        ref['match_date'] = pd.to_datetime(ref['match_date'])
        ref = ref.sort_values(['match_date', 'match_id']).reset_index(drop=True)
        ids = ref['match_id'].tolist()
        observed = (ref['result'].to_numpy()[:, None] == np.array(['H', 'D', 'A'])).astype(float)
        loss = {}
        for model, length in [('GRU', 5), ('GRU', 10), ('Logistic', 5), ('Logistic', 10)]:
            part = data.loc[data['model'].eq(model) & data['length'].eq(length)
                            & (data['seed'].eq(4380) if model == 'GRU' else data['seed'].isna())]
            q = part.set_index('match_id').loc[ids, ['p_H', 'p_D', 'p_A']].to_numpy()
            loss[model, length] = {'log_loss': -np.log(np.clip((q*observed).sum(axis=1), 1e-15, 1)),
                                   'brier_score': ((q-observed)**2).sum(axis=1)}
        comparisons = {'GRU5 minus Logistic5': (('GRU', 5), ('Logistic', 5)),
                       'GRU10 minus Logistic10': (('GRU', 10), ('Logistic', 10)),
                       'Logistic10 minus Logistic5': (('Logistic', 10), ('Logistic', 5)),
                       'GRU10 minus GRU5': (('GRU', 10), ('GRU', 5))}
        periods = ref['match_date'].dt.to_period('W-SUN')
        weeks = pd.period_range(periods.min(), periods.max(), freq='W-SUN')
        positions = weeks.get_indexer(periods)
        for block in [2, 4, 8]:
            rng = np.random.default_rng(4380 + block)
            starts = rng.integers(0, len(weeks), size=(2000, int(np.ceil(len(weeks)/block))))
            sampled = ((starts[:, :, None] + np.arange(block)) % len(weeks)).reshape(2000, -1)[:, :len(weeks)]
            for cohort, mask in [('Full', np.ones(len(ref), dtype=bool)),
                                 ('Common eligible', ref['common_eligible'].to_numpy())]:
                counts = np.bincount(positions[mask], minlength=len(weeks))
                denominators = counts[sampled].sum(axis=1)
                for name, (a, b) in comparisons.items():
                    for metric in ['log_loss', 'brier_score']:
                        delta = loss[a][metric] - loss[b][metric]
                        totals = np.bincount(positions[mask], weights=delta[mask], minlength=len(weeks))
                        values = totals[sampled].sum(axis=1) / denominators
                        low, high = np.quantile(values, [.025, .975])
                        selected = intervals.loc[intervals['season'].eq(season) & intervals['cohort'].eq(cohort)
                                                  & intervals['comparison'].eq(name) & intervals['metric'].eq(metric)
                                                  & intervals['block_weeks'].eq(block)]
                        if len(selected) != 1 or not np.allclose(
                                selected[['difference', 'interval_low', 'interval_high']].iloc[0],
                                [delta[mask].mean(), low, high], atol=1e-12, rtol=0):
                            raise ValueError('Independent weekly-aggregate interval check failed.')
    report = {'passed': True, 'scored_seasons': ['2024/25', '2025/26'],
              'unique_fixtures': int(p['match_id'].nunique()), 'prediction_rows': len(p),
              'score_rows_independently_recomputed': len(scores),
              'reliability_bins_independently_checked': len(bins),
              'block_interval_rows_independently_checked': len(intervals),
              'prespecified_seeds': seeds, 'frozen_plan_id': manifest['plan_id'],
              'predictions_sha256': hashlib.sha256((R / 'test_predictions.csv').read_bytes()).hexdigest(),
              'verification_only_no_new_predictions': True}
    (R / 'verification.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    verify()
