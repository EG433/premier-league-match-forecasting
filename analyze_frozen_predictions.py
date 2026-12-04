"""Analyze saved forecasts only: no model fitting and no new test predictions."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

BASE = Path(__file__).resolve().parent
RESULTS = BASE / 'protocol_results'


def analyze():
    scores = pd.read_csv(RESULTS / 'test_scores.csv')
    predictions = pd.read_csv(RESULTS / 'test_predictions.csv', parse_dates=['match_date'])
    eligibility = pd.read_csv(RESULTS / 'test_eligibility.csv')
    bins = pd.read_csv(RESULTS / 'test_reliability_bins.csv')
    summary = scores.loc[scores['model'].eq('GRU')].groupby(
        ['season', 'length', 'cohort']).agg(
        seeds=('seed', 'size'), matches=('matches', 'first'),
        log_loss_mean=('log_loss', 'mean'), log_loss_sd=('log_loss', 'std'),
        log_loss_min=('log_loss', 'min'), log_loss_max=('log_loss', 'max'),
        brier_mean=('brier_score', 'mean'), brier_sd=('brier_score', 'std'),
        brier_min=('brier_score', 'min'), brier_max=('brier_score', 'max')).reset_index()
    summary.to_csv(RESULTS / 'seed_summary.csv', index=False)
    eligibility.groupby('season').agg(
        fixtures=('match_id', 'size'), eligible_5=('eligible_5', 'sum'),
        eligible_10=('eligible_10', 'sum'), fallback_5=('fallback_5', 'sum'),
        fallback_10=('fallback_10', 'sum'), status_changes=('status_changed', 'sum')
    ).to_csv(RESULTS / 'eligibility_summary.csv')

    # Keep the five individual seed results as the primary training-variation evidence.
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
    for col, season in enumerate(['2024/25', '2025/26']):
        for row, metric in enumerate(['log_loss', 'brier_score']):
            ax = axes[row, col]
            for position, length in enumerate([5, 10]):
                chosen = scores.loc[scores['season'].eq(season) & scores['length'].eq(length)
                                    & scores['cohort'].eq('Full')]
                values = chosen.loc[chosen['model'].eq('GRU')].sort_values('seed')[metric].to_numpy()
                ax.scatter(position + np.linspace(-.09, .09, len(values)), values,
                           label='GRU seeds' if position == 0 else None, color='#a34b28', s=30)
                baseline = chosen.loc[chosen['model'].eq('Logistic'), metric].iloc[0]
                ax.plot([position-.18, position+.18], [baseline, baseline], color='#176a83', lw=2,
                        label='Logistic' if position == 0 else None)
            ax.set_title(season)
            ax.set_ylabel('Log loss (nats/fixture)' if row == 0 else 'Multiclass Brier score')
            ax.set_xticks([0, 1], ['5 matches', '10 matches'])
            ax.grid(axis='y', alpha=.2)
    axes[0, 0].legend()
    fig.suptitle('All prespecified GRU seeds; no best-seed selection (full cohort)')
    fig.tight_layout()
    fig.savefig(RESULTS / 'seed_study.pdf', bbox_inches='tight')
    fig.savefig(RESULTS / 'seed_study.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

    # Reliability is conditional on the prespecified reference seed, not the best seed.
    styles = [('Logistic', 5, '#176a83', '-', 'o'), ('GRU', 5, '#a34b28', '-', 's'),
              ('Logistic', 10, '#58a6b4', '--', 'o'), ('GRU', 10, '#d68d5c', '--', 's')]
    for season in ['2024/25', '2025/26']:
        fig, axes = plt.subplots(2, 3, figsize=(10, 5.8), gridspec_kw={'height_ratios': [2.5, 1.2]})
        for col, (outcome, title) in enumerate(zip(['H', 'D', 'A'], ['Home win', 'Draw', 'Away win'])):
            ax, count = axes[:, col]
            ax.plot([0, 1], [0, 1], '--', color='gray', lw=.8)
            for k, (model, length, color, linestyle, marker) in enumerate(styles):
                selected = bins.loc[bins['season'].eq(season) & bins['cohort'].eq('Common eligible')
                                    & bins['outcome'].eq(outcome) & bins['model'].eq(model)
                                    & bins['length'].eq(length)
                                    & (bins['seed'].eq(4380) if model == 'GRU' else bins['seed'].isna())]
                if len(selected) != 10:
                    raise ValueError('Expected ten reliability bins per curve.')
                occupied = selected.loc[selected['count'].gt(0)]
                ax.plot(occupied['mean_predicted'], occupied['observed_rate'], linestyle=linestyle,
                        marker=marker, color=color, label=f'{model}, {length}', ms=3)
                count.bar(np.arange(10) + (k-1.5)*.2, selected['count'], width=.2, color=color)
            ax.set(title=title, xlim=(0, 1), ylim=(0, 1.02))
            ax.xaxis.set_major_formatter(PercentFormatter(1))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(alpha=.15)
            count.set(xticks=[0, 4, 9], xticklabels=['0-10%', '40-50%', '90-100%'], xlabel='Probability bin')
            count.grid(axis='y', alpha=.15)
        axes[0, 0].set_ylabel('Observed rate')
        axes[1, 0].set_ylabel('Fixtures per bin')
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='upper center', ncol=4, bbox_to_anchor=(.5, .94), fontsize=8)
        fig.suptitle(f'{season}: common eligible fixtures; GRU reference seed 4380')
        fig.tight_layout(rect=[0, 0, 1, .88])
        name = f'reliability_{season.replace("/", "_")}'
        fig.savefig(RESULTS / f'{name}.pdf', bbox_inches='tight')
        fig.savefig(RESULTS / f'{name}.png', dpi=150, bbox_inches='tight')
        plt.close(fig)

    # Same sampled weeks for all comparisons in a season; every fixture in each week travels together.
    interval_rows = []
    history_rows = []
    for season in ['2024/25', '2025/26']:
        season_p = predictions.loc[predictions['season'].eq(season)]
        reference = season_p.loc[season_p['model'].eq('Logistic') & season_p['length'].eq(5)].copy()
        reference = reference.sort_values(['match_date', 'match_id']).reset_index(drop=True)
        ids = reference['match_id'].tolist()
        actual = (reference['result'].to_numpy()[:, None] == np.array(['H', 'D', 'A'])).astype(float)
        forecasts, losses = {}, {}
        for model, length in [('Logistic', 5), ('Logistic', 10), ('GRU', 5), ('GRU', 10)]:
            selected = season_p.loc[season_p['model'].eq(model) & season_p['length'].eq(length)
                                    & (season_p['seed'].eq(4380) if model == 'GRU' else season_p['seed'].isna())]
            selected = selected.set_index('match_id').loc[ids]
            p = selected[['p_H', 'p_D', 'p_A']].to_numpy()
            forecasts[model, length] = p
            losses[model, length] = {'log_loss': -np.log(np.clip((p*actual).sum(axis=1), 1e-15, 1)),
                                     'brier_score': ((p-actual)**2).sum(axis=1)}
        comparisons = {'GRU5 minus Logistic5': (('GRU', 5), ('Logistic', 5)),
                       'GRU10 minus Logistic10': (('GRU', 10), ('Logistic', 10)),
                       'Logistic10 minus Logistic5': (('Logistic', 10), ('Logistic', 5)),
                       'GRU10 minus GRU5': (('GRU', 10), ('GRU', 5))}
        period = reference['match_date'].dt.to_period('W-SUN')
        weeks = pd.period_range(period.min(), period.max(), freq='W-SUN')
        # Include empty weeks and preserve within-week pairing.
        week_rows = [np.flatnonzero(period.eq(week).to_numpy()) for week in weeks]
        masks = {'Full': np.ones(len(reference), dtype=bool),
                 'Common eligible': reference['common_eligible'].to_numpy()}
        for block in [2, 4, 8]:
            rng = np.random.default_rng(4380 + block)
            differences = {(name, metric): losses[a][metric] - losses[b][metric]
                           for name, (a, b) in comparisons.items() for metric in ['log_loss', 'brier_score']}
            samples = {(name, metric, cohort): [] for name, metric in differences for cohort in masks}
            for repeat in range(2000):
                starts = rng.integers(0, len(weeks), size=int(np.ceil(len(weeks)/block)))
                sampled = ((starts[:, None] + np.arange(block)) % len(weeks)).ravel()[:len(weeks)]
                rows = np.concatenate([week_rows[i] for i in sampled])
                for cohort, mask in masks.items():
                    chosen = rows[mask[rows]]
                    for (name, metric), delta in differences.items():
                        samples[name, metric, cohort].append(delta[chosen].mean())
            for (name, metric, cohort), values in samples.items():
                low, high = np.quantile(values, [.025, .975])
                interval_rows.append({'season': season, 'cohort': cohort, 'comparison': name,
                                      'metric': metric, 'block_weeks': block, 'resamples': 2000,
                                      'reference_seed': 4380, 'matches': int(masks[cohort].sum()),
                                      'difference': differences[name, metric][masks[cohort]].mean(),
                                      'interval_low': low, 'interval_high': high})
        for cohort in ['Full', 'Common eligible']:
            for model in ['GRU', 'Logistic']:
                subset = scores.loc[scores['season'].eq(season) & scores['cohort'].eq(cohort) & scores['model'].eq(model)]
                a = subset.loc[subset['length'].eq(5)].sort_values('seed')
                b = subset.loc[subset['length'].eq(10)].sort_values('seed')
                for (_, x), (_, y) in zip(a.iterrows(), b.iterrows()):
                    history_rows.append({'season': season, 'cohort': cohort, 'model': model, 'seed': x['seed'],
                                         'log_loss_10_minus_5': y['log_loss']-x['log_loss'],
                                         'brier_10_minus_5': y['brier_score']-x['brier_score']})
    pd.DataFrame(interval_rows).to_csv(RESULTS / 'test_block_intervals.csv', index=False)
    pd.DataFrame(history_rows).to_csv(RESULTS / 'paired_history_differences.csv', index=False)
    print(summary.round(5).to_string(index=False))
    print(pd.read_csv(RESULTS / 'eligibility_summary.csv').to_string(index=False))
    print('Analyzed saved forecasts only. No new forecasts or fitting performed.')


if __name__ == '__main__':
    analyze()
