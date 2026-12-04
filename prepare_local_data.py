"""Combine already-downloaded Football-Data season CSVs; no network access."""
import argparse
from pathlib import Path
import pandas as pd


def prepare(input_dir, output_path):
    rename = {'HomeTeam': 'home_team', 'AwayTeam': 'away_team',
              'FTHG': 'home_goals', 'FTAG': 'away_goals', 'FTR': 'result',
              'HS': 'home_shots', 'AS': 'away_shots',
              'HST': 'home_shots_on_target', 'AST': 'away_shots_on_target'}
    required = ['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'FTR']
    tables = []
    for year in range(2016, 2026):
        code = f'{year % 100:02d}{(year+1) % 100:02d}'
        label = f'{year}/{(year+1) % 100:02d}'
        names = [f'{year}-{(year+1) % 100:02d}.csv', f'{code}.csv',
                 f'{code}/E0.csv', f'{year}-{(year+1) % 100:02d}/E0.csv']
        candidates = [input_dir / name for name in names if (input_dir / name).exists()]
        if len(candidates) != 1:
            raise ValueError(f'{label}: provide exactly one of {names}; found {len(candidates)}.')
        try:
            source = pd.read_csv(candidates[0], encoding='utf-8-sig')
        except UnicodeDecodeError:
            source = pd.read_csv(candidates[0], encoding='cp1252')
        if any(c not in source.columns for c in required):
            raise ValueError(f'{label}: missing a required score/team/date column.')
        source = source.loc[~source[required].isna().all(axis=1)].copy()
        dates = pd.to_datetime(source['Date'], dayfirst=True, format='mixed', errors='coerce')
        table = pd.DataFrame({'season': label, 'match_date': dates.dt.strftime('%Y-%m-%d')}, index=source.index)
        table['kickoff_time'] = source['Time'] if 'Time' in source else pd.NA
        for original, new in rename.items():
            table[new] = source[original] if original in source else pd.NA
        table['source_url'] = f'https://www.football-data.co.uk/mmz4281/{code}/E0.csv'
        if len(table) != 380 or table[['match_date', 'home_team', 'away_team', 'home_goals', 'away_goals', 'result']].isna().any().any():
            raise ValueError(f'{label}: expected 380 complete dated fixtures; inspect your source export.')
        if table.duplicated(['season', 'home_team', 'away_team']).any():
            raise ValueError(f'{label}: duplicate fixture keys.')
        tables.append(table)
    combined = pd.concat(tables, ignore_index=True).sort_values(
        ['match_date', 'home_team', 'away_team']).reset_index(drop=True)
    if output_path.exists():
        raise FileExistsError('Choose a new output filename; existing source data will not be overwritten.')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_path, index=False)
    print(f'Prepared {len(combined):,} fixtures in {output_path.name}.')
    return combined


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('premier_league_matches_2016_2026.csv'))
    args = parser.parse_args()
    prepare(args.input_dir, args.output)
