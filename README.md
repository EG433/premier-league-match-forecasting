# Premier League Match Outcome Forecasting

An individual time-series machine-learning project comparing a small GRU with
multinomial logistic regression using the same pre-match information.

**Research question:** How accurately can historical match data predict Premier
League match outcomes?

**Author:** Eric Gu · GitHub: [EG433](https://github.com/EG433)

## Read the completed project

- [Executed notebook](premier_league_final.ipynb)
- [Project paper](paper/premier_league_final_paper.pdf)
- [Detailed run instructions](RUN_INSTRUCTIONS.md)
- [Timed presentation script](presentation/presentation_script.txt)
- [Saved score table](protocol_results/test_scores.csv)
- [Independent verification report](protocol_results/verification.json)

The two test seasons have already been evaluated. The notebook's final-fitting
switches are off. Do not change settings in response to the saved test scores
and describe another evaluation on those same seasons as an untouched test.

## Prediction task and temporal design

The study covers 3,800 Premier League fixtures from 2016/17 to 2025/26, involving
34 clubs. Each forecast gives home-win, draw, and away-win probabilities at the
start of match day in England. Histories contain strictly earlier dates.

Both models receive each team's previous five or ten league matches. Each step
contains goals for/against, win/draw/loss indicators, home status, and an
availability flag. Partial histories are padded. If either side has no history,
both models use the same frozen league-frequency fallback. Histories carry over
consecutive league seasons and reset after a season outside the league.

1. Fit through 2021/22 and select GRU settings on 2022/23 using mean log loss
   across seeds 4380–4384. Test 8/16 hidden units and .001/.003 learning rates.
2. Lock settings and refit through 2022/23 to check inspected development season
   2023/24. Retain both history lengths and every seed.
3. Fit fresh final models through 2023/24: 3,040 outcomes estimate baseline and
   fallback probabilities; 3,009 eligible fixtures fit the learned models.
4. Freeze weights, shared scalers, and fallback probabilities. Evaluate 2024/25
   and 2025/26 once without season-boundary refitting. Only histories update.

Both lengths selected a single shared 8-unit GRU, learning rate .003, 50 epochs,
batch size 64, and weight decay .01. Logistic regression uses L2 regularization
with C=1. The GRU has 459 parameters. A scaler fitted only on eligible fitting
rows is shared by the models within each history length.

## Final results

Full cohort, 380 fixtures per season. GRU entries average the five seed scores.
Lower is better. These averages are not ensemble probability forecasts.

| Season | Model | History | Log loss | Brier |
|---|---|---:|---:|---:|
| 2024/25 | League frequency | — | 1.0818 | 0.6562 |
| 2024/25 | Logistic | 5 | 1.0551 | 0.6350 |
| 2024/25 | GRU mean | 5 | 1.0503 | 0.6331 |
| 2024/25 | Logistic | 10 | 1.0539 | 0.6336 |
| 2024/25 | GRU mean | 10 | **1.0389** | **0.6244** |
| 2025/26 | League frequency | — | 1.0856 | 0.6568 |
| 2025/26 | Logistic | 5 | 1.0716 | 0.6469 |
| 2025/26 | GRU mean | 5 | 1.0570 | 0.6386 |
| 2025/26 | Logistic | 10 | 1.0894 | 0.6575 |
| 2025/26 | GRU mean | 10 | **1.0476** | **0.6317** |

Each season has the same 377 history-eligible fixtures and three fallback cases
for both models and both history lengths. Zero fixtures change fallback status.

The ten-match GRU improves mean scores in both seasons. Reference seed 4380's
four-week-block log-loss intervals for GRU10 minus Logistic10 are
[-0.0419, 0.0146] in 2024/25 and [-0.0718, -0.0110] in 2025/26. Only the latter
excludes zero. These intervals condition on fixed reference-seed predictions,
separately from the distribution across training seeds. They do not establish
that a GRU will outperform simpler models generally.

![All prespecified seeds](protocol_results/seed_study.png)

## Run the saved analysis without source data or retraining

Use Python 3.11 in a virtual environment:

```bash
python -m pip install -r requirements.txt
python analyze_frozen_predictions.py
python verify_final_study.py
```

These commands read the archived forecasts and do not fit models or generate
new test forecasts. The verification independently checks 56 score rows, 1,680
reliability bins, and 96 block-interval rows, plus probability, pairing, fallback,
and frozen-file integrity checks. You can view the executed notebook on GitHub
without running it.

## Reproduce fitting from source data

See [data access](data/README.md) and [full instructions](RUN_INSTRUCTIONS.md).
Place the prepared CSV next to the notebook. To repeat the experiment, use a
fresh working directory that does not contain the archived protocol_results/:

```bash
python run_final_study.py --stage audit
python run_final_study.py --stage development
python run_final_study.py --stage freeze
python run_final_study.py --stage test
python analyze_frozen_predictions.py
python verify_final_study.py
```

The archived final models and test-start marker intentionally prevent accidental
overwriting or repeated evaluation. Source revisions or different software may
change numerical results. The original fitting-notebook fingerprint refers to
the version used for fitting; later explanatory Markdown edits do not change
the model code. The archived pickle contains model artifacts; only load pickle
files you trust, with ProtocolGRU defined as in the runner/notebook.

## Presentation

[Download the final project slides (PowerPoint)](presentation/premier_league_match_forecasting.pptx).

## Files

| Path | Purpose |
|---|---|
| premier_league_final.ipynb | Executed EDA, original checkpoint, protocol, final results |
| run_final_study.py | Runs the notebook's ordered experiment stages |
| analyze_frozen_predictions.py | Seed summaries, reliability figures, calendar-block intervals |
| verify_final_study.py | Independent recalculation of saved analysis |
| prepare_local_data.py | Combines already-downloaded season CSVs |
| requirements.txt | Tested dependency versions |
| protocol_results/ | Derived predictions, metrics, figures, settings, model artifacts |
| paper/ | Report PDF, LaTeX source, and figures |
| presentation/ | PowerPoint slides and narration script |

## Limitations and assistance

Features are basic match histories. The fallback ignores the opponent's available
form. Earlier-day data availability is assumed. Calendar blocks approximate
dependence, and the GRU and logistic model had different tuning budgets.

OpenAI Codex assisted with code generation/debugging, experiment execution,
automated checks, figures, and report editing. The project direction reflects
the author's soccer interest and the study plan incorporates instructor
feedback. The author remains responsible for verifying and explaining the code,
citations, and conclusions. See the paper for its disclosure.

Raw Football-Data CSVs and the course's third-party NeurIPS style file are not
redistributed. This repository does not grant rights to third-party data or
template assets.
