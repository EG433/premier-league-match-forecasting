# Premier League final study

The notebook combines the original five-match development analysis (Sections
1-24), the ordered final protocol (25-33), and completed final evidence (34-40).
The two test seasons have now been evaluated. They must not be reused as an
untouched holdout for further model choices.

## Read the completed analysis

Open premier_league_final.ipynb in JupyterLab. Tables and figures are embedded.
The new experiment switches remain False. With the supplied protocol_results/
files present, Restart Kernel and Run All reproduces the original development
analysis and loads the saved final results without refitting final models or
generating test forecasts again. Sections 34-40 read saved results only.

## Data and dependencies

Use Python 3.11. Install packages with:

    python -m pip install -r premier_league_final_requirements.txt

The tested environment uses NumPy 1.24.4, pandas 2.1.4, scikit-learn 1.3.2,
PyTorch 2.1.2 on CPU, and Matplotlib 3.8.2. Standard-library modules provide
JSON, hashing, and pickle support. JupyterLab is listed for opening the notebook.

Place the already-downloaded premier_league_matches_2016_2026.csv alongside
the notebook. The notebook loads it using pd.read_csv. Original source:
https://www.football-data.co.uk/englandm.php, Premier League CSV files for
2016/17 through 2025/26 (E0 division). The combined local input has 3,800 rows.
To prepare the same schema from individual files, use Date (day-first parsing),
Time when supplied, HomeTeam, AwayTeam, FTHG, FTAG, FTR, HS, AS, HST, and AST.
Rename these to match_date, kickoff_time, home_team, away_team, home_goals,
away_goals, result, home_shots, away_shots, home_shots_on_target, and
away_shots_on_target. Add season (for example 2016/17) and source_url; export
match_date as YYYY-MM-DD. Missing source columns remain missing. Compare the
coverage and audit with Sections 1-10. Data downloaded later may contain source
revisions; the frozen manifest records the exact input SHA-256 used here.
No credentials or keys are needed. Raw source CSVs are not included in the code.

## Reproduce the expensive study from scratch

Use a NEW folder with the notebook, input CSV, requirements, and the three
Python files below. Do not copy an existing protocol_results/ into that fresh
folder. From that folder run, in order:

    python run_final_study.py --stage audit
    python run_final_study.py --stage development
    python run_final_study.py --stage freeze
    python run_final_study.py --stage test
    python analyze_frozen_predictions.py
    python verify_final_study.py

The runner executes the notebook's cleaning and protocol cells rather than a
second model implementation. The development stage performs 40 earlier-season
GRU fits and 10 development-reproduction fits. The freeze stage creates 10 fresh
final GRUs plus the two logistic fits. Runs use deterministic single-thread CPU
execution, so this can take several minutes. Hardware/library changes may affect
numerical reproducibility.

Final evaluation refuses a second start and final fitting refuses overwrite.
If evaluation is interrupted, inspect its marker and saved predictions; recover
the same frozen forecast collection rather than tuning again. Only load a
frozen_models.pkl created by this project's code. The ProtocolGRU definition
must be available, as it is in both the notebook and runner.

## Exact experiment sequence

1. Fit 2016/17-2021/22; compare GRU settings on 2022/23 using mean full-cohort
   log loss across seeds 4380-4384. Grid: hidden units 8/16, learning rate
   .001/.003; 50 fixed epochs, batch size 64, weight decay .01. Break exact ties
   by smaller hidden size then smaller learning rate. Logistic C remains 1.
2. Lock one GRU setting per history length. Refit through 2022/23 and check
   inspected development season 2023/24. Do not change choices from these scores.
3. Refit through 2023/24 from scratch. The 3,040 fitting outcomes estimate
   fallback frequencies; 3,009 eligible rows fit each scaler and learned model.
   A single fitted scaler per history length is shared by logistic and GRU.
4. Freeze all artifacts before producing forecasts for 2024/25 and 2025/26.
   Do not refit between seasons. Only histories update on strictly earlier
   calendar dates. Reset history after a season outside the Premier League.
   Partial histories are padded; either team with zero history triggers the
   common frozen fallback. Retain both lengths and all five GRU seeds.

2023/24 remains inspected development data. Earlier setting checks are also
exploratory because those years contributed to previous work. No LSTM was added.

## Result files and interpretation

protocol_results/ contains earlier_development_seed_scores.csv,
chosen_settings.json, development_reproduction.csv, eligibility audit files,
frozen_models.pkl, frozen_manifest.json, test_predictions.csv, test_scores.csv,
test_reliability_bins.csv, seed_summary.csv, paired_history_differences.csv,
test_block_intervals.csv, verification.json, and diagnostic PDFs/PNGs.

The main metric is natural-log loss (nats per fixture); multiclass Brier uses
the sum of three squared errors, averaged over fixtures, range 0-2. Lower is
better. GRU mean/SD/range summarize five scores, not ensemble probabilities.
All 380 fixtures per season and the common eligible subset are retained.

Calendar-block intervals are separate from training-seed variation. They use
reference seed 4380's fixed predictions, with 2,000 paired circular resamples of
Monday-Sunday weeks and 4-week primary blocks (2/8-week sensitivity). They do
not include settings-search uncertainty or all long-range team dependence.
Reliability uses ten fixed probability bins with counts and missing rates for
empty bins. All seeds/cohorts are saved; figures use reference seed 4380.

To repeat analysis or verification of existing forecasts, run ONLY:

    python analyze_frozen_predictions.py
    python verify_final_study.py

These commands do not refit models or generate test predictions.

## AI assistance and author review

ChatGPT helped implement, execute, and explain the pipeline and draft the paper.
Automated checks independently recomputed every final score and reliability bin,
checked fixture alignment, probability sums, and frozen fallback frequencies,
and earlier checked past-only histories and reproduced original scores. These
are automated checks, not a claim that the student personally performed them.
The student should record actual personal checks of the timing example, model
settings, score tables, reliability counts, and code before submitting.

Verification also independently reproduced all 96 calendar-block interval rows using weekly aggregate sums and counts. The model-file fingerprint remained unchanged after testing.


## Submission requirements review

The revised paper uses a student voice and has five main-text pages, followed
by references and appendices. The test predictions and model files were not
changed during the writing review. See premier_league_requirements_check.txt
for the requirement-by-requirement status.

The video is not recorded yet. premier_league_video_script.txt is a draft of
about 528 spoken words, intended for a roughly four-minute recording. Check the
actual recording length (maximum five minutes) and access permissions, then add
the real clickable link to the first page. The student also needs to perform
and record the course-required independent verification. The paper and notebook
explicitly distinguish that task from AI-assisted automated verification.
