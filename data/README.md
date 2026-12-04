# Data access

Provider: https://www.football-data.co.uk/englandm.php
Use Premier League (E0) season CSVs for 2016/17 through 2025/26.
The original study used 3,800 fixtures and 34 clubs.

No raw provider CSV is distributed in this repository. Obtain data from the
provider and follow its current terms. The following filenames identify season
downloads, for example: https://www.football-data.co.uk/mmz4281/1617/E0.csv
through https://www.football-data.co.uk/mmz4281/2526/E0.csv.

Prepare the local combined file using the mapping in RUN_INSTRUCTIONS.md, or
use prepare_local_data.py on already-downloaded CSVs. The prepared file belongs
in the repository root as premier_league_matches_2016_2026.csv and is gitignored.
Later source revisions may differ from the original input. frozen_manifest.json
records the original input fingerprint. To reproduce training with a revised
provider export, work in a fresh checkout without the archived protocol_results/,
and document that the source data changed.

protocol_results/ contains model predictions and derived analysis outputs,
not the downloaded provider tables. Cite Football-Data when using this project.
