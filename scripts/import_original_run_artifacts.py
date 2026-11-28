"""Copy the actual RTX run's result artifacts from a local BAI301_fresh_runs/<stamp> directory.

Run this on the machine with the full original `tables`, `figures`, and per-fit JSON logs.
Does NOT copy third-party downloaded electricity ZIPs. Always inspect before pushing.
"""
import sys, shutil
from pathlib import Path
if len(sys.argv) != 2:
    raise SystemExit('Usage: python scripts/import_original_run_artifacts.py "C:\\path\\to\\BAI301_fresh_runs\\<stamp>"')
src=Path(sys.argv[1]).expanduser().resolve()
if not src.is_dir() or not (src/'tables').is_dir() or not (src/'figures').is_dir():
    raise SystemExit('Expected a generated run directory containing tables/ and figures/.')
repo=Path(__file__).resolve().parents[1]
dest=repo/'results'/'final_executed'/'raw_run_archive'
if dest.exists():
    raise SystemExit(f'Will not overwrite {dest}; move/back it up or select a new name first.')
dest.mkdir(parents=True)
for name in ('tables','figures','runs','epochs','tuning','logs'):
    if (src/name).is_dir():
        shutil.copytree(src/name,dest/name)
for name in ('config.json','environment.json','run_summary.json'):
    if (src/name).is_file():
        shutil.copy2(src/name,dest/name)
print('Copied genuine numerical files from',src)
print('Into',dest)
print('Please inspect for personal paths, private data and oversize files before git add/commit.')
