"""Audit display-exported, archived RTX 5070 Ti notebook results (no GPU needed).

This script checks row coverage. It does not constitute independent training reproduction.
"""
from pathlib import Path
import csv
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'results'/'final_executed'
def read(name):
    with (DATA/name).open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
main=read('all_342_fits_display_export.csv')
follow=read('followup_60_fits_display_export.csv')
assert len(main)==342,(len(main),'expected 342')
assert len(follow)==60,(len(follow),'expected 60')
from collections import Counter
by_model=Counter(x['Model'] for x in main)
assert by_model=={'RNN':108,'LSTM':108,'GRU':108,'ESN':18},by_model
assert set(x['Seed'] for x in main)=={'42','123','2026'}
assert set(x['Status'] for x in main)=={'ok'}
assert set(x['Status'] for x in follow)=={'ok'}
esn=[x for x in main if x['Task']=='Electricity' and x['Model']=='ESN']
assert len(esn)==9,len(esn)
assert sum(float(x['Test NRMSE'])>5 for x in esn)==4
print('PASS: main 342, follow-up 60, 4/9 extreme electricity ESN runs')
print('NOTICE: checks displayed notebook-exported results, not independent fresh-model training.')
