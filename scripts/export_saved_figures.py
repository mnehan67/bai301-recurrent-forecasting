"""Losslessly extract saved embedded figure images from the executed notebook.

THIS IS ONLY AN ARCHIVAL EXTRACTION, NOT A FROM-SCRATCH NUMERICAL RECOMPUTATION.
To reproduce new results, restart+run-all the full notebook.
"""
import base64,json
from pathlib import Path
repo=Path(__file__).resolve().parents[1]
nb=json.loads((repo/'notebooks'/'BAI301_Final_Submission_ORIGINAL.ipynb').read_text(encoding='utf-8'))
dest=repo/'results'/'final_executed'/'figures'
dest.mkdir(parents=True,exist_ok=True)
names={(20,1):'figure1_protocol.png',(20,3):'figure2_feedback_interaction.png',(20,5):'figure3_esn_instability.png',(20,7):'figure4_horizons_baselines.png',(21,0):'supp_training_trace.png',(21,1):'supp_electricity_example.png'}
for (ci,oi),name in names.items():
    img=nb['cells'][ci]['outputs'][oi]['data']['image/png'];dest.joinpath(name).write_bytes(base64.b64decode(''.join(img)))
    print('Extracted',name)
print('Saved outputs extracted; training was NOT rerun.')
