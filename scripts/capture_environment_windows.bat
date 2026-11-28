@echo off
REM Run in the SAME Python environment where the RTX 5070 Ti notebook was executed.
REM If you used conda/venv, activate that environment BEFORE running this script.
cd /d "%~dp0.."
if not exist environment mkdir environment
python -c "import sys;print(sys.version)" > environment\python-version.txt
python -m pip freeze > environment\original-rtx5070ti-pip-freeze.txt
python -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda,'available',torch.cuda.is_available());print('gpu',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')" > environment\torch-cuda.txt
nvidia-smi > environment\nvidia-smi.txt 2>nul
if errorlevel 1 echo nvidia-smi unavailable; check NVIDIA tools
ECHO Environment captured in environment\.
ECHO Read each file. These values describe the CURRENT ACTIVE environment; do not label them original if it changed since the actual run.
pause
