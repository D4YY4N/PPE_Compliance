# PPE Compliance

PPE (Personal Protective Equipment) compliance detection project.

## Project structure

```
PPE_Compliance/
├── data/        # datasets (gitignored; keep locally or via DVC/LFS)
├── docs/        # documentation
├── results/     # outputs, metrics, figures (gitignored)
├── src/         # source code
├── requirements.txt
└── .venv/       # virtual environment (gitignored)
```

## Setup

```powershell
# Create / activate the virtual environment (Windows PowerShell)
py -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

## Usage

```powershell
python src\inspect_sh17.py
```
