# Usage: source env.sh
# Creates .venv on first use (or after this file changes) and activates it.
PACKAGES="
numpy==2.5.5
pandas==3.1.2
matplotlib==3.11.2
scipy==1.18.1
jupyter==1.1.1
ipykernel==7.4.0
pytest==9.2.0
tensorflow==2.22.0
scikit-learn==1.10.0
pyserial==3.5
seaborn
"

cd "$(dirname "${BASH_SOURCE[0]}")"
if [ ! -d .venv ]; then
    python3 -m venv .venv
fi
if [ env.sh -nt .venv/.installed ]; then
    .venv/bin/pip install -q $PACKAGES && touch .venv/.installed
fi
# ROS (sourced in ~/.bashrc) sets PYTHONPATH, which would shadow the venv packages.
unset PYTHONPATH
source .venv/bin/activate
