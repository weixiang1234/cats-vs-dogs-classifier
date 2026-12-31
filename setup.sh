#!/bin/sh
set -eu
cd "$(dirname "$0")"

python3.12 -I -m venv .venv
python=.venv/bin/python
"$python" -I -m pip install --upgrade 'pip>=26.2'

# Get the two CPU builds from PyTorch. Resolve everything else on PyPI.
"$python" -I -m pip install --timeout 90 --no-deps --index-url https://download.pytorch.org/whl/cpu \
    -c requirements.txt torch torchvision
"$python" -I -m pip install --upgrade -r requirements.txt
"$python" -I -m pip check

if [ ! -f "$HOME/.cache/cats-vs-dogs/resnet18.safetensors" ]; then
    echo "If you don't have a checkpoint, train once with .venv/bin/python -m classifier.train"
fi
echo "Start with .venv/bin/python app.py or specify a checkpoint with --weights PATH."
