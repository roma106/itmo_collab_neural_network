# Photonic NN

Research project for comparing standard and experimentally measured activation functions in neural networks.

## Stage 1 — environment setup

Python 3.12, Git, VS Code with the Python extension. The initial CPU build requires no GPU or CUDA setup. Run the commands from the project root in PowerShell on Windows.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe src/main.py
```

Using the virtual environment's Python directly avoids PowerShell activation policy issues. In VS Code, select `.venv` via **Python: Select Interpreter** if necessary.

Expected final lines in the original stage 1 (environment check):

```text
Device: cpu
ReLU: [0.0, 0.0, 3.0]
Gradients: [0.0, 0.0, 1.0]
Environment check passed.
```

The original stage 1 check ran a tensor operation and automatic differentiation. The current entry point instead loads MNIST as described below. For a CUDA build later, use the matching installation instructions at https://pytorch.org/get-started/previous-versions/.

## Git

```powershell
git init
git add .
git commit -m "Initialize project and verify PyTorch environment"
```

## Stage 2 — MNIST data preparation

From the project root, using the existing virtual environment:

```powershell
.\.venv\Scripts\python.exe src/main.py
```

The first run downloads MNIST into `data/` (internet required). Later runs use the local copy. No new dependencies are needed.

The original 60,000 training images are split into 55,000 training and 5,000 validation images with a fixed seed (42). The official 10,000 test images are kept separate for final evaluation. Only the training loader shuffles its data. Each image is converted into a float tensor with shape `[1, 28, 28]` and pixel values in `[0, 1]`. The default batch size is 128.

The program prints dataset sizes and the shapes of the first training batch. No model is trained yet.

## Stage 3 — Activation comparison and perovskite model

Additional dependencies required: `scipy` and `matplotlib` (add them to `requirements.txt` or install directly).

```powershell
.\.venv\Scripts\python.exe -m pip install scipy matplotlib
.\.venv\Scripts\python.exe src/main.py