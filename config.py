from pathlib import Path
import os, torch

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
RESULTS_DIR = OUTPUT_DIR / "results"
PLOT_DIR = OUTPUT_DIR / "plots"
CKPT_DIR = OUTPUT_DIR / "checkpoints"
DATA_DIR = ROOT / "data"
for p in (OUTPUT_DIR, RESULTS_DIR, PLOT_DIR, CKPT_DIR, DATA_DIR):
    p.mkdir(parents=True, exist_ok=True)

# Set this to numeric characters from your complete roll number, in order.
SEED = int(os.environ.get("ROLL_SEED", "26008"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = DEVICE.type == "cuda"
QUICK_TEST = os.environ.get("QUICK_TEST", "0") == "1"
CIFAR10_CLASSES = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]
