import json, random, time, logging
from pathlib import Path
import numpy as np
import torch
from config import RESULTS_DIR, CKPT_DIR, OUTPUT_DIR, SEED

def set_seed(seed=SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def get_logger(name):
    log = logging.getLogger(name); log.setLevel(logging.INFO)
    if not log.handlers:
        fmt=logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        sh=logging.StreamHandler(); sh.setFormatter(fmt); log.addHandler(sh)
        OUTPUT_DIR.mkdir(exist_ok=True,parents=True)
        fh=logging.FileHandler(OUTPUT_DIR/f"{name}.log",encoding="utf8"); fh.setFormatter(fmt); log.addHandler(fh)
    return log

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def save_json(obj, q, filename):
    p=RESULTS_DIR/q/filename; p.parent.mkdir(parents=True,exist_ok=True)
    def conv(x):
        if isinstance(x, (np.integer,)): return int(x)
        if isinstance(x, (np.floating,)): return float(x)
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, torch.Tensor): return x.detach().cpu().tolist()
        if isinstance(x, Path): return str(x)
        return str(x)
    p.write_text(json.dumps(obj,indent=2,default=conv),encoding="utf8")
    return p

def load_json(q, filename):
    p=RESULTS_DIR/q/filename
    return json.loads(p.read_text(encoding="utf8")) if p.exists() else {}

class Timer:
    def __enter__(self): self.t=time.time(); return self
    def __exit__(self,*args): self.seconds=time.time()-self.t

def save_run(path, model, hist):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    torch.save({"state":model.state_dict(),"history":hist},path)

def load_run(path, model):
    path=Path(path)
    if not path.exists(): return None
    ck=torch.load(path,map_location="cpu",weights_only=False)
    model.load_state_dict(ck["state"])
    return ck.get("history")
