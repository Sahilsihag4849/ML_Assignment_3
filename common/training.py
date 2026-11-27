import torch, numpy as np
from torch.utils.data import TensorDataset,DataLoader
from torch.nn import functional as F
from config import DEVICE,USE_AMP,SEED
from common.data import to_float

def make_prepare(normalizer, transform=None, augment=False):
    """Build preprocessing. `augment` may be bool or a callable transformation."""
    def prep(x, training=False):
        x = to_float(x)
        if transform is not None:
            x = transform(x)
        if training and augment:
            if callable(augment):
                x = augment(x)
            else:
                # CIFAR-10 random crop (4px reflect padding) + horizontal flip.
                x = torch.nn.functional.pad(x, (4, 4, 4, 4), mode="reflect")
                n = x.shape[0]
                tops = torch.randint(0, 9, (n,), device=x.device)
                left = torch.randint(0, 9, (n,), device=x.device)
                x = torch.stack([x[i, :, tops[i]:tops[i]+32, left[i]:left[i]+32] for i in range(n)])
                flip = torch.rand(n, device=x.device) < 0.5
                x[flip] = x[flip].flip(-1)
        return normalizer(x)
    return prep

def _eval(model,x,y,prepare,batch=512):
    model.eval(); outs=[]; loss_sum=0
    with torch.no_grad():
        for i in range(0,len(x),batch):
            xb=prepare(x[i:i+batch],False); yb=y[i:i+batch]
            z=model(xb); loss_sum+=F.cross_entropy(z,yb,reduction="sum").item()
            outs.append(z)
    logits=torch.cat(outs)
    return {"acc":(logits.argmax(1)==y).float().mean().item(),"loss":loss_sum/len(y)}

def evaluate(model,x,y,prepare): return _eval(model,x,y,prepare)
def predict_logits(model,x,prepare,batch=512):
    model.eval(); out=[]
    with torch.no_grad():
        for i in range(0,len(x),batch):
            xb=prepare(x[i:i+batch],False)
            with torch.autocast(DEVICE.type,enabled=USE_AMP): out.append(model(xb).float())
    return torch.cat(out)

def train_classifier(model,train,val,prepare,epochs=30,lr=1e-3,weight_decay=5e-4,batch_size=128,
                    logger=None,tag="",schedule="cosine",epoch_callback=None):
    x,y=train; xv,yv=val; model.to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=weight_decay)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs) if schedule=="cosine" else None
    ds=TensorDataset(x,y); hist=[]
    g=torch.Generator().manual_seed(SEED)
    for ep in range(1,epochs+1):
        model.train()
        loader=DataLoader(ds,batch_size=batch_size,shuffle=True,generator=g)
        total=0; correct=0; loss_sum=0
        for xb,yb in loader:
            xb=prepare(xb,True); opt.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE.type,enabled=USE_AMP): logits=model(xb); loss=F.cross_entropy(logits,yb)
            loss.backward(); opt.step()
            loss_sum+=loss.item()*len(yb); correct+=(logits.argmax(1)==yb).sum().item(); total+=len(yb)
        if sched: sched.step()
        valm=_eval(model,xv,yv,prepare)
        row={"epoch":ep,"train_loss":loss_sum/total,"train_acc":correct/total,"val_loss":valm["loss"],"val_acc":valm["acc"]}
        if epoch_callback: row.update(epoch_callback(model,ep))
        hist.append(row)
        if logger and (ep==1 or ep%5==0 or ep==epochs): logger.info(f"{tag} epoch {ep}/{epochs} train={row['train_acc']:.3f} val={row['val_acc']:.3f}")
    return hist

def train_autoencoder(model,xtr,xval,epochs=30,lr=1e-3,logger=None,tag="",train_corrupt=None,val_corrupt=None):
    model.to(DEVICE); opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=0)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    hist=[]; g=torch.Generator().manual_seed(SEED)
    for ep in range(1,epochs+1):
        model.train(); total=0; sumloss=0
        for ix in torch.randperm(len(xtr),generator=g).split(128):
            ix=ix.to(DEVICE); clean=xtr[ix].float()/255.
            inp=train_corrupt(clean) if train_corrupt else clean
            opt.zero_grad(); out=model(inp); loss=F.mse_loss(out,clean); loss.backward(); opt.step()
            sumloss+=loss.item()*len(ix); total+=len(ix)
        sched.step()
        model.eval()
        with torch.no_grad():
            val_loss=0
            for start in range(0,len(xval),512):
                clean=xval[start:start+512].float()/255.
                inp=val_corrupt(clean,start) if val_corrupt else clean
                val_loss+=F.mse_loss(model(inp),clean,reduction="sum").item()
        row={"epoch":ep,"train_mse":sumloss/total,"val_mse":val_loss/(len(xval)*3*32*32)}
        hist.append(row)
        if logger and (ep==1 or ep%5==0 or ep==epochs): logger.info(f"{tag} epoch {ep}/{epochs} train_mse={row['train_mse']:.5f} val_mse={row['val_mse']:.5f}")
    return hist

def reconstruction_mse(model,x):
    model.eval(); mse=0
    with torch.no_grad():
        for i in range(0,len(x),512):
            a=x[i:i+512].float()/255.; mse+=F.mse_loss(model(a),a,reduction="sum").item()
    return mse/(len(x)*3*32*32)
