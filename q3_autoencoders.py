"""Q3: convolutional autoencoders, denoising and frozen-representation probes."""
import numpy as np
import torch
import torch.nn.functional as F
from config import SEED, CKPT_DIR, DEVICE, USE_AMP
from common.data import load_cifar10, Normalizer, to_float, add_gaussian_noise
from common.models import ConvAutoencoder, SimpleCNN
from common.training import train_autoencoder, reconstruction_mse, predict_logits
from common.metrics import confidence_report
from common.utils import set_seed, get_logger, count_params, save_json, save_run, load_run, Timer
from common.plotting import plt, save_fig, image_grid, SERIES, TEXT_MUTED

Q="q3"; log=get_logger(Q)
BOTTLENECKS=[16,128,1024]; EPOCHS_AE=10; LR_AE=1e-3; NOISE_SIGMA=.10; CNN_WIDTH=64
PROBE_EPOCHS=15; PROBE_WEIGHT_DECAYS=[0.,1e-4,1e-3,1e-2]; KNN_KS=[5,20,50]


def fixed_noise_corrupt(seed):
    def corrupt(x01,start):
        return add_gaussian_noise(x01,NOISE_SIGMA,generator=torch.Generator().manual_seed(seed+start))
    return corrupt

def train_noise(x01): return add_gaussian_noise(x01,NOISE_SIGMA)

@torch.no_grad()
def apply_in_batches(fn,x_uint8,batch_size=1000):
    out=[]
    for start in range(0,len(x_uint8),batch_size): out.append(fn(to_float(x_uint8[start:start+batch_size]),start).float())
    return torch.cat(out)

@torch.no_grad()
def run_ae(ae,x01):
    ae.eval();out=[]
    for start in range(0,len(x01),1000):
        with torch.autocast(DEVICE.type,enabled=USE_AMP): out.append(ae(x01[start:start+1000]).float())
    return torch.cat(out)

@torch.no_grad()
def classify(cnn,normalizer,x01):
    cnn.eval();out=[]
    for start in range(0,len(x01),1000):
        with torch.autocast(DEVICE.type,enabled=USE_AMP): out.append(cnn(normalizer(x01[start:start+1000])).float())
    return torch.cat(out)

@torch.no_grad()
def encode(ae,x_uint8):
    ae.eval();out=[]
    for start in range(0,len(x_uint8),1000):
        with torch.autocast(DEVICE.type,enabled=USE_AMP): out.append(ae.encode(to_float(x_uint8[start:start+1000])).float())
    return torch.cat(out)

def psnr_from_mse(mse): return float(10*np.log10(1.0/mse)) if mse>0 else float("inf")


def part_a(data):
    log.info("Q3(a): AE bottlenecks %s",BOTTLENECKS)
    aes,summary,histories={}, {}, {}
    for d in BOTTLENECKS:
        set_seed(SEED); ae=ConvAutoencoder(bottleneck=d)
        cache=CKPT_DIR/"q3_runs"/f"ae_{d}.pt"
        with Timer() as t:
            hist=load_run(cache,ae)
            if hist is None:
                hist=train_autoencoder(ae,data["train"][0],data["val"][0],epochs=EPOCHS_AE,lr=LR_AE,logger=log,tag=f"AE-{d}")
                save_run(cache,ae,hist)
        ae.to(DEVICE); summary[d]={"params":count_params(ae),"val_mse":hist[-1]["val_mse"],"val_psnr_db":psnr_from_mse(hist[-1]["val_mse"]),"train_mse":hist[-1]["train_mse"],"train_minutes":t.seconds/60}
        histories[d]=hist; aes[d]=ae; torch.save(ae.state_dict(),CKPT_DIR/f"q3_ae_{d}.pt")
        log.info("AE-%d params=%s val MSE=%.6f PSNR=%.2f dB",d,summary[d]["params"],summary[d]["val_mse"],summary[d]["val_psnr_db"])
    selected=min(BOTTLENECKS,key=lambda d:summary[d]["val_mse"])
    test_mse=reconstruction_mse(aes[selected],data["test"][0]);log.info("Selected z=%d; test MSE %.6f / PSNR %.2f",selected,test_mse,psnr_from_mse(test_mse))
    fig,ax=plt.subplots(figsize=(7,4))
    for i,d in enumerate(BOTTLENECKS):
        ax.plot([h["epoch"] for h in histories[d]],[h["val_mse"] for h in histories[d]],color=SERIES[i],label=f"z={d} val")
        ax.plot([h["epoch"] for h in histories[d]],[h["train_mse"] for h in histories[d]],"--",color=SERIES[i],lw=1,label=f"z={d} train")
    ax.set(xlabel="epoch",ylabel="MSE",yscale="log",title="Q3(a): reconstruction curves");ax.legend(fontsize=8);save_fig(fig,Q,"q3a_curves")
    x=to_float(data["val"][0][:8]); rows=[x]+[run_ae(aes[d],x) for d in BOTTLENECKS]
    titles=[t if i%8==0 else "" for i,t in enumerate([n for n in ["original"]+[f"z={d}" for d in BOTTLENECKS] for _ in range(8)])]
    image_grid(torch.cat(rows).cpu().numpy(),titles,Q,"q3a_reconstructions",ncols=8,suptitle="Validation originals and AE reconstructions")
    save_json({"config":{"bottlenecks":BOTTLENECKS,"epochs":EPOCHS_AE,"lr":LR_AE,"optimizer":"AdamW (wd=0)","schedule":"cosine","loss":"MSE"},"summary":summary,"selected_bottleneck":selected,"selected_test_mse":test_mse,"selected_test_psnr_db":psnr_from_mse(test_mse),"histories":histories},Q,"q3a_results.json")
    return aes,selected,summary


def part_b(data,normalizer,aes,selected):
    log.info("Q3(b): denoising AE, sigma=%.2f, z=%d",NOISE_SIGMA,selected)
    set_seed(SEED); dae=ConvAutoencoder(bottleneck=selected); cache=CKPT_DIR/"q3_runs"/f"dae_{selected}.pt"
    with Timer() as t:
        hist=load_run(cache,dae)
        if hist is None:
            hist=train_autoencoder(dae,data["train"][0],data["val"][0],epochs=EPOCHS_AE,lr=LR_AE,train_corrupt=train_noise,val_corrupt=fixed_noise_corrupt(SEED+1),logger=log,tag=f"DAE-{selected}")
            save_run(cache,dae,hist)
    dae.to(DEVICE);torch.save(dae.state_dict(),CKPT_DIR/f"q3_dae_{selected}.pt")
    cnn=SimpleCNN(CNN_WIDTH).to(DEVICE)
    ckpt=CKPT_DIR/"q2a_CNN_clean.pt"
    if not ckpt.exists(): raise FileNotFoundError("Run Q2 first; missing checkpoint: "+str(ckpt))
    cnn.load_state_dict(torch.load(ckpt,map_location=DEVICE,weights_only=True));log.info("Using frozen clean-trained Q2 CNN")
    xt,yt=data["test"];clean=apply_in_batches(lambda x,s:x,xt);noisy=apply_in_batches(fixed_noise_corrupt(SEED+2),xt)
    views={"clean":clean,"noisy":noisy,"AE(clean)":run_ae(aes[selected],clean),"AE(noisy)":run_ae(aes[selected],noisy),"DAE(noisy)":run_ae(dae,noisy),"DAE(clean)":run_ae(dae,clean)}
    results={}
    for name,x in views.items():
        rep=confidence_report(classify(cnn,normalizer,x),yt);mse=F.mse_loss(x,clean).item();rep.update(mse_to_clean=mse,psnr_to_clean_db=psnr_from_mse(mse) if mse else float("inf"));results[name]=rep
        log.info("TEST CNN on %-11s acc %.4f conf %.3f ECE %.4f MSE %.6f",name,rep["acc"],rep["mean_confidence"],rep["ece"],mse)
    names=list(views);fig,ax=plt.subplots(figsize=(8,4));accs=[results[n]["acc"] for n in names];ax.bar(range(len(names)),accs,color=SERIES[0],width=.6)
    for i,a in enumerate(accs):ax.text(i,a+.01,f"{a:.3f}",ha="center",fontsize=8,color=TEXT_MUTED)
    ax.set_xticks(range(len(names)),names,rotation=20,ha="right");ax.set_ylim(0,1);ax.set_ylabel("test accuracy");ax.set_title("Frozen Q2 CNN on clean/noisy/reconstructed images");save_fig(fig,Q,"q3b_classifier_accuracy")
    rows=[views[n][:8] for n in ["clean","noisy","AE(noisy)","DAE(noisy)"]];titles=[n if i%8==0 else "" for i,n in enumerate([k for k in ["clean","noisy","AE(noisy)","DAE(noisy)"] for _ in range(8)])]
    image_grid(torch.cat(rows).cpu().numpy(),titles,Q,"q3b_denoising_examples",ncols=8,suptitle=f"Clean | Gaussian noise sigma={NOISE_SIGMA} | AE | DAE")
    save_json({"config":{"corruption":"additive Gaussian clipped [0,1]","sigma":NOISE_SIGMA,"dae_bottleneck":selected,"epochs":EPOCHS_AE,"lr":LR_AE,"classifier":"Q2(a) clean-trained CNN, frozen"},"dae_history":hist,"dae_train_minutes":t.seconds/60,"test_results":results},Q,"q3b_results.json")
    return dae


def linear_probe(f_train,y_train,f_val,y_val,f_test,y_test):
    mean=f_train.mean(0,keepdim=True);std=f_train.std(0,keepdim=True).clamp_min(1e-6)
    f_train,f_val,f_test=[(f-mean)/std for f in (f_train,f_val,f_test)]
    best=None
    for wd in PROBE_WEIGHT_DECAYS:
        set_seed(SEED);clf=torch.nn.Linear(f_train.shape[1],10).to(DEVICE);opt=torch.optim.AdamW(clf.parameters(),lr=1e-3,weight_decay=wd);g=torch.Generator().manual_seed(SEED)
        for _ in range(PROBE_EPOCHS):
            for ix in torch.randperm(len(f_train),generator=g).split(256):
                ix=ix.to(DEVICE);loss=F.cross_entropy(clf(f_train[ix]),y_train[ix]);opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():val_acc=(clf(f_val).argmax(1)==y_val).float().mean().item();train_acc=(clf(f_train).argmax(1)==y_train).float().mean().item()
        if best is None or val_acc>best["val_acc"]:best={"weight_decay":wd,"train_acc":train_acc,"val_acc":val_acc,"model":clf}
    with torch.no_grad():best["test_acc"]=(best.pop("model")(f_test).argmax(1)==y_test).float().mean().item()
    return best

@torch.no_grad()
def knn_probe(f_train,y_train,f_val,y_val,f_test,y_test):
    def norm(f):return F.normalize(f-f_train.mean(0,keepdim=True),dim=1)
    tr,va,te=norm(f_train),norm(f_val),norm(f_test)
    def predict(q,k):
        out=[]
        for i in range(0,len(q),500):
            sims=q[i:i+500]@tr.T;labels=y_train[sims.topk(k,dim=1).indices];out.append(torch.mode(labels,dim=1).values)
        return torch.cat(out)
    best=None
    for k in KNN_KS:
        val=(predict(va,k)==y_val).float().mean().item()
        if best is None or val>best["val_acc"]:best={"k":k,"val_acc":val}
    best["test_acc"]=(predict(te,best["k"])==y_test).float().mean().item();return best


def part_c(data,aes,dae,selected,recon_summary):
    log.info("Q3(c): frozen representation probes")
    (xtr,ytr),(xva,yva),(xte,yte)=data["train"],data["val"],data["test"]
    set_seed(SEED);random_ae=ConvAutoencoder(selected).to(DEVICE)
    reps={f"AE z={d}":aes[d] for d in BOTTLENECKS};reps[f"DAE z={selected}"]=dae;reps[f"random encoder z={selected}"]=random_ae
    feature_fns={"raw pixels (3072)":lambda x:to_float(x).flatten(1)}
    for name,model in reps.items():feature_fns[name]=lambda x,m=model:encode(m,x)
    results={}
    for name,fn in feature_fns.items():
        ftr,fva,fte=fn(xtr),fn(xva),fn(xte)
        lin=linear_probe(ftr,ytr,fva,yva,fte,yte);knn=knn_probe(ftr,ytr,fva,yva,fte,yte)
        results[name]={"dim":ftr.shape[1],"linear_probe":lin,"knn_probe":knn}
        log.info("%-23s dim=%5d linear test=%.4f kNN test=%.4f",name,ftr.shape[1],lin["test_acc"],knn["test_acc"])
    for d in BOTTLENECKS:results[f"AE z={d}"]["val_recon_mse"]=recon_summary[d]["val_mse"]
    names=list(results);xx=np.arange(len(names));lin=[results[n]["linear_probe"]["test_acc"] for n in names];kn=[results[n]["knn_probe"]["test_acc"] for n in names]
    fig,ax=plt.subplots(figsize=(11,4));ax.bar(xx-.2,lin,.38,label="linear probe");ax.bar(xx+.2,kn,.38,label="k-NN probe")
    ax.set_xticks(xx,names,rotation=18,ha="right");ax.set_ylim(0,1);ax.set_ylabel("test accuracy");ax.set_title("Q3(c): label information in frozen codes");ax.legend();save_fig(fig,Q,"q3c_probes")
    fig,ax=plt.subplots(figsize=(6,4))
    for i,d in enumerate(BOTTLENECKS):
        r=results[f"AE z={d}"];ax.scatter(r["val_recon_mse"],r["linear_probe"]["test_acc"],s=60,color=SERIES[i]);ax.annotate(f"z={d}",(r["val_recon_mse"],r["linear_probe"]["test_acc"]),xytext=(5,4),textcoords="offset points")
    ax.set(xscale="log",xlabel="validation reconstruction MSE",ylabel="linear-probe test accuracy",title="Reconstruction quality vs class information");save_fig(fig,Q,"q3c_recon_vs_probe")
    save_json({"config":{"probe_epochs":PROBE_EPOCHS,"probe_weight_decays":PROBE_WEIGHT_DECAYS,"knn_ks":KNN_KS},"results":results},Q,"q3c_results.json")
    return results


def main():
    torch.backends.cudnn.benchmark=torch.cuda.is_available();log.info("Q3 device=%s seed=%s",DEVICE,SEED)
    data=load_cifar10();normalizer=Normalizer(data["train"][0]);aes,selected,recon_summary=part_a(data);dae=part_b(data,normalizer,aes,selected);part_c(data,aes,dae,selected,recon_summary);log.info("Q3 complete")
if __name__=="__main__":main()
