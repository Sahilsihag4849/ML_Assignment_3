"""Q4 bonus: kernel SVMs, hard class-pairs, and unsupervised clustering."""
import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT","6")
import itertools
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score,silhouette_score,confusion_matrix
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from config import SEED,CKPT_DIR,DEVICE,CIFAR10_CLASSES,QUICK_TEST,RESULTS_DIR
from common.data import load_cifar10,to_float
from common.models import ConvAutoencoder
from common.utils import get_logger,save_json,load_json,Timer
from common.plotting import plt,save_fig,image_grid,heatmap,SERIES,TEXT_MUTED
Q="q4";log=get_logger(Q)
N_SVM_TRAIN=1000 if QUICK_TEST else 10000
KERNELS={"linear":dict(kernel="linear"),"rbf":dict(kernel="rbf",gamma="scale"),"poly3":dict(kernel="poly",degree=3,gamma="scale",coef0=1.0)}
C_VALUES=[.01,.1,1.,10.,100.];N_HARD_PAIRS=3;CLUSTER_KS=[5,8,10,12,15,20];SILHOUETTE_SAMPLE=5000;SWEEP_CACHE="svm_sweep_cache.json"

@torch.no_grad()
def get_features(data):
    summary=load_json("q3","q3a_results.json")
    if not summary:raise FileNotFoundError("Run Q3 first; missing outputs/results/q3/q3a_results.json")
    d=int(summary["selected_bottleneck"]);ae=ConvAutoencoder(d).to(DEVICE)
    path=CKPT_DIR/f"q3_ae_{d}.pt"
    if not path.exists():raise FileNotFoundError(f"Missing selected Q3 checkpoint: {path}")
    ae.load_state_dict(torch.load(path,map_location=DEVICE,weights_only=True));ae.eval()
    feats={}
    for split in ["train","val","test"]:
        x,y=data[split];parts=[]
        for i in range(0,len(x),1000):parts.append(ae.encode(to_float(x[i:i+1000])).float().cpu())
        feats[split]=(torch.cat(parts).numpy(),y.cpu().numpy())
    log.info("Features from Q3 AE z=%d, dim=%d",d,feats["train"][0].shape[1]);return feats,d

def stratified_subset(y,n,seed):
    idx,_=train_test_split(np.arange(len(y)),train_size=n,stratify=y,random_state=seed);return np.sort(idx)


def part_a(F_sub,y_sub,F_val,y_val,F_test,y_test):
    log.info("Q4(a): kernel x C sweep")
    cache=load_json(Q,SWEEP_CACHE) if (RESULTS_DIR/Q/SWEEP_CACHE).exists() else {};sweep=[]
    for kn,kp in KERNELS.items():
        for C in C_VALUES:
            key=f"{kn}_C{C}"
            if key in cache:sweep.append(cache[key]);log.info("Loaded cached %s",key);continue
            svm=SVC(C=C,cache_size=1000,**kp)
            with Timer() as t:svm.fit(F_sub,y_sub)
            row={"kernel":kn,"C":C,"train_acc":float(svm.score(F_sub,y_sub)),"val_acc":float(svm.score(F_val,y_val)),"n_support_vectors":int(svm.n_support_.sum()),"sv_fraction":float(svm.n_support_.sum()/len(y_sub)),"fit_seconds":t.seconds}
            sweep.append(row);cache[key]=row;save_json(cache,Q,SWEEP_CACHE);log.info("%s C=%g train=%.3f val=%.3f SV=%.2f%% time=%.1fs",kn,C,row["train_acc"],row["val_acc"],100*row["sv_fraction"],t.seconds)
    best=max(sweep,key=lambda r:r["val_acc"]);log.info("Selected SVM %s C=%g",best["kernel"],best["C"])
    svm=SVC(C=best["C"],cache_size=1000,decision_function_shape="ovo",**KERNELS[best["kernel"]]);svm.fit(F_sub,y_sub);pred=svm.predict(F_test);acc=float((pred==y_test).mean())
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for i,kn in enumerate(KERNELS):
        rows=[r for r in sweep if r["kernel"]==kn];axes[0].plot(C_VALUES,[r["val_acc"] for r in rows],"o-",color=SERIES[i],label=f"{kn} val");axes[0].plot(C_VALUES,[r["train_acc"] for r in rows],"o--",color=SERIES[i],lw=1)
        axes[1].plot(C_VALUES,[r["sv_fraction"] for r in rows],"o-",color=SERIES[i],label=kn)
    axes[0].set(xscale="log",xlabel="C",ylabel="accuracy",ylim=(0,1.02),title="Accuracy vs C (solid val, dashed train)");axes[1].set(xscale="log",xlabel="C",ylabel="SV fraction",ylim=(0,1.02),title="Support-vector fraction");axes[0].legend();axes[1].legend();save_fig(fig,Q,"q4a_svm_sweep")
    cm=confusion_matrix(y_test,pred,labels=np.arange(10));heatmap(cm,CIFAR10_CLASSES,CIFAR10_CLASSES,Q,"q4a_svm_confusion",f"Selected SVM {best['kernel']} C={best['C']}",xlabel="predicted",ylabel="true")
    return svm,sweep,best,pred,acc,cm


def pair_column(a,b,n_classes=10):return list(itertools.combinations(range(n_classes),2)).index((a,b))

def class_geometry(F,y):
    means=np.stack([F[y==c].mean(0) for c in range(10)]);spread=np.array([np.sqrt(((F[y==c]-means[c])**2).sum(1).mean()) for c in range(10)])
    return {(a,b):float(np.linalg.norm(means[a]-means[b])/((spread[a]+spread[b])/2)) for a,b in itertools.combinations(range(10),2)}

def knn_mixing(Fq,yq,Fr,yr,a,b,k=10):
    q=Fq[yq==a];ref=torch.tensor(Fr,device=DEVICE);vals=[]
    for i in range(0,len(q),500):
        dist=torch.cdist(torch.tensor(q[i:i+500],device=DEVICE),ref);ids=dist.topk(k,largest=False).indices.cpu().numpy();vals.append((yr[ids]==b).mean(1))
    return float(np.concatenate(vals).mean())

def part_b(svm,cm,F_sub,y_sub,x_sub,F_test,y_test,x_test,pred):
    sym=cm+cm.T;pairs=sorted(itertools.combinations(range(10),2),key=lambda p:-sym[p])[:N_HARD_PAIRS];sep=class_geometry(F_sub,y_sub);allpairs=list(itertools.combinations(range(10),2))
    pair_err=[sym[p]/(cm[p[0]].sum()+cm[p[1]].sum()) for p in allpairs];rho,pval=spearmanr([sep[p] for p in allpairs],pair_err)
    if not np.isfinite(rho): rho,pval=0.0,1.0
    dec_sub=svm.decision_function(F_sub);dec_test=svm.decision_function(F_test);svmask=np.zeros(len(y_sub),bool);svmask[svm.support_]=True;out=[]
    for a,b in pairs:
        col=pair_column(a,b);sign=1 if dec_sub[y_sub==a,col].mean()>0 else -1;s_sub=sign*dec_sub[:,col];s_te=sign*dec_test[:,col]
        cand=np.where(svmask & np.isin(y_sub,[a,b]))[0];svnear=cand[np.argsort(np.abs(s_sub[cand]))[:8]]
        candt=np.where(np.isin(y_test,[a,b]))[0];tenear=candt[np.argsort(np.abs(s_te[candt]))[:8]]
        inpair=np.isin(y_test,[a,b]);binary=float(((s_te[inpair]>0)==(y_test[inpair]==a)).mean())
        info={"pair":[CIFAR10_CLASSES[a],CIFAR10_CLASSES[b],],"test_errors_a_as_b":int(cm[a,b]),"test_errors_b_as_a":int(cm[b,a]),"pairwise_ovo_test_acc":binary,"n_support_vectors_of_pair_classes":int(len(cand)),"n_pair_svs_on_or_inside_margin":int((svmask&np.isin(y_sub,[a,b])&(np.abs(s_sub)<=1)).sum()),"separation_ratio":sep[(a,b)],"separation_ratio_rank_of_45":int(sorted(sep.values()).index(sep[(a,b)])+1),"knn_mixing_a_to_b":knn_mixing(F_test,y_test,F_sub,y_sub,a,b),"knn_mixing_b_to_a":knn_mixing(F_test,y_test,F_sub,y_sub,b,a),"nearest_svs":[{"label":CIFAR10_CLASSES[y_sub[i]],"score":float(s_sub[i])} for i in svnear],"nearest_test":[{"true":CIFAR10_CLASSES[y_test[i]],"pred":CIFAR10_CLASSES[pred[i]],"score":float(s_te[i])} for i in tenear]}
        out.append(info);log.info("Hard pair %s errors %d+%d OvO %.3f separation %.3f",info["pair"],info["test_errors_a_as_b"],info["test_errors_b_as_a"],binary,sep[(a,b)])
        imgs=np.concatenate([to_float(x_sub[torch.as_tensor(svnear,device=x_sub.device)]).cpu().numpy(),to_float(x_test[torch.as_tensor(tenear,device=x_test.device)]).cpu().numpy()]);titles=[f"SV {CIFAR10_CLASSES[y_sub[i]]}, score={s_sub[i]:+.2f}" for i in svnear]+[f"test {CIFAR10_CLASSES[y_test[i]]}->{CIFAR10_CLASSES[pred[i]]}, score={s_te[i]:+.2f}" for i in tenear]
        image_grid(imgs,titles,Q,f"q4b_pair_{CIFAR10_CLASSES[a]}_{CIFAR10_CLASSES[b]}",ncols=8,suptitle=f"{CIFAR10_CLASSES[a]} vs {CIFAR10_CLASSES[b]}: SVs / nearest-boundary test samples",title_size=6)
    fig,ax=plt.subplots(figsize=(6,4));ax.scatter([sep[p] for p in allpairs],pair_err,s=24,color=SERIES[0])
    for a,b in pairs:
        ix=allpairs.index((a,b));ax.annotate(f"{CIFAR10_CLASSES[a]}-{CIFAR10_CLASSES[b]}",(sep[(a,b)],pair_err[ix]),xytext=(4,3),textcoords="offset points",fontsize=8)
    ax.set(xlabel="class separation ratio",ylabel="pairwise test confusion",title=f"Geometry vs errors (Spearman rho={rho:.2f})");save_fig(fig,Q,"q4b_geometry_vs_errors")
    return out,{"spearman_rho":float(rho),"p_value":float(pval)}


def make_clusterer(method,k):
    return KMeans(n_clusters=k,n_init=4,random_state=SEED) if method=="kmeans" else GaussianMixture(n_components=k,covariance_type="diag",random_state=SEED,max_iter=200)

def part_c(Ftr,Fva,Fte,yte,svm_cm,svm_pred):
    rng=np.random.RandomState(SEED);ids=rng.choice(len(Fva),min(SILHOUETTE_SAMPLE,len(Fva)),replace=False);selection=[]
    for method in ["kmeans","gmm_diag"]:
        for k in CLUSTER_KS:
            m=make_clusterer(method,k)
            with Timer() as t:m.fit(Ftr)
            labels=m.predict(Fva);used=len(np.unique(labels));sil=silhouette_score(Fva[ids],labels[ids]) if used>1 else -1
            selection.append({"method":method,"k":k,"val_silhouette":float(sil),"clusters_used_on_val":used,"fit_seconds":t.seconds});log.info("%s k=%d silhouette=%.4f",method,k,sil)
    best=max(selection,key=lambda r:r["val_silhouette"]);final=make_clusterer(best["method"],best["k"]);final.fit(Ftr);clusters=final.predict(Fte)
    ari=adjusted_rand_score(yte,clusters);nmi=normalized_mutual_info_score(yte,clusters);svmari=adjusted_rand_score(yte,svm_pred);svmnmi=normalized_mutual_info_score(yte,svm_pred)
    contingency=np.zeros((best["k"],10),int)
    for c,y in zip(clusters,yte):contingency[c,y]+=1
    dist=contingency/contingency.sum(0,keepdims=True);pairs=[]
    for a,b in itertools.combinations(range(10),2):
        overlap=float(np.minimum(dist[:,a],dist[:,b]).sum());conf=float((svm_cm[a,b]+svm_cm[b,a])/(svm_cm[a].sum()+svm_cm[b].sum()))
        pairs.append({"pair":[CIFAR10_CLASSES[a],CIFAR10_CLASSES[b],],"cluster_overlap":overlap,"svm_confusion_rate":conf})
    ov=np.array([r["cluster_overlap"] for r in pairs]);sc=np.array([r["svm_confusion_rate"] for r in pairs]);
    ovstd=ov.std() or 1.0;scstd=sc.std() or 1.0;z=(ov-ov.mean())/ovstd-(sc-sc.mean())/scstd
    for r,zz in zip(pairs,z):r["disagreement_z"]=float(zz)
    rho,pval=spearmanr(ov,sc);
    if not np.isfinite(rho): rho,pval=0.0,1.0
    merged=max(pairs,key=lambda r:r["disagreement_z"]);svmconf=min(pairs,key=lambda r:r["disagreement_z"])
    perclass=[{"class":CIFAR10_CLASSES[c],"svm_recall":float(svm_cm[c,c]/svm_cm[c].sum()),"largest_cluster_share":float(dist[:,c].max()),"largest_cluster":int(dist[:,c].argmax())} for c in range(10)]
    heatmap(contingency,[f"cluster {i}" for i in range(best["k"])],CIFAR10_CLASSES,Q,"q4c_contingency",f"Test contingency: {best['method']} k={best['k']}",xlabel="true class",ylabel="cluster")
    fig,ax=plt.subplots(figsize=(7,4))
    for i,method in enumerate(["kmeans","gmm_diag"]):
        rows=[r for r in selection if r["method"]==method];ax.plot([r["k"] for r in rows],[r["val_silhouette"] for r in rows],"o-",color=SERIES[i],label=method)
    ax.set(xlabel="k",ylabel="validation silhouette",title="Q4(c): clustering model selection");ax.legend();save_fig(fig,Q,"q4c_selection")
    fig,ax=plt.subplots(figsize=(6,4));ax.scatter(sc,ov,s=24,color=SERIES[0])
    for r in [merged,svmconf]:ax.annotate("-".join(r["pair"]),(r["svm_confusion_rate"],r["cluster_overlap"]),xytext=(4,3),textcoords="offset points",fontsize=8)
    ax.set(xlabel="SVM pairwise confusion",ylabel="cluster overlap",title=f"SVM vs clustering (rho={rho:.2f})");save_fig(fig,Q,"q4c_svm_vs_clustering")
    log.info("Cluster test ARI %.4f NMI %.4f; selected %s k=%d",ari,nmi,best["method"],best["k"])
    return {"selection":selection,"selected":best,"test_ari":float(ari),"test_nmi":float(nmi),"svm_partition_ari":float(svmari),"svm_partition_nmi":float(svmnmi),"contingency":contingency.tolist(),"per_class":perclass,"pairs":pairs,"spearman_overlap_vs_svm_confusion":{"rho":float(rho),"p_value":float(pval)},"pair_merged_by_clustering_not_svm":merged,"pair_more_confused_by_svm_than_clustering":svmconf}


def main():
    log.info("Q4 seed=%d",SEED);data=load_cifar10();feats,bottleneck=get_features(data);(Xtr,ytr),(Xv,yv),(Xt,yt)=feats["train"],feats["val"],feats["test"]
    subset=stratified_subset(ytr,N_SVM_TRAIN,SEED);scaler=StandardScaler().fit(Xtr[subset]);A=scaler.transform(Xtr[subset]).astype(np.float32);B=scaler.transform(Xv).astype(np.float32);T=scaler.transform(Xt).astype(np.float32);ys=ytr[subset]
    log.info("SVM subset=%d class counts=%s",len(subset),np.bincount(ys).tolist())
    svm,sweep,best,pred,acc,cm=part_a(A,ys,B,yv,T,yt)
    xsub=data["train"][0][torch.as_tensor(subset,device=data["train"][0].device)];hard,geometry=part_b(svm,cm,A,ys,xsub,T,yt,data["test"][0],pred)
    clustering=part_c(scaler.transform(Xtr).astype(np.float32),B,T,yt,cm,pred)
    save_json({"representation":f"Q3(a) selected AE bottleneck z={bottleneck}, standardised","svm_subset_size":N_SVM_TRAIN,"svm_subset_indices_into_train_split":subset.tolist(),"sweep":sweep,"selected_svm":best,"selected_svm_test_acc":acc,"test_confusion":cm.tolist(),"hard_pairs":hard,"geometry_vs_errors":geometry,"clustering":clustering},Q,"q4_results.json")
    log.info("Q4 complete")
if __name__=="__main__":main()
