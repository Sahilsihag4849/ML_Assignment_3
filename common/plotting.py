import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import PLOT_DIR
SERIES=["#4c78a8","#f58518","#54a24b","#e45756","#72b7b2","#b279a2","#ff9da6","#9d755d"]
TEXT_MUTED="#555555"
def save_fig(fig,q,name):
    p=PLOT_DIR/q;p.mkdir(parents=True,exist_ok=True)
    fig.tight_layout();fig.savefig(p/f"{name}.png",dpi=160,bbox_inches="tight");plt.close(fig)
def plot_curves(histories,q,name,title):
    fig,ax=plt.subplots(figsize=(7,4))
    for i,(model,hist) in enumerate(histories.items()):
        ax.plot([r["epoch"] for r in hist],[r["train_acc"] for r in hist],ls="--",color=SERIES[i],label=f"{model} train")
        ax.plot([r["epoch"] for r in hist],[r["val_acc"] for r in hist],color=SERIES[i],label=f"{model} val")
    ax.set(xlabel="epoch",ylabel="accuracy",ylim=(0,1),title=title);ax.legend(fontsize=8);save_fig(fig,q,name)
def image_grid(images,titles,q,name,ncols=8,suptitle="",title_size=8):
    import numpy as np
    ims=np.asarray(images); n=len(ims); rows=(n+ncols-1)//ncols
    fig,axes=plt.subplots(rows,ncols,figsize=(ncols*1.4,rows*1.6))
    axes=np.array(axes).reshape(rows,ncols)
    for i,ax in enumerate(axes.flat):
        ax.axis("off")
        if i<n:
            img=ims[i].transpose(1,2,0)
            ax.imshow(np.clip(img,0,1))
            if titles and i<len(titles): ax.set_title(titles[i],fontsize=title_size)
    if suptitle: fig.suptitle(suptitle)
    save_fig(fig,q,name)
def heatmap(matrix,xlabels,ylabels,q,name,title,xlabel="",ylabel=""):
    fig,ax=plt.subplots(figsize=(8,6)); im=ax.imshow(matrix)
    ax.set_xticks(range(len(xlabels)),xlabels,rotation=45,ha="right");ax.set_yticks(range(len(ylabels)),ylabels)
    ax.set(title=title,xlabel=xlabel,ylabel=ylabel);fig.colorbar(im,ax=ax);save_fig(fig,q,name)
