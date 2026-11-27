import numpy as np, torch
from sklearn.metrics import confusion_matrix as sk_cm

def confidence_report(logits,y):
    p=torch.softmax(logits,1); pred=p.argmax(1); conf=p.max(1).values
    correct=pred.eq(y); acc=correct.float().mean().item()
    nll=torch.nn.functional.cross_entropy(logits,y).item()
    # ECE, 15 equal-width bins
    ece=0.
    for lo in torch.linspace(0,1,16,device=conf.device)[:-1]:
        hi=lo+1/15
        m=(conf>lo)&(conf<=hi)
        if m.any(): ece+=m.float().mean().item()*abs(correct[m].float().mean().item()-conf[m].mean().item())
    return {"acc":acc,"nll":nll,"mean_confidence":conf.mean().item(),
            "confidence_when_correct":conf[correct].mean().item() if correct.any() else 0.,
            "confidence_when_wrong":conf[~correct].mean().item() if (~correct).any() else 0.,
            "ece":ece}
def per_class_accuracy(pred,y):
    return [float((pred[y==c]==c).mean()) if (y==c).any() else 0. for c in range(10)]
def confusion_matrix(pred,y): return sk_cm(y,pred,labels=np.arange(10))
