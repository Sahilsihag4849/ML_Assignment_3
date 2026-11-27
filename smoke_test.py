"""Fast repository sanity test. Does not download CIFAR-10 or train full models."""
import torch
from common.data import make_pixel_permutation,apply_pixel_permutation,block_shuffle,Normalizer
from common.models import MLP,SimpleCNN,ConvAutoencoder,mlp_width_matching
from common.training import make_prepare,train_classifier
from common.utils import count_params
import q1_mlp,q2_cnn_vs_mlp,q3_autoencoders,q4_svm_clustering

def main():
    torch.manual_seed(7)
    x=torch.randint(0,256,(12,3,32,32),dtype=torch.uint8);y=torch.randint(0,10,(12,))
    assert apply_pixel_permutation(x,make_pixel_permutation()).shape==x.shape
    assert block_shuffle(x,8,torch.Generator().manual_seed(3)).shape==x.shape
    norm=Normalizer(x);prep=make_prepare(norm,augment=lambda z:block_shuffle(z,8))
    assert prep(x,training=True).shape==x.shape
    cnn=SimpleCNN(width=8);width=mlp_width_matching(count_params(cnn));mlp=MLP((width,width))
    assert abs(count_params(cnn)-count_params(mlp))/count_params(cnn)<.02
    assert cnn(torch.randn(2,3,32,32)).shape==(2,10)
    assert mlp(torch.randn(2,3,32,32)).shape==(2,10)
    assert ConvAutoencoder(16)(torch.rand(2,3,32,32)).shape==(2,3,32,32)
    tiny=MLP((32,32));hist=train_classifier(tiny,(x,y),(x,y),make_prepare(norm),epochs=1,batch_size=6,logger=None)
    assert len(hist)==1 and "val_acc" in hist[0]
    print("Smoke test passed: imports, preprocessing, parameter matching, model shapes, and one training epoch.")
if __name__=="__main__":main()
