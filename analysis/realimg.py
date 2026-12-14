import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter, zoom
def load(path='3_IM-1384-1001.dcm.png', S=256):
    im=Image.open(path).convert('L').resize((S,S),Image.BOX)   # area resize as in the pipeline
    return np.asarray(im,dtype=np.float32)/255.
def prior(h=8,w=8):
    v=np.linspace(0,1,h)[:,None]; u=np.linspace(0,1,w)[None,:]
    g=lambda cu,cv,su,sv: np.exp(-0.5*(((u-cu)/su)**2+((v-cv)/sv)**2))
    P=np.stack([g(.30,.45,.12,.22),g(.70,.45,.12,.22),g(.52,.58,.09,.24),np.full((h,w),.15)])+1e-4
    return P/P.sum(0,keepdims=True)
def upsample(m,S=256):
    # bilinear, align_corners=False equivalent
    import torch, torch.nn.functional as F
    return F.interpolate(torch.tensor(m)[None,None].float(),size=(S,S),mode='bilinear',align_corners=False)[0,0].numpy()
def blur(x,S=256):
    k=max(3,(S//8)|1); return uniform_filter(x,size=k,mode='nearest')
def counterfactual(x,r=0,S=256):
    M=upsample(prior()[r],S); M=M/M.max(); return M,(1-M)*x+M*blur(x,S)
def partition_rgb(x,S=256,alpha=0.75):
    P=np.stack([upsample(p,S) for p in prior()])
    cols=np.array([[15,139,141],[58,157,93],[200,85,61],[0,0,0]])/255.
    rgb=np.repeat(x[...,None],3,-1)
    ov=(P[...,None]*cols[:,None,None,:]).sum(0)
    w=alpha*(1-P[3])[...,None]
    return np.clip(rgb*(1-w)+ov*w*1.6,0,1)
def partition_contour(x,S=256):
    """grey radiograph; region outlines are drawn by the figure script"""
    return x
