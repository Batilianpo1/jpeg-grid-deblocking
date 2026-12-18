"""Adapters for public grayscale JPEG deblocking checkpoints. No fitting."""
import numpy as np
import torch
from models.network_dncnn import DnCNN
from models.network_fbcnn import FBCNN
from models.network_unet import UNetRes
from prepare import WEIGHTS, check

def freeze(seed=2026):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

class Restorer:
    def __init__(self, name, cache, device, precision='fp32'):
        self.name = name
        self.device = torch.device(device)
        self.dtype = torch.float16 if precision == 'fp16' else torch.float32
        if name in ('fb', 'fb_fixed', 'double'):
            self.model = FBCNN(in_nc=1, out_nc=1, nb=4)
        elif name == 'dr':
            self.model = UNetRes(in_nc=2, out_nc=1, nb=4, bias=False)
        elif name == 'dn':
            self.model = DnCNN(in_nc=1, out_nc=1, nc=64, nb=20, act_mode='R')
        else:
            raise ValueError(name)
        filename, _, digest = WEIGHTS['fb' if name=='fb_fixed' else name]
        f = cache / 'weights' / filename
        if not check(f,digest):
            raise RuntimeError(f'Missing or corrupt file {f}. Run prepare.py.')
        self.model.load_state_dict(torch.load(f, map_location='cpu', weights_only=True), strict=True)
        self.model.eval().requires_grad_(False)
        self.model.to(device=device, dtype=self.dtype, memory_format=torch.channels_last)

    @torch.inference_mode()
    def infer(self, images, quality):
        """Return float intensities in [0,255] and predicted JPEG qualities."""
        x = torch.from_numpy(np.stack(images)[:,None]).to(self.device, torch.float32).div_(255)
        x = x.to(self.dtype, memory_format=torch.channels_last)
        q = torch.full((len(images),1), (100-quality)/100., dtype=x.dtype, device=x.device)
        pred = None
        if self.name=='dr':
            inp = torch.cat([x, q[:,:,None,None].expand_as(x)], 1)
            y = self.model(inp.contiguous(memory_format=torch.channels_last))
        elif self.name=='dn':
            y = self.model(x)
        elif self.name=='fb_fixed':
            y,pred = self.model(x,q)
        else:
            y,pred = self.model(x)
        ys = y[:,0].float().clamp(0,1).mul_(255).cpu().numpy()
        if not np.isfinite(ys).all():
            raise ArithmeticError('Non-finite network output')
        values = (1-pred.float().cpu().numpy().ravel())*100 if pred is not None else [None]*len(ys)
        return ys,values
