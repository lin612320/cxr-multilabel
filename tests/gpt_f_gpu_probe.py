import os,json,torch,time
from pathlib import Path
assert os.getenv('SLURM_JOB_ID') and torch.cuda.is_available();torch.set_num_threads(4)
x=torch.randn(16,64,32,32,device='cuda',requires_grad=True);m=torch.nn.Conv2d(64,128,3).cuda()
with torch.autocast('cuda',dtype=torch.float16): y=m(x).float().square().mean()
y.backward();torch.cuda.synchronize();assert torch.isfinite(x.grad).all()
a=torch.randn(2,6,581,64,device='cuda',dtype=torch.float16);o=torch.nn.functional.scaled_dot_product_attention(a,a,a);assert torch.isfinite(o).all()
r=dict(job=os.environ['SLURM_JOB_ID'],torch=torch.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(),capability=torch.cuda.get_device_capability(),arch=torch.cuda.get_arch_list(),convolution_backward=True,sdpa_forward=True);Path('results/gpt_20261030_f/gpu_probe.json').write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)
