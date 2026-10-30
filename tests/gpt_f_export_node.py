"""Probe an allocated GPU before touching the immutable candidate directory."""
import os,runpy,socket,subprocess
import torch
assert os.getenv('SLURM_JOB_ID')
print('EXPORT_NODE',socket.gethostname(),os.environ['SLURM_JOB_ID'],torch.__version__,torch.version.cuda,flush=True)
print('DRIVER',subprocess.run(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],capture_output=True,text=True).stdout,flush=True)
torch.set_num_threads(4)
assert torch.cuda.is_available()
x=torch.randn(16,16,device='cuda');x=x@x;torch.cuda.synchronize()
assert torch.isfinite(x).all()
print('CUDA_KERNEL_PASS',torch.cuda.get_device_name(),flush=True)
del x
runpy.run_path('tests/gpt_f_export.py',run_name='__main__')
