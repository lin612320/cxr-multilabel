import os,subprocess,ctypes,json
print('GPU_DRIVER',subprocess.run(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],capture_output=True,text=True).stdout,flush=True)
print('LD_LIBRARY_PATH',os.environ.get('LD_LIBRARY_PATH'),flush=True)
try:
 d=ctypes.CDLL('libcuda.so.1');print('CUINIT',d.cuInit(0),flush=True);print('CUDA_MAPS',''.join(l for l in open('/proc/self/maps') if 'libcuda.so' in l),flush=True)
except Exception as e:print(type(e).__name__,str(e),flush=True)
env=dict(os.environ);env.pop('LD_LIBRARY_PATH',None);env.pop('LD_PRELOAD',None)
p=subprocess.run(['/home/scc/pb24010438/projects/cxr-venv/bin/python','tests/gpt_f_gpu_probe.py'],env=env,capture_output=True,text=True);print('CLEAN_ENV_RESULT',p.returncode,p.stdout,p.stderr,flush=True)
