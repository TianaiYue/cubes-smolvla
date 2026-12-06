"""Local SmolVLA training. Python 3.11. Run with --help for options."""
import argparse, os, sys, subprocess, shutil, json
from pathlib import Path
parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument('--data',type=Path,default=Path(__file__).resolve().parent)
parser.add_argument('--output',type=Path,default=Path.home()/'Desktop/cube_runs')
parser.add_argument('--run',default='smol_120_v1')
parser.add_argument('--resume',action='store_true')
parser.add_argument('--prepare-only',action='store_true')
parser.add_argument('--steps',type=int,default=20000,help="Training steps")
parser.add_argument('--batch',type=int,default=8,help="Batch size")
parser.add_argument('--device',choices=['auto','cuda','mps','cpu'],default='auto')
opts=parser.parse_args()
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK','1')
import pandas as pd
import torch
device=opts.device
if device=='auto':
    device='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
SRC=opts.data.expanduser().resolve()
OUT=opts.output.expanduser().resolve()
OUT.mkdir(parents=True,exist_ok=True)
ROOT=OUT/(opts.run+'_dataset')
if not (SRC/'meta/info.json').exists(): raise FileNotFoundError(SRC)
if not ROOT.exists():
    ROOT.mkdir()
    for name in ['data','videos']:
        (ROOT/name).symlink_to(SRC/name,target_is_directory=True)
    shutil.copytree(SRC/'meta',ROOT/'meta')
if (ROOT/'meta').resolve()==(SRC/'meta').resolve() or (ROOT/'data').resolve()!=SRC/'data':
    raise ValueError('Use a new --run name for this dataset')
print('Device',device,'Dataset',ROOT)
colors='red orange yellow green blue purple'.split()
def prompt(c): return f'Place the {c} cube in the tray.'
M=ROOT/'meta'
info=json.loads((M/'info.json').read_text())
assert info['fps']==30 and 'observation.images.wrist' in info['features']
print(info['total_episodes'],info['total_frames'])

import re, numpy as np
def color(s):
    matches=re.findall(r'\b(?:'+'|'.join(colors)+r')\b',s.lower())
    assert len(matches)==1,s
    return matches[0]
t=pd.read_parquet(M/'tasks.parquet')
t.index=pd.Index([prompt(color(x)) for x in t.index],name='task')
assert t.index.is_unique and len(t)==6
t.to_parquet(M/'tasks.parquet')
parts=[]
for f in sorted((M/'episodes').rglob('*.parquet')):
    e=pd.read_parquet(f)
    e['tasks']=e.tasks.map(lambda a:[prompt(color(x)) for x in a])
    e.to_parquet(f,index=False)
    parts.append(e)
ep=pd.concat(parts,ignore_index=True).set_index('episode_index')
ep['task']=ep.tasks.map(lambda a:a[0])
print(ep.groupby('task').size())
# 如有失败轨迹，将编号填在这里再运行
exclude=[]
train=sorted(int(i) for i in ep.drop(index=exclude).groupby('task').sample(n=20,random_state=42).index)
assert len(set(train))==120
ep.loc[train,['task','length']].to_csv(ROOT/'train_episodes.csv')
print(t)

if opts.prepare_only: sys.exit(0)
key='observation.images.wrist'
RUN=opts.run
RESUME=opts.resume
BATCH=opts.batch  # 显存不足改 4 或 2
STEPS=opts.steps
run=OUT/RUN
features={k:{'type':kind,'shape':info['features'][k]['shape']} for k,kind in [('observation.state','STATE'),(key,'VISUAL')]}
args=['lerobot-train','--policy.path=lerobot/smolvla_base',
      '--policy.input_features='+json.dumps(features),
      '--policy.output_features='+json.dumps({'action':{'type':'ACTION','shape':[6]}}),
      '--policy.device='+device,'--policy.use_amp=false','--policy.push_to_hub=false',
      '--dataset.repo_id=local/cubes_all','--dataset.root='+str(ROOT),
      '--dataset.video_backend=pyav','--dataset.episodes='+json.dumps(train),
      '--output_dir='+str(run),'--job_name='+RUN,'--wandb.enable=false',
      '--seed=42','--num_workers=2',f'--batch_size={BATCH}',f'--steps={STEPS}',
      '--save_freq=2000','--log_freq=50','--eval_freq=0']
if RESUME:
    configs=sorted(run.glob('checkpoints/[0-9]*/pretrained_model/train_config.json'))
    assert configs,'没有完整检查点'
    args=['lerobot-train','--config_path='+str(configs[-1]),'--resume=true']
else:
    assert not run.exists(),'请换 RUN 或启用 RESUME'
subprocess.run([sys.executable,'-m','lerobot.scripts.lerobot_train',*args[1:]],check=True)

# 对比不同训练阶段。先在未见布局上实际测试，再填入表现最好的步数重新导出。
models=sorted(run.glob('checkpoints/[0-9]*/pretrained_model'))
print([m.parent.name for m in models])
STEP=None
model=models[-1] if STEP is None else next(m for m in models if int(m.parent.name)==STEP)
cfg=json.loads((model/'config.json').read_text())
assert key in cfg['input_features']
print(model,shutil.make_archive(str(OUT/(RUN+'_'+model.parent.name)),'zip',model))
