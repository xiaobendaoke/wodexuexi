from pathlib import Path
import sys,json,csv,hashlib,collections
V=Path(__file__).resolve().parent
sys.path.insert(0,str(V.parents[2]))
from paths import REPO_ROOT as R
import numpy as np
from utils.queued_service_business_refinement import RecoveryScenario
import scipy.stats as st
read=lambda f:json.loads(f.read_text(encoding='utf8'))
A=R/'docs/figures/data/chapter34_20261004'
B=A.parent/'queued_joint_rl_20261106'
e=read(A/'exact_competitive_verification.json')['records']
print('K',collections.Counter(r['num_requests']for r in e),'same',sum(r['has_same_source_uav']for r in e),'mean,max',np.mean([r['assignment_space'] for r in e]),max(r['assignment_space']for r in e))
print('gaps',collections.Counter(r['objectives']['mc_itr'][0]-r['objectives']['exact_small'][0]for r in e))
q=read(B/'peak_queue_evolution_955000.json');t=RecoveryScenario(q['workload'],'burst','normal',.6)
for z,w in q['arms'].items():
 f=R/w['source_file']; r=read(f);n=len(r['successes'])
 g=np.cumsum(list(t.counts)+[0]*(n-len(t.counts)))
 a=np.cumsum([v['admitted']for v in r['trajectory']]);y=np.array([v['metadata']['waiting'] for v in r['trajectory']])
 assert np.array_equal(y,w['waiting_backlog']) and np.array_equal(g-a-y,w['cum_waiting_expired'])
 assert np.array_equal(g-np.cumsum(r['successes']),w['cum_unserved_and_expired'])
 print(z,hashlib.sha256(f.read_bytes()).hexdigest()==w['source_sha256'],g[-1]-a[-1],g[-1]-sum(r['successes']))
a=read(V/'recalc3.json')
for k,r in a['confirm'].items():
 if not isinstance(r,dict):continue
 x=np.array(r['seed']);b=st.ttest_1samp(x,0)
 print(k,'mean/sd/se/t/p',x.mean(),x.std(ddof=1),st.sem(x),b.statistic,b.pvalue)
for k,v in a.items():
 if not k.startswith('replay_'):continue
 u=np.load(A/'ch3_trajectory_replay/paired_replay.npz');q=u[k[7:]+'_uav_positions'][:-1].astype(float)
 x=np.linalg.norm(u['ue_positions'][:,:,None].astype(float)-q[:,None],axis=-1)
 f=x.min(-1)<=100;c=np.array([np.bincount(row[mask],minlength=5) for row,mask in zip(x.argmin(-1),f)])
 print('nearest',k,'overlap',(x<=100).sum()-f.sum(),c.max(),(c>=30).sum(),(c>30).sum())
r=read(V/'recalc4.json')
for k in ['heuristic_control','greedy_single_pass','iterative_base','mc_itr']:print('main',k,r['main'][k]['mean'])
print('exact counts after rounding',np.array(r['exact_small']['mc_itr']['mean'][4:])*600)
a=read(V/'recalc5.json')
for z,info in a.items():
 print(z,'G A S',info['counts'][0],'frontier',not info['dominated_by'],'sec',info['mean'],'path',info['min_path'])
for z,b in [('joint_rl_mpc','quality_amortized'),('joint_rl_finetuned','joint_distilled')]:
 print(z,b,'mean time saving',1-a[z]['mean']/a[b]['mean'])
for z,r in read(V/'effects5.json').items():
 if z in ['joint_rl_mpc--quality_amortized','joint_rl_finetuned--joint_distilled','joint_rl_finetuned--quality_amortized']:
  for p in ('all','peak'):
   q=r[p]['dsr'];print(z,p,q['delta'],q['nested'],q['workload_only'][-1])

