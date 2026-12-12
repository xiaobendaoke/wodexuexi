from pathlib import Path
import sys,json,csv,hashlib
V=Path(__file__).resolve().parent
sys.path.insert(0,str(V.parents[2]))
from paths import REPO_ROOT as R
import numpy as np
from scipy.stats import t
A=R/'docs/figures/data/chapter34_20261004'
B=A.parent/'queued_joint_rl_20261106'
P=R/'results/chapter5_dynamic_service_20261028/queued_joint_rl_v2_20261106'
def js(f):return json.loads(f.read_text(encoding='utf8'))
def csvr(f):return list(csv.DictReader(f.open(encoding='utf-8-sig')))
def save(n,x): (V/(n+'.json')).write_text(json.dumps(x,indent=1,ensure_ascii=False,default=lambda z:z.tolist()),encoding='utf8')
def tc(x):return x.mean()+np.array([-1,1])*t.ppf(.975,len(x)-1)*x.std(ddof=1)/len(x)**.5
def cross(x):
 m,n=x.shape;g=np.random.default_rng(20260920)
 i=g.integers(m,size=(5000,m));j=g.integers(n,size=(5000,n))
 return np.quantile(x[i[:,:,None],j[:,None,:]].mean((1,2)),[.025,.975])
def pair(x):
 y=x.mean(1)
 return dict(delta=x.mean(),seed=y,t95=tc(y),cross95=cross(x),positive=int((x>0).sum()),positive_seed=int((y>0).sum()),sd=y.std(ddof=1),se=y.std(ddof=1)/len(y)**.5)
out={}
for stage,data,methods in [('screen',js(A/'canonical_baseline_analysis.json')['units'],['hierarchical','lower_no_attention']),('confirm',csvr(A/'confirmation_units.csv'),['lower_no_attention','lower_mlp_upper_uncovered_obs'])]:
 box=out[stage]={}
 data=sorted(data,key=lambda r:(int(r['training_seed']),int(r['workload_seed'])))
 n=len(set(r['training_seed'] for r in data));m=len(set(r['workload_seed'] for r in data))
 print(stage,n,m)
 def mat(k):return np.array([[float(r[k]) for r in data if r['method']==z] for z in methods]).reshape(2,n,m)
 for k in list(data[0])[4:]:
  a,b=mat(k); box[k]=dict(means=[a.mean(),b.mean()],**pair(b-a))
  print(k,np.round([a.mean(),b.mean(),(b-a).mean(),*box[k]['t95' if n==10 else 'cross95']],6))
 d=mat('DSR');a=mat('Admission fraction');e=mat('Deadline satisfaction among admitted')
 assert np.allclose(a*e,d,atol=1e-10,rtol=0)
 box['cov']=(d.mean((1,2))-a.mean((1,2))*e.mean((1,2)))
 for k,x in [('alpha',(a[1]-a[0])*e.mean(0)),('eta',(e[1]-e[0])*a.mean(0))]:box['mid_'+k]=pair(x)
 print('parts',box['mid_alpha']['delta'],box['mid_eta']['delta'])
print('MBS min/max',mat('MBS offload fraction').min(),mat('MBS offload fraction').max())
for z,r in js(A/'confirmation_paired_comparison.json')['pooled_totals'].items():
 g,a0,s=[r[k+'_count'] for k in ('generated_service','admitted_service','deadline_satisfied')]
 out[z]=[g,a0,s,s/g,a0/g,s/a0]
 assert g-a0==r['uncovered_service_count']
pilot=js(A/'pilot_analysis.json')['pilot_uncovered_obs_vs_strong_baseline']
out['pilot']={k:v['candidate_mean']-v['baseline_mean'] for k,v in pilot.items()}
out['pilot']['uncovered_in_failures']=[(1-pilot['Admission fraction'][k])/(1-pilot['DSR'][k]) for k in ['baseline_mean','candidate_mean']]
b=js(A/'bottleneck_review.json')['snapshot_totals']
out['snapshot_gains']=[(b[z+'_search_success']-b['learned_success'])/b['generated'] for z in ('quality','hard')]
tr=csvr(A/'confirmation_training.csv')
def curve(z):return np.array([[float(r['training_DSR']) for r in tr if r['method']==z and int(r['episode'])==i] for i in range(200)])
td=curve(methods[1])-curve(methods[0]);out['training_delta']=td.mean(1)
print('training nonpositive second half',np.where(td.mean(1)[100:]<=0)[0]+100)
C=A/'ch3_trajectory_replay'; data=np.load(C/'paired_replay.npz')
for z in methods:
 q=data[z+'_uav_positions'].astype(float);w=data['ue_positions'].astype(float)
 dist=np.linalg.norm(w[:,:,None]-q[:-1,None],axis=-1)
 ok=dist.min(-1)<=100;s=data[z+'_service'].astype(bool)
 hit=np.linalg.norm(w[:,:,None]-data['hotspot_centers'],axis=-1).min(-1)<=100
 count=(dist<=100).sum(1)
 v=np.diff(q,axis=0);r=q[:,None]-q[:,:,None];dv=np.diff(r,axis=0)
 h=np.clip(-(r[:-1]*dv).sum(-1)/np.maximum((dv**2).sum(-1),1e-30),0,1)
 sep=np.linalg.norm(r[:-1]+h[...,None]*dv,axis=-1)+np.eye(5)*999
 steps=[row for row in csvr(C/'step_counts.csv') if row['method']==z]
 tot=np.array([[int(row[k])for k in ['generated','admitted','successful','hotspot_generated','hotspot_admitted']]for row in steps])
 g,aa,ss,hg,ha=tot.sum(0)
 result=dict(max_assoc=count.max(),at_least30=(count>=30).sum(),over30=(count>30).sum(),min_endpoint=(np.linalg.norm(r,axis=-1)+np.eye(5)*999).min(),min_path=sep.min(),below199999=(sep<199.999).sum()//2,max_step=np.linalg.norm(v,axis=-1).max(),path_m=np.linalg.norm(v,axis=-1).sum()/5,counts=tot.sum(0),ratios=[aa/g,ha/hg,ss/aa,ss/g],reconstructed=[s.sum(),(ok&s).sum(),(s&hit).sum(),(s&hit&ok).sum()],snapshot=tot[499],distances=np.linalg.norm(q[499,:,None]-data['hotspot_centers'],axis=-1))
 print(z,result);out['replay_'+z]=result
save('recalc3',out)
data=csvr(A/'chapter4_units.csv');rep=js(A/'chapter4_analysis.json');out={'metrics':rep['metrics']}
for variant in sorted({r['variant'] for r in data}):
 rows=sorted([r for r in data if r['variant']==variant],key=lambda r:int(r['workload_seed']))
 M={z:np.array([[float(r[k]) for k in rep['metrics']]for r in rows if r['method']==z])for z in sorted({r['method'] for r in rows})}
 box=out[variant]={}
 for z,x in M.items():
  diff=M['mc_itr']-x;n=len(x)
  ci=np.quantile(diff[np.random.default_rng(2026).integers(n,size=(5000,n))].mean(1),[.025,.975],axis=0)
  box[z]=dict(mean=x.mean(0),sd=x.std(0,ddof=1),delta=diff.mean(0),ci95=ci)
  if z!='mc_itr':
   ref=next(e for e in rep['comparisons'] if e['variant']==variant and e['reference']==z)
   assert np.allclose(ci,ref['ci95']) and np.allclose(diff.mean(0),ref['mean_difference'])
 print(variant,len(rows),box['mc_itr']['mean'][:4])
br=js(A/'bridge_analysis.json')['units'];box=out['bridge']={}
for z in list(br[0])[3:]:
 box[z]={}
 for k in br[0][z]:
  a=np.array([r[z][k]for r in br]);b0=np.array([r['mc_itr'][k]for r in br])
  box[z][k]=dict(mean=a.mean(),**pair((b0-a).reshape(10,5)))
 print(z,box[z]['deadline_misses']['mean'],box[z]['deadline_misses']['t95'])
rec=js(A/'exact_competitive_verification.json')['records']
x={z:np.array([r['objectives'][z] for r in rec]) for z in rec[0]['objectives']}
print(len(rec),len(set(r['snapshot_hash']for r in rec)));box=out['exact']={}
for z,y in x.items():
 diff=y-x['exact_small'];tie=diff[:,0]==0
 assert (diff[:,0]>=0).all() and (diff[tie,1]>=-1e-12).all()
 box[z]=dict(mean=y.mean(0),first_hits=tie.sum(),lex_hits=(diff==0).all(1).sum(),gap=diff[:,0].sum(),tie_gap=diff[tie,1].mean())
 print(z,box[z])
save('recalc4',out)
ref=js(P/'confirmation_analysis.json');arms=ref['evaluated_arms'];wids=ref['workloads']
rng=np.random.default_rng(2026110601)
wi=rng.integers(8,size=(10000,8));ri=rng.integers(2,size=(10000,8,2))
wt=np.eye(16)[2*wi[:,:,None]+ri].sum((1,2));whole=np.eye(8)[wi].sum(1)
keys=['generated','admitted','success'];phases=['all','pre','peak','post','nonpeak']
raw={};out={};finger={};hashes={};deltas=[];freeze=hashlib.sha256((P/'freeze_manifest.json').read_bytes()).hexdigest()
freezeinfo=js(P/'freeze_manifest.json')
for z in arms:
 a=np.zeros((5,3,8,2,3));tr=[];mins=[];speed=[];length=[];succ=[];dev=[]
 for f in sorted((P/'confirmation'/z).glob('*.json')):
  r=js(f);hashes[str(f.relative_to(P))]=hashlib.sha256(f.read_bytes()).hexdigest()
  c=r['counts'];u=r['trajectory'];q=np.array([s['positions']for s in u]);v=np.array([s['motion']for s in u])
  assert r['arm']==z and len(u)==len(r['successes']) and sum(r['successes'])==c['success'] and c['generated']==c['success']+c['expired'] and c['success']<=c['admitted']<=c['generated']
  assert r['freeze_manifest_sha256']==freeze and r['started_at_utc']>=freezeinfo['frozen_at_utc']
  assert np.allclose(q[1:],(q+v)[:-1]) and (q+v).min()>=50-1e-7 and (q+v).max()<=650+1e-7
  x=q[:,None]-q[:,:,None];dv=v[:,None]-v[:,:,None];h=np.clip(-(x*dv).sum(-1)/np.maximum((dv**2).sum(-1),1e-30),0,1)
  mins.append((np.linalg.norm(x+h[...,None]*dv,axis=-1)+np.eye(5)*999).min())
  speed.append(np.linalg.norm(v,axis=-1).max());length.append(len(u));tr.extend(u)
  i,j,k=r['parent'],wids.index(r['workload']),r['replica']
  assert finger.setdefault(j,r['fingerprint'])==r['fingerprint']
  a[:4,i,j,k,:]=[[e[t] for t in keys]for e in [c]+[r['cohorts']['arrival'][p]for p in phases[1:4]]]
  if i==j==k==0:succ=r['successes']
 assert np.all(a[0,...,0]>0) and np.array_equal(a[0],a[1:4].sum(0))
 a[4]=a[1]+a[3];raw[z]=a
 times=np.array([s['decision_seconds'] for s in tr]);ix=np.array([s['time']for s in tr])
 totals=a.sum((1,2,3));g,ad,s=totals.T
 box=out[z]=dict(counts=totals,dsr=s/g,alpha=ad/g,eta=s/ad,eta_episode=np.mean(a[0,...,2]/a[0,...,1]),parent_counts=a[0].sum((1,2)),n=len(times),duration=[min(length),max(length)],mean=times.mean(),median=np.median(times),p95=np.quantile(times,.95),slow=np.mean(times>1),stage=[times[mask].mean()for mask in [ix<40,(ix>=40)&(ix<105),ix>=105]],engine_steps=sum(i['deterministic_engine_steps']for i in tr),forecast=sum(i['forecast_calls'] for i in tr),max_speed=max(speed),min_path=min(mins),max_motion=max(i['candidates']for i in tr),example_success=sum(succ))
 print(z,*np.round([s[0]/g[0],times.mean(),box['p95'],box['min_path'],box['max_speed']],6),box['max_motion'])
 for h,p in enumerate(phases):
  ref0=ref['summary'][z][p]
  assert np.allclose(totals[h],[ref0[k] for k in keys])
for z in arms:
 out[z]['dominated_by']=[k for k in arms if k!=z and out[k]['mean']<=out[z]['mean']and out[k]['dsr'][0]>=out[z]['dsr'][0]]
print('frontier',[z for z in arms if not out[z]['dominated_by']])
save('recalc5',out);save('records5',hashes)
names=['ci90','ci95','bonferroni_family95','bonferroni_all_comparisons95']
quantiles=np.array([.05,.025,.025/8,.025/31])
def ci(samples):return np.quantile(samples,np.stack([quantiles,1-quantiles],1))
def rate(a,n,d):
 x=a[...,n].reshape(3,16);y=a[...,d].reshape(3,16)
 return ((wt@x.T)/(wt@y.T)).mean(1),x.sum(1)/y.sum(1), (whole@x.reshape(3,8,2).sum((0,2)))/(whole@y.reshape(3,8,2).sum((0,2)))
eff={}
for key,pairref in ref['comparisons'].items():
 z,b=key.split('--');reg=eff[key]={}
 for h,p in enumerate(phases):
  reg[p]={}
  for k,n,d in [('dsr',2,0),('admission',1,0),('conditional',2,1)]:
   boot,y,alt=[l-r for l,r in zip(rate(raw[z][h],n,d),rate(raw[b][h],n,d))]
   r0=pairref[p][k];test=ci(boot)
   deltas.append(np.abs(test-[r0[name] for name in names]).max())
   reg[p][k]=dict(delta=y.mean(),parent=y,t95=tc(y),nested=test,workload_only=ci(alt))
 if key in ('joint_rl_finetuned--joint_distilled','joint_rl_finetuned--quality_amortized','joint_rl_mpc--quality_amortized'):
  print(key,reg['all']['dsr'],reg['peak']['dsr']['nested'])
print('max difference',max(deltas),len(deltas))
save('effects5',eff)
cf=js(B/'cf0_ablation_confirmation_analysis.json')['confirmation_analysis']
print('cf',cf['workloads'],cf['frozen_at_utc'])
changes={}
for z in arms:
 if z not in cf['summary']:continue
 changes[z]=[out[z]['counts'][0,j]-cf['summary'][z]['all'][k]for j,k in enumerate(keys)]
print(changes);save('cf_differences',changes)
for file,patterns in [('distill_stage1_kl',[('parent{}_val_kl','mean_val_kl','sem_val_kl')]),('two_stage_reward_curves',[(v+'_p{}',v+'_mean',v+'_sem')for v in ['val_net_reward','train_shaped_reward']])]:
 for row in csvr(B/(file+'.csv')):
  for pat,m,se in patterns:
   if row[m]:
    y=np.array([float(row[pat.format(j)])for j in range(3)])
    assert np.isclose(y.mean(),float(row[m])) and np.isclose(y.std(ddof=1)/3**.5,float(row[se]))
print('sem ok')
