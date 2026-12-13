from pathlib import Path
import csv,json,re,sys,numpy as np
V=Path(__file__).resolve().parent
sys.path.insert(0,str(V.parents[2]))
from paths import REPO_ROOT as R
D=V.parent/'deliverables'
read=lambda f:json.loads(f.read_text(encoding='utf8'))
A=R/'docs/figures/data/chapter34_20261004';B=A.parent/'queued_joint_rl_20261106'
a,b,c,e=[read(V/(x+'.json')) for x in ['recalc3','recalc4','recalc5','effects5']]
lines={(r['源文件'],int(r['行'])):r['原文']for r in csv.DictReader((D/'passages.csv').open(encoding='utf-8-sig'))}
results=[]
def check(table,file,i,nums,summary=()):
 line=lines[file,i]
 vals=re.findall(r'[+-]?\d+(?:\.\d+)?',' '.join(line.split('&')[1:]).replace('{,}','').replace(', ',' ').replace('},{',' ').replace(',',''))
 assert len(vals)==len(nums),(i,vals,nums)
 for j,(v,x) in enumerate(zip(vals,nums)):
  prec=len(v.partition('.')[2]);dev=abs(float(v)-x);ok=dev<=5*10**(-1-prec)+1e-10 if prec else dev<1e-8
  results.append([table,file,i,line.split('&')[0].strip(),j+1,v,x,dev,'舍入一致' if ok else '复查','旧汇总对照' if j in summary else '复算'])
  if not ok:print(results[-1])
for n,i,k in [('screen',401,'cross95'),('confirm',438,'t95')]:
 for j,id in enumerate([0,1,2,4,3,5]+([6]if n=='screen' else [])):
  q=list(a[n].values())[id]
  check('3-5'if n=='screen'else'3-6','chap03',i+j,[*q['means'],q['delta'],*q[k]])
x=[z for k,z in a.items() if k.startswith('replay_')]
for i in range(5):
 l,h=[100*z['ratios'][i] if i<4 else z['path_m']/1000 for z in x]
 check('3-7','chap03',493+i,[l,h,h-l])
rr=[r for r in csv.DictReader((A/'confirmation_units.csv').open(encoding='utf-8-sig')) if r['training_seed']=='7541' and r['workload_seed']=='2203']
for i,k in enumerate(['Admission fraction','Deadline satisfaction among admitted','DSR']):
 l,h=[float(z[k])*100 for z in rr]
 check('3-7','chap03',500+i,[l,h,h-l])
arms=['heuristic_control','greedy_single_pass','iterative_base','mc_itr']
for j,z in enumerate(arms):check('4-5','chap04',338+j,b['main'][z]['mean'][:3])
for j,z in enumerate('main ue_60 ue_80 ue_120 ue_140 compute_0.6 compute_0.8 compute_1.2 compute_1.4'.split()):
 q=b[z]['iterative_base'];check('4-6','chap04',378+j,[q['delta'][0],*np.array(q['ci95'])[:,0],b[z]['mc_itr']['mean'][2]])
for j,z in enumerate(['online_lower']+arms):
 x,y,t=[b['bridge'][z][key]['mean']for key in ['deadline_misses','mean_normalized_latency','wall_seconds']]
 check('4-7','chap04',425+j,[x,x-b['bridge']['online_lower']['deadline_misses']['mean'],y,t])
for k,order in [('main',range(17)),('cost',[0,9,12,14,15,16,13]),('effects',[4,5,6,7,23,27])]:
 f='ch5_dynamic_'+k
 ids=[i for (n,i),line in lines.items() if n==f and '&' in line][1:]
 assert len(ids)==len(order)
 for i,j in zip(ids,order):
  if k=='effects':
   r=list(e.values())[j]['all']['dsr']
   check('5-5',f,i,np.array([r['delta'],*r['nested'][1],*r['nested'][3]])*100)
  else:
   r=list(c.values())[j]
   if k=='main':check('5-4',f,i,[r['counts'][0][2],*[100*r[h][0]for h in ['dsr','alpha','eta']]])
   else:check('5-7',f,i,[r['mean'],r['p95'],100*r['slow'],r['engine_steps'],r['forecast']])
old=read(B/'cf0_ablation_confirmation_analysis.json')['confirmation_analysis']
for j,id in enumerate([25,24,4]):
 key=list(e)[id];z,h=key.split('--');r=e[key]['all']['dsr'];o=old['comparisons'][key]['all']['dsr']
 x,y,w=c[h]['counts'][0][2],old['summary'][z]['all']['success'],c[z]['counts'][0][2]
 check('5-6','chap05',496+j*2,np.array([x,y,y-x,w,w-x,w-y])*100/252024,[1,2,5])
 check('5-6','chap05',497+j*2,[x,y,*np.multiply(o['ci95'],100),w,*np.multiply(r['nested'][1],100),*((np.array(r['parent'])-o['by_parent'])*100)],[1,2,3,7,8,9])
with (D/'table_checks.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow('表 文件 行 对象 行内数序 论文值 重算值 绝对偏差 状态 依据'.split());w.writerows(results)
print(len(results),sum(r[-2]=='复查'for r in results),sum(r[-1]=='旧汇总对照'for r in results))
