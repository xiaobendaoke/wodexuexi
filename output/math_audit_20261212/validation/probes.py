from pathlib import Path
import sys,json,csv,hashlib,itertools,subprocess,math
V=Path(__file__).resolve().parent
sys.path.insert(0,str(V.parents[2]))
from paths import REPO_ROOT as R
import numpy as np
from utils.assignment_search import best_improvement,exact_small
from environment.queued_service import Protocol,Engine,Task
from utils.queued_joint_rl import _simulate_node_release_edf
from utils.queued_service_business_refinement import RecoveryScenario
import marl_models.queued_joint_rl as rl
B=R/'docs/figures/data/queued_joint_rl_20261106'
P=R/'results/chapter5_dynamic_service_20261028/queued_joint_rl_v2_20261106'
def js(f):return json.loads(f.read_text(encoding='utf8'))
def h(x):return hashlib.sha256(x).hexdigest()
def git(k):return subprocess.check_output(['git','show','97b34d7:'+k],cwd=R)
def log(*s):print(*s,file=fp)
fp=(V/'tests.txt').open('w',encoding='utf8')
path=P.relative_to(R).as_posix()+'/'
a=json.loads(git(path+'freeze_manifest.json'));b=js(P/'freeze_manifest.json')
original=git(path+'confirmation_analysis.json');cf=js(B/'cf0_ablation_confirmation_analysis.json')
log('cf0 SHA and match',h(original),json.loads(original)==cf['confirmation_analysis'],h(git(path+'freeze_manifest.json')),h((P/'freeze_manifest.json').read_bytes()))
for item in ['source_sha256','model_sha256','parent_checkpoint_sha256']:
 log(item,'different', [k for k,v in a[item].items() if b[item].get(k)!=v])
 base=P if item=='model_sha256' else R
 log('missing or mismatch now (raw or LF)',[k for k,v in b[item].items() if not (base/k).exists() or v not in (h((base/k).read_bytes()),h((base/k).read_bytes().replace(b'\r\n',b'\n')))])
for k,v in a['source_sha256'].items():
 if v==b['source_sha256'][k]:continue
 matches=[]
 for rev in subprocess.check_output(['git','log','--format=%H','--',k],cwd=R).decode().splitlines():
  raw=subprocess.check_output(['git','show',rev+':'+k],cwd=R)
  if h(raw)==v:matches.append(rev)
 log('cf0 frozen matching revision for',k,matches,'same commit matches',h(git(k))==v)
log('frozen times',a['frozen_at_utc'],b['frozen_at_utc'],'same confirmation?',a['confirmation_workloads']==b['confirmation_workloads'])
for z in ['joint_rl_finetuned','joint_no_expectation_rl_finetuned','decomposed_rl_finetuned']:
 q=cf['confirmation_analysis']['summary'][z];log(z,'prior freeze summary keys',list(q))
for w in b['confirmation_workloads']:
 tape=RecoveryScenario(w,'burst','normal',.6)
 r=js(P/f'confirmation/joint_rl_finetuned/0_{w}_0.json')
 log(w,tape.fingerprint==r['fingerprint'],sum(tape.counts),sum(tape.counts[50:100]),max(tape.counts))
# A known pair in the discrete protocol enters coverage between slot boundaries only
E=Engine(Protocol(capacity=(75e9,200e9)),[(300,300)],[(302,399.99)])
E.add([Task(1,0,0,2.1,12e6,6e9)]);log('admit before',E.admit());E.advance([(15,0)]);log('admit after',E.admit(),'distance at 2/15',99.99)
for jobs in [[(0,1,2,2,1),(.2,.2,.5,.5,2)],[(0,.5,.5,.5,1)],[(0,1,1,1,1),(0,.1,1.05,1.05,2),(0,.1,1.06,1.06,3)]]:
 log('EDF',jobs,_simulate_node_release_edf(jobs))
# Catch the difference between end point and piecewise linear path
log('endpoint and midpoint',np.hypot(199.9,7.5),199.9)
# production neighborhood search over a concrete 5 UAV feasible synthetic snapshot.
# Coordinates of first two UAVs at (50,50),(250,50); other nodes (50,650),(350,650),(650,650).
# one request at each of the first two UAVs. Cross-cached; mirror size tuned within catalogue range
def tx(L,B,d2):return 8*L/(B*math.log2(1+.5*3.244132e-4/(d2*1e-13)))
L=4.9e6;C=L*2700;D=.75
F=[75e9,60e9,200e9]
U=tx(L,40e6,100**2);I=tx(L,20e6,200**2)
def tim(a,i):
 j=a[i];d2=(300-200*i)**2+300**2+70**2
 return U+(tx(1e6,.75e6,d2) if j==i else I if j<2 else tx(L,.75e6,d2))+C*(a.count(j) if j<2 else 1)/F[j]
def objective(a):
 vals=[tim(a,i)for i in range(2)]
 return sum(t>D for t in vals),sum(vals)/(2*D)
cands=[(0,1,2)]*2
for x in itertools.product(*cands):log(x,[tim(x,i)for i in range(2)],objective(x))
log('local',best_improvement(cands,(0,1),objective,tau=0),'exact',exact_small(cands,objective))
log('empty',best_improvement([],(),lambda a:(0,0),tau=0))
log('budget',best_improvement([[0,1]]*2,(0,0),lambda x:(2-sum(x),0),tau=0,max_rounds=1))
rng=np.random.default_rng(20261212)
checks=0
for K in range(1,5):
 for case in range(12):
  U0=rng.random((K,3));cc=rng.uniform(.1,.5,K);dd=rng.uniform(.2,2,K)
  def delay(x,i):return U0[i,x[i]]+cc[i]*(1 if x[i]==2 else x.count(x[i]))/(x[i]+1)
  def pot(x):return sum(U0[i,j]/cc[i] for i,j in enumerate(x))+sum(x.count(j)*(x.count(j)+1)/(2*(j+1))for j in (0,1))+x.count(2)/3
  def F0(x):
   r=np.array([delay(x,i) for i in range(K)])/dd
   return int((r>1).sum()),r.mean()
  cc0=[(0,1,2)]*K
  ex=exact_small(cc0,F0)['objective']
  for x in itertools.product(*cc0):
   u=best_improvement(cc0,x,F0,tau=0);y=u['assignment']
   assert u['local_optimality_verified'] and tuple(ex)<=F0(y)<=F0(x)
   assert u['evaluations']==1+len(u['trace'])*2*K+len(u['trace'])-1
   for i,j in itertools.product(range(K),range(3)):
    v=y[:i]+(j,)+y[i+1:];assert F0(v)>=F0(y)
    w=x[:i]+(j,)+x[i+1:]
    if j==x[i]:continue
    assert abs(pot(w)-pot(x)-(delay(w,i)-delay(x,i))/cc[i])<1e-10
    dt=np.array([delay(w,k)-delay(x,k) if k==i else cc[k]*((x[k]==j and j<2)-(x[k]==x[i] and x[i]<2))/(x[k]+1) for k in range(K)])
    assert abs((dt/dd).mean()-(F0(w)[1]-F0(x)[1]))<1e-10
    checks+=1
log('directed edges tested',checks)
# conditional counterexample
noise=np.array([-1.,1.]);scores=np.stack([noise,-3*noise])
log('raw and centered variance',scores.var(1),(scores-scores.mean(0)).var(1))
for K,M in [(1,1),(2,3),(4,20)]:
 row=dict(a=rng.normal(size=(K,14)),m=rng.normal(size=(K,M,16)),context=rng.normal(size=14),prior=rng.dirichlet(np.ones(K)),motion_prior=rng.dirichlet(np.ones(M),K))
 model=rl.initialize_rl_actor_critic(row,seed=20261212)
 for branch in [*model['parameters'].values(),model['critic']]:
  for x in branch.values():x+=rng.normal(size=x.shape)*.1
 pr=rl.rl_actor_policy(row,model);ix=rng.permutation(K);iy=rng.permutation(M)
 row2=dict(a=row['a'][ix],m=row['m'][ix][:,iy],context=row['context'],prior=row['prior'][ix],motion_prior=row['motion_prior'][ix][:,iy])
 log('perm',K,M,abs(rl.rl_actor_policy(row2,model)-pr[ix][:,iy]).max(),abs(rl.critic_forward(row2,model)[0]-rl.critic_forward(row,model)[0]))
 if K==1:continue
 # ensure plan-independent channels of synthetic motion features are invariant for decomposed control
 def check(fn,params):
  val,grad=fn();errors=[]
  for k,x in params.items():
   d=rng.normal(size=x.shape);d/=np.linalg.norm(d);eps=1e-5
   y=x.copy();x[:]=y+d*eps;plus=fn()[0];x[:]=y-d*eps;minus=fn()[0];x[:]=y
   errors.append(abs((plus-minus)/(2*eps)-(grad[k]*d).sum()))
  return max(errors)
 for adv,ratio in [(1,1.),(-1,1.35),(1,1.35),(-1,.6)]:
  fn=lambda:rl.ppo_actor_loss_and_gradient(row,model,(0,0),np.log(pr[0,0]/ratio),adv,ref_policy=pr[::-1])
  for name,z in model['parameters'].items():
   def sub():
    l,d=fn();return l,d[name]
   log('actor',K,M,adv,ratio,name,check(sub,z))
 log('critic',check(lambda:rl.critic_loss_and_gradient(row,model,1.),model['critic']))
 for name,z in model['parameters'].items():
  def sub():
   l,d=rl._distill_loss_and_grad(row,pr[::-1],model);return l,d[name]
  log('distill',name,check(sub,z))
 for i in set(range(16))-set(rl.PLAN_DEPENDENT_MOTION_CHANNELS):row['m'][:,:,i]=row['m'][0,:,i]
 pm=rl.rl_actor_forward(row,model,mode='decomposed')[1];log('decomp',abs(pm-pm[0]).max())
# Saturated PPO log difference, admissible old log probability
row['prior'][:]=1/K
fn=lambda:rl.ppo_actor_loss_and_gradient(row,model,(0,0),-27.,-1.,ent_coef=0,kl_coef=0,l2_reg=0)
z=model['parameters']['allocation']['w'];old=z[0];l,g=fn();z[0]+=1e-6
log('saturated ratio',l,'analytic',g['allocation']['w'][0],'numerical',(fn()[0]-l)/1e-6)
fp.close()
