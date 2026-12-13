from pathlib import Path
import sys,subprocess,csv,hashlib,json,datetime,collections
V=Path(__file__).resolve().parent
sys.path.insert(0,str(V.parents[2]))
from paths import REPO_ROOT as R
P=R/'results/chapter5_dynamic_service_20261028/queued_joint_rl_v2_20261106'
j=json.loads
h=lambda b:hashlib.sha256(b).hexdigest()
rev='5bd2dd7d'
g=subprocess.Popen(['git','cat-file','--batch'],cwd=R,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
def old(f):
 g.stdin.write((rev+':'+f.relative_to(R).as_posix()+'\n').encode());g.stdin.flush()
 line=g.stdout.readline().split();assert line[1]==b'blob'
 raw=g.stdout.read(int(line[2]));assert g.stdout.read(1)==b'\n'
 return raw
m=P/'freeze_manifest.json'; a,b=old(m),m.read_bytes()
print('manifest',rev,h(a),h(b),j(a)['frozen_at_utc'],j(b)['frozen_at_utc'])
for k in ['source_sha256','model_sha256','parent_checkpoint_sha256']:
 print(k,[x for x,c in j(b)[k].items() if j(a)[k].get(x)!=c])
key='utils/queued_joint_rl.py'
print('git old source matches old freeze',h(old(R/key))==j(a)['source_sha256'][key])
t=lambda r,k:datetime.datetime.fromisoformat(r[k+'_at_utc'].replace('Z','+00:00'))
fields={'started_at_utc','completed_at_utc','freeze_manifest_sha256'}
box=collections.defaultdict(list)
with (V/'timeline.csv').open('w',encoding='utf-8-sig',newline='') as o:
 w=csv.writer(o);w.writerow('file sha256_before sha256_after start_old end_old start_now end_now payload_equal modified_keys seconds_old seconds_now sum_decisions time_conflict old_success new_success'.split())
 for f in sorted((P/'confirmation').glob('*/*.json')):
  x,y=old(f),f.read_bytes();r,s=j(x),j(y)
  assert r['freeze_manifest_sha256']==h(a) and s['freeze_manifest_sha256']==h(b)
  elapsed=[(t(z,'completed')-t(z,'started')).total_seconds() for z in (r,s)]
  times=sum(q['decision_seconds']for q in s['trajectory'])
  diff={k for k in s.keys()|r.keys() if s.get(k)!=r.get(k)}
  same=not(diff-fields);bad=elapsed[1]+1<times
  success=[z['counts']['success'] for z in (r,s)]
  box[s['arm']].append([same,bad,*success,times,elapsed[1]])
  w.writerow([f.relative_to(P),h(x),h(y),*[z[k+'_at_utc'] for z in (r,s) for k in ('started','completed')],same,','.join(sorted(diff)),*elapsed,times,bad,*success])
g.stdin.close();g.wait()
for k,x in box.items():print(k,*(sum(z) for z in zip(*x)),min(z[4]for z in x))
print('totals',*(sum(z) for z in zip(*(r for x in box.values()for r in x))))
print('manifest metadata independent check via git diff')
print(subprocess.check_output(['git','diff','--unified=1',rev,'241f9def','--',key],cwd=R).decode('utf8'))
