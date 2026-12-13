from pathlib import Path
import csv,json,sys,collections,re,pymupdf,hashlib
V=Path(__file__).resolve().parent
sys.path.insert(0,str(V.parents[2]))
from paths import REPO_ROOT as R
D=V.parent/'deliverables'
def rows(n,root=D):return list(csv.DictReader((root/(n+'.csv')).open(encoding='utf-8-sig')))
h=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
summary={}
doc=pymupdf.open(R/'latex/main.pdf')
summary['pages']=len(doc);assert len(doc)==len(rows('pages'))==126
summary['changed_since_final_index']=[f for f,k in json.loads((V/'inputs.json').read_text(encoding='utf8')).items() if h(R/f)!=k]
summary['pdf_sha256']=h(R/'latex/main.pdf')
summary['math']=dict(collections.Counter(x['类型']for x in rows('math')))
for row in rows('display'):
 if row['类型']=='编号':
  p=doc[int(row['PDF'])-1]
  assert '('+row['编号']+')' in re.sub(r'\s','',p.get_text()),row['编号']
  assert p.get_label()==row['印刷']
summary['structures']=dict(collections.Counter(x['类型']for x in rows('structure')))
ids=set()
for x in rows('issues'):
 assert all(x.values()) and len(x)==20
 assert x['判级'] in 'ABCDEF'
 ids.add(x['编号'])
 for p,i in zip(x['PDF'].split('-'),x['印刷'].split('–')):assert int(p)-20==int(i)
summary['severity']=dict(collections.Counter(r['级别']for r in rows('issues')))
assert len(ids)==44
for tab in ['passages','claims','structure','math','citations']:
 for r in rows(tab):assert r['组号'] and r['范围主判'] and set(r['关联问题'].split(','))-{''}<=ids
summary['reference_status']={k:len({r['键'] for r in rows('citations')if r['原典审查']==k})for k in set(r['原典审查']for r in rows('citations'))}
summary['tables']=dict(collections.Counter(r['依据']for r in rows('table_checks')))
assert all(r['状态']=='舍入一致' for r in rows('table_checks'))
assert len(rows('timeline',V))==816 and sum(r['time_conflict']=='True' and r['payload_equal']=='True' for r in rows('timeline',V))==384
summary['links']=0
for f in D.glob('*.md'):
 for link in re.findall(r'\]\(([^)\n]+)\)',f.read_text(encoding='utf8')):
  if not link.startswith('https://'):
   assert (D/link).exists(),link
   summary['links']+=1
files=[f for f in D.iterdir()if f.is_file()]
summary['deliverable_sha256']={f.name:h(f)for f in files}
assert len(set(summary['deliverable_sha256'].values()))==len(files)
(V/'qa.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf8')
print({k:q for k,q in summary.items() if k!='deliverable_sha256'})
assert not summary['changed_since_final_index']
