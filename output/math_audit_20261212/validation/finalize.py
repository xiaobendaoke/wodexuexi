from pathlib import Path
import csv,json,re,sys,collections
V=Path(__file__).resolve().parent
sys.path.insert(0,str(V.parents[2]))
from paths import REPO_ROOT as R
D=V.parent/'deliverables'
def save(n,s):(D/(n+'.md')).write_text(s,encoding='utf8')
def tab(n,rows):
 with (D/(n+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def read(n):return list(csv.DictReader((D/(n+'.csv')).open(encoding='utf-8-sig')))
def psv(n):return [x.split('|')for x in (V/(n+'.psv')).read_text(encoding='utf8').splitlines()if x.strip()]
pages=read('pages');pn={r['PDF']:r['印刷或标签'] for r in pages}
issues=[];s='# 分级问题与替换稿\n\n源行按 latex/docs/chap0X.tex 计。页码左为 PDF 物理序号，右为印刷页。原文栏为同一行的原样摘句，完整上下文见 passages.csv。反例用于检验指明的推广，不能覆盖未触发的历史分支。\n'
for a in sorted(psv('issues'),key=lambda z:(z[0],int(z[1]),int(z[2]))):
 assert len(a)==16
 sev,c,l,pg,key,txt,kind,basis,math,cond,impact,fix,rep,alg,redo,confidence=a
 txt=txt.replace('8 个全新工作负载','$8$ 个全新工作负载')
 line=(R/'latex/docs'/f'chap0{c}.tex').read_text(encoding='utf8').splitlines()[int(l)-1]
 assert txt in line,(txt,line)
 a0=line.index(txt);snippet=('…'if a0>48 else '')+line[max(0,a0-48):a0+len(txt)+66]+('…' if a0+len(txt)+66<len(line)else'')
 ID='Q%02d'%(len(issues)+1)
 pr='–'.join(pn[i]for i in pg.split('-'))
 if '；' in rep:rep=rep.replace('；','。')
 k=kind[:-2]; grade=kind[-1]
 item=dict(编号=ID,级别=sev,章节=c,源行=l,PDF=pg,印刷=pr,定位=key,原文摘录=snippet,问题类型=k,判级=grade,判定依据=basis,推导与反例=math,成立条件=cond,影响范围=impact,修复=fix,替换文本=rep,算法改动=alg,重跑=redo,置信度=confidence.split('，')[0],验证状态=confidence.partition('，')[2])
 issues.append(item)
 s+=f'\n## {ID} · {sev} · {kind}\n\n第{c}章，源行 {l}，PDF {pg} / 印刷 {pr}。{key}\n\n'
 for x,y in list(item.items())[7:8]+list(item.items())[10:]:
  if x=='原文摘录':s+='**原文摘录**\n\n> '+y+'\n\n'
  else:s+='**'+x+'**　'+y+'\n\n'
tab('issues',issues);save('问题清单',s)
print('issues',collections.Counter(r['级别']for r in issues))
print([(r['编号'],r['问题类型'])for r in issues])
def idat(c,ls):return [r["编号"] for r in issues if int(r['章节'])==c and int(r['源行']) in ls]
groups=[]
for n,end,grade,why in psv('groups'):
 start=1 if not groups or groups[-1]['源文件']!=n else groups[-1]['止行']+1
 end=int(end);assert end>=start
 groups.append(dict(组号='G%03d'%(len(groups)+1),源文件=n,起行=start,止行=end,主判=grade,范围及结论=why))
links={'abstract':[2,3,4,5],'chap06':[2,3,4,5],'chap01':[2,3,4,5]}
def annotate(r):
 n=r['源文件'];i=int(r['行']);j=int(r.get('止行',i))
 gs=[g for g in groups if g['源文件']==n and g['止行']>=i and g['起行']<=j]
 assert gs,(n,i)
 ids=[]
 for g in gs:
  if n.startswith('chap0'):ids+=idat(int(n[-1]),range(g['起行'],g['止行']+1))
 if n.startswith('ch5_') or n=='chap05' and j>=415:ids+=idat(5,[441,443])
 if n in links:
  ch=(2 if i in (10,22) else 3 if i in (12,24) else 4 if i in (14,26) else 5 if i in (16,28) else None) if n=='abstract' else (2 if i==8 else 3 if i in(10,20) else 4 if i in (12,22) else 5 if i in (14,24) else None) if n=='chap06' else None
  if ch:ids+=[x['编号']for x in issues if int(x['章节'])==ch]
 if n=='chap04' and 213<=i<=240:ids+=idat(4,[454])
 if n=='chap03' and 125<=i<=137:ids+=idat(3,[138])
 if n=='chap05' and 287<=i<=313:ids+=idat(5,[331])
 if n=='abstract' and i==12:ids+=idat(3,[231])
 r.update(组号=','.join(g['组号']for g in gs),范围主判='/'.join(dict.fromkeys(g['主判']for g in gs)),范围及结论=' '.join(g['范围及结论']for g in gs),关联问题=','.join(sorted(set(ids))))
 if n=='abstract' and i<=5:r.update(PDF='9–13',印刷='I–V',定位依据='摘要元数据')
 if r.get('类型')=='行内':r['核验层次']='随所在表达式或段落审读。未作单独通过判定'
 elif r.get('类型') in ['编号','无号']:r['核验层次']='按式审查，证明及条件见理论卷'
 else:r['核验层次']='按组，关联项见问题清单'
formal={'chap02':[(55,'假设2.2.1'),(75,'引理2.2.1'),(103,'假设2.2.2'),(231,'引理2.3.1')],'chap03':[(119,'定义3.2.1'),(125,'定理3.2.1'),(212,'引理3.3.1')],'chap04':[(62,'引理4.2.1'),(125,'定义4.3.1'),(213,'定理4.3.1')],'chap05':[(121,'定义5.3.1'),(180,'引理5.3.1'),(287,'定理5.4.1')]}
source='schulman2015high schulman2017proximal monderer1996potential liu1973scheduling ross2011dagger rusu2015distillation ng1999policy foerster2018counterfactual shao2024deepseekmath zaheer2017deep vaswani2017attention'.split()
partial='bernstein2002complexity yu2022surprising agarwal2021deep kool2019buy kleijnen1988analyzing hewing2020learning'.split()
local='li2024robust you2026soft wang2026ccah huang2026madr tao2026online yuan2022computation'.split()
for n in ['passages','claims','structure','math','citations']:
 rows=read(n)
 for r in rows:
  annotate(r)
  if n=='structure' and r['类型'] in ['assumption','lemma','theorem','definition','proof']:
   r['编号']=next(v for l,v in reversed(formal[r['源文件']])if int(r['行'])>=l)+('证明' if r['类型']=='proof'else '')
  if n=='citations':r['原典审查']='原文机制对照，限理论卷列明范围'if r['键'] in source else '相关版本或摘要，部分核验' if r['键']in partial else '本地摘录核对，限所列段落' if r['键']in local else 'F 未核原文，不认证引文支持'
 tab(n,rows)
 if n=='math':tab('display',[r for r in rows if r['类型']!='行内'])
 if n=='structure':tab('theory',[r for r in rows if r['类型']in ['assumption','lemma','theorem','definition','proof','algorithm']])
 print(n,len(rows))
tab('groups',groups)
for r in pages:
 p=r['PDF'];matches=[x for x in read('math') if x['PDF']==p]
 r['映射数学项']=len(matches)
 r['关联问题']=','.join(x['编号']for x in issues if int(x['PDF'].split('-')[0])<=int(p)<=int(x['PDF'].split('-')[-1]))
 r['处理状态']=('PDF提取及结构检查，非理论页' if r['范围'] in ['前置','目录','附属'] else '书目键对照，原典分见citations' if r['范围']=='书目' else 'PDF提取与源文分组审读')
 if int(p) in [32,34,39,42,47,54,60,61,62,63,69,76,78,80,81,83,87,88,95,101,106,108,109,112,113]:r['处理状态']+='，另看渲染'
tab('pages',pages)
print('group',len(groups))
