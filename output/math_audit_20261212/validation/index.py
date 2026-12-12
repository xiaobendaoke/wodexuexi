from pathlib import Path
import re,sys,csv,collections,hashlib,pymupdf,json
V=Path(__file__).resolve().parent
sys.path.insert(0,str(V.parents[2]))
from paths import REPO_ROOT as R
D=V.parent/'deliverables'
L=R/'latex'
def write(name,head,rows):
 with (D/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(head.split());w.writerows(rows)
def get(f):return f.read_text(encoding='utf8')
def clean(t):return re.sub(r'(?<!\\)%[^\n]*','',t)
def norm(t):return ''.join(re.findall('[一-龥a-zA-Z0-9]',t)).lower()
doc=pymupdf.open(L/'main.pdf')
pages={i+1:p.get_text() for i,p in enumerate(doc)}
pn={i:norm(t) for i,t in pages.items()}
def label(i):return doc[i-1].get_label() if i>8 and i!=20 else '无'
write('pages','PDF 印刷或标签 提取字数 首段 末段 范围',[(i,label(i),len(t),t[:85],t[-55:],next(x for j,x in [(8,'前置'),(13,'摘要'),(20,'目录'),(31,'1'),(42,'2'),(63,'3'),(82,'4'),(113,'5'),(116,'6'),(122,'书目'),(124,'附属')] if i<=j)) for i,t in pages.items()])
aux=get(L/'main.aux')
labs={k:(n,int(p)+20) for k,n,p in re.findall(r'\\newlabel\{(.*?)\}\{\{([^{}]*)\}\{(\d+)\}',aux)}
files=[L/'main.tex',L/'main.pdf',L/'main.aux',L/'main.bbl',L/'reference.bib']
src=[L/p for p in re.findall(r'\\input\{(docs/.*?)\}',clean(get(L/'main.tex')))]
src+= [L/p for p in re.findall(r'\\input\{(.*?)\}',get(L/'docs/chap05.tex'))]
math=[];struc=[];claims=[];cit=[];lines=[];miss=[]
for f in src:
 name=f.stem; t=clean(get(f));ls=t.splitlines()
 def ln(i):return 1+t.count('\n',0,i)
 anchors={1:dict(abstract=9,chap01=21,chap02=32,chap03=43,chap04=64,chap05=83,chap06=114,achievements=123,acknowledgements=124).get(name,106)}
 q={}
 for j,s in enumerate(ls,1):
  for key in re.findall(r'\\label\{(.+?)\}',s):
   if key in labs:anchors[j]=labs[key][1];q[j]='aux'
  chunks=[norm(z) for z in re.findall(r'[一-龥]{8,}|[A-Za-z ]{24,}',s)]
  hits=collections.Counter()
  for c in chunks:
   for a in range(0,len(c)-7,7):
    h=[p for p,z in pn.items() if c[a:a+8] in z and (p>20 if name!='abstract' else 9<=p<=13)]
    if len(h)==1:hits[h[0]]+=1
  if hits:anchors[j]=hits.most_common()[0][0];q[j]='文段'
  if len(''.join(chunks))>=18 and not hits:miss.append((name,j,s[:60]))
 for m in re.finditer(r'\\begin\{(equation|figure|algorithm|table)\}.*?\\end\{\1\}',t,re.S):
  k=re.search(r'\\label\{(.+?)\}',m[0])
  if k and k[1] in labs:
   for j in range(ln(m.start()),ln(m.end())+1):anchors[j]=labs[k[1]][1];q[j]='aux'
 def loc(j):
  p=anchors[min(anchors,key=lambda a:abs(j-a))]
  return [name,j,p,label(p),q.get(j,'邻近估计')]
 for j,s in enumerate(ls,1):
  if not s.strip():continue
  lines.append(loc(j)+[s])
  for c in re.findall(r'\\(?:inline)?cite\{(.*?)\}',s):
   cit.extend([loc(j)+[key,key in get(L/'main.bbl')] for key in c.split(',')])
  for z in re.split(r'(?<=[。！？]|\. )' .replace('|\\. ','|\\.'),s):
   if re.search('证明|必然|保证|严格|最优|收敛|等价|消除|消去|等效|同变|不变性|守恒|独立|显著|无偏|单调|可行|精确|前沿|提升|降低|最小化|有效|定理|引理|equivalent|prove|guarantee|significant',z,re.I):claims.append(loc(j)+[z])
 for m in re.finditer(r'\\begin\{(equation|figure|algorithm|table|assumption|lemma|definition|theorem|proof)\}.*?\\end\{\1\}|\\(chapter|section|subsection|conclusionchapter|subsubsection)\b[^\n]*|\\\[(.*?)\\\]|\$(.+?)\$',t,re.S):
  j=ln(m.start());k=m[1] or m[2] or ('行内' if m[4] else '无号');x=m[0]
  b=re.search(r'\\label\{(.+?)\}',x)
  no=labs.get(b[1],('',0))[0] if b else ''
  struc.append(loc(j)+[ln(m.end()),k,no,x]) if k not in ('行内','无号','equation') else None
 for m in re.finditer(r'\\begin\{equation\}.*?\\end\{equation\}|\\\[(.*?)\\\]|\$(.+?)\$',t,re.S):
  j=ln(m.start());k='行内' if m[2] else '无号' if m[1] else '编号'
  b=re.search(r'\\label\{(.+?)\}',m[0]);no=labs[b[1]][0] if b else ''
  math.append(loc(j)+[ln(m.end()),k,no,m[0]])
 assert sum(1 for z in math if z[0]==name and z[6]=='行内')*2==t.count('$')
head='源文件 行 PDF 印刷 定位依据 '
for a,h,r in [('structure','止行 类型 编号 原文',struc),('math','止行 类型 编号 原文',math),('claims','候选原句',claims),('passages','原文',lines),('citations','键 BBL含键',cit)]:
 write(a,head+h,r);print(a,len(r))
print(collections.Counter(z[6] for z in math),collections.Counter(z[6] for z in struc),miss)
files+=src+list((R/'docs/figures/data').glob('*/*.*'))
(V/'inputs.json').write_text(json.dumps({str(f.relative_to(R)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},indent=1,ensure_ascii=False),encoding='utf8')
