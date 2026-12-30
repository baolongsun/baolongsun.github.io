"""Build the static blog with Python 3.10+. Metadata lives in ai-infra/posts.json.
Keep article bodies inside POST markers. Standalone interactive articles use SITE/REL
markers so their own code and styles survive every build. Run python3 publish.py.
"""
from collections import defaultdict
from datetime import date
from html import escape as e, unescape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote, unquote
from xml.etree import ElementTree as ET
import json
import re

ROOT = Path(__file__).resolve().parent
BASE = 'https://baolongsun.github.io'
CATS = {
    'AI Infra': ('ai-infra', '算子实现、推理系统与专家并行。'),
    '概率论与数理统计': ('statistics', '从样本出发，理解估计、方差与抽样分布。'),
    '视觉统计学习': ('vision', '视觉信息的传递与视网膜的处理机制。'),
    'Python': ('python', '数组、切片与数值计算。'),
    '站点记录': ('site', '建站时留下的最初记录。'),
}
LABELS = {'概率论与数理统计':'概率统计','视觉统计学习':'视觉统计学习'}
POSTS = sorted(json.loads((ROOT/'ai-infra/posts.json').read_text()),key=lambda p:p['date'],reverse=True)
groups,tags,years,months = (defaultdict(list) for _ in range(4))
def filepath(url):
    name=unquote(url).lstrip('/')
    return ROOT/name/ 'index.html' if url.endswith('/') else ROOT/name

def write(url,text):
    f=filepath(url)
    f.parent.mkdir(exist_ok=True,parents=True)
    if not f.exists() or f.read_text()!=text:
        f.write_text(text,encoding='utf-8')

def cat(name): return '/categories/'+CATS[name][0]+'/'
def tag(name): return '/tags/'+({'Python':'python'}.get(name,name.replace(' ','-')))+'/'
def archive(key): return '/archives/'+key.replace('-','/')+'/'
def label(name): return LABELS.get(name,name)
def href(url,title,cl=''):
    return f'<a class="{cl}" href="{e(url)}">{e(title)}</a>'
def group_link(name):
    return href(cat(name),label(name),'cat-link')
def taglinks(p):
    return ''.join(href(tag(t),'#'+t,'taglink') for t in p['tags'] if t!=p['category'])

seen=set()
for p in POSTS:
    date.fromisoformat(p['date'])
    if not p['url'].startswith('/') or '..' in p['url'] or p['url'] in seen or not filepath(p['url']).is_file():
        raise ValueError(p['url'])
    seen.add(p['url'])
    groups[p['category']].append(p)
    if p['category'] not in CATS:
        CATS[p['category']]=(p['category'].replace(' ','-'),'')
    for t in dict.fromkeys(p['tags']):
        tags[t].append(p)
    years[p['date'][:4]].append(p)
    months[p['date'][:7]].append(p)

class Extract(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts=[]
        self.skip=0
    def handle_starttag(self,tag,attrs):
        if tag in ('script','style','svg'): self.skip+=1
        if tag=='img': self.parts.append(dict(attrs).get('alt',''))
    def handle_endtag(self,tag):
        if tag in ('script','style','svg'): self.skip-=1
    def handle_data(self,d):
        if not self.skip:self.parts.append(d)
def plain(text):
    parser=Extract()
    parser.feed(text)
    return ' '.join(' '.join(parser.parts).split())

ASSETS='''<link rel="stylesheet" href="/css/notebook.css">
<script defer src="/js/catalog.js"></script>
<script defer src="/js/notebook.js"></script>'''
def head(url,title,desc):
    return f'''<!doctype html>
<html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{e(title)} · Baolong</title>
<meta name="author" content="Baolong Sun"><meta name="description" content="{e(desc)}">
<link rel="canonical" href="{BASE}{quote(url)}">
{ASSETS}
</head>'''
def header(active='',interactive=False):
    menu=[('/','首页'),('/categories/','分类'),('/archives/','归档'),('/tags/','标签'),('/about/','关于')]
    nav=''.join(f'<a href="{url}"'+(' aria-current="page"' if active==url else '')+'>'+title+'</a>' for url,title in menu)
    theme='' if interactive else '<button id="siteTheme" aria-label="切换深浅主题">☼</button>'
    return f'''<header class="site-head">
<a href="/" class="identity"><svg viewBox="0 0 30 27" aria-hidden="true" fill="currentColor"><path d="M0 6 14 0l14 6-14 6z"/><path d="m0 13 4-2 10 4 10-4 4 2-14 6z" opacity=".7"/><path d="m0 20 4-2 10 4 10-4 4 2-14 6z" opacity=".42"/></svg>Baolong</a>
<nav aria-label="站点导航">{nav}</nav><div class="site-actions"><button id="findOpen" aria-haspopup="dialog"><svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.7" aria-hidden="true"><circle cx="8" cy="8" r="6"/><path d="M13 13l5 5"/></svg>搜索<kbd>/</kbd></button>{theme}</div>
</header>
<dialog id="finder" aria-label="站内搜索"><form method="dialog"><label for="query">搜索文章</label><button value="close" aria-label="关闭搜索">×</button></form>
<input type="search" id="query" placeholder="搜索标题、分类、标签或正文" autocomplete="off">
<nav id="suggested" aria-label="匹配的分类与标签"></nav><div id="hits" aria-live="polite"></div><div id="matches"></div></dialog>'''

def footer():
    return '''<footer class="site-foot"><span>Baolong Sun</span><a href="/links/">链接</a><a href="https://github.com/baolongsun">GitHub ↗</a><a href="#top">回到顶部 ↑</a></footer>'''
def page(url,title,desc,body,active='',kind='listing'):
    write(url,head(url,title,desc)+f'<body id="top" class="notebook {kind}">'+header(active)+'<main class="surface">'+body+'</main>'+footer()+'</body></html>\n')

def bars(items,selected=''):
    result=''
    for title,url,qty in items:
        active=' aria-current="page"' if selected==url else ''
        result+=f'<a href="{e(url)}"{active}><span>{e(title)}</span><small>{qty}</small></a>'
    return result
def rail(current=''):
    result=bars([('全部文章','/',len(POSTS))],current)
    for name in CATS:
        if name not in groups:continue
        result+=bars([(label(name),cat(name),len(groups[name]))],current)
        if name=='AI Infra':
            result+='<div class="subtopics">'+bars([(t,tag(t),len(tags[t])) for t in ('Triton','MoE') if t in tags],current)+'</div>'
    return '<aside class="rail"><h2>按主题阅读</h2><nav aria-label="主题列表">'+result+'</nav></aside>'
def entries(posts,compact=False):
    rows=[]
    for p in posts:
        title=href(p['url'],p['title'],'entry-title')
        meta=group_link(p['category'])+taglinks(p)
        if compact:
            rows.append(f'<li class="timeline"><time>{p["date"][5:]}</time>{title}<span>{e(p.get("series",label(p["category"])))}</span></li>')
        else:
            rows.append(f'''<li class="entry"><time>{p["date"]}</time><div><h3>{title}</h3>
<p>{e(p["excerpt"])}</p><div class="entry-meta">{meta}</div></div></li>''')
    return '<ul class="entries">'+'\n'.join(rows)+'</ul>'
def intro(title,desc,kicker,art=False):
    graphic=''
    if art:
        graphic='''<svg class="wave" viewBox="0 0 420 134" fill="none" aria-hidden="true"><defs><pattern id="dots" width="13" height="13" patternUnits="userSpaceOnUse"><circle cx="3" cy="3" r="1" fill="currentColor" opacity=".32"/></pattern></defs><rect width="420" height="134" fill="url(#dots)"/>'''
        for j in range(10):
            x,y=10+j*10,119-j*3
            graphic+=f'<path d="M{x} {y} C{x+105} {y} {x+87} {y-88} {x+152} {y-88} S{x+202} {y} {x+310} {y}" stroke="currentColor" stroke-width="1.4" opacity="{(25+j*8)/100:.2f}"/>'
        graphic+='</svg>'
    return f'<div class="intro"><div><div class="overline">{e(kicker)}</div><h1>{e(title)}</h1><p>{e(desc)}</p></div>{graphic}</div>'
def count(title,n):
    return f'<h2 class="section-title">{e(title)}<small>{n} 篇</small></h2>'
def split(side,content):
    return f'<div class="index-layout">{side}<div class="index-body">{content}</div></div>'
def homepage():
    # Restore the original Fluid cover while keeping the common article index.
    icons={
        '首页':'M2 10 12 2l10 8v12h-7v-8H9v8H2z',
        '归档':'M2 3h20v5H2zm2 7h16v11H4zm5 2v2h6v-2z',
        '分类':'M2 4h8l2 3h10v13H2z',
        '标签':'M2 3h10l10 10-9 9L2 11zm4 3v3h3V6z',
        '关于':'M12 2a5 5 0 1 1 0 10 5 5 0 1 1 0-10M3 22v-2a7 7 0 0 1 7-6h4a7 7 0 0 1 7 6v2z',
    }
    nav=header('/')
    nav=re.sub(r'(<a href="/" class="identity">).*?</a>',r"\1Baolong's Blog</a>",nav,count=1)
    for title,shape in icons.items():
        icon=f'<svg aria-hidden="true" viewBox="0 0 24 24"><path fill="currentColor" fill-rule="evenodd" d="{shape}"/></svg>'
        nav=nav.replace('>'+title+'</a>','>'+icon+title+'</a>',1)
    nav=nav.replace('id="findOpen"', 'id="findOpen" aria-label="搜索文章" title="搜索文章 ( / )"')
    nav=nav.replace('搜索<kbd>/</kbd>','')
    nav=nav.replace('<nav aria-label="站点导航">','<nav id="homeMenu" aria-label="站点导航">')
    nav=nav.replace('</div>\n</header>','''<button id="menuToggle" aria-expanded="false" aria-controls="homeMenu" aria-label="切换导航菜单"><svg viewBox="0 0 24 24" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M2 5h20M2 12h20M2 19h20"/></svg></button></div>
</header>''')
    doc=head('/',"Baolong's Blog",'Baolong Sun 的个人博客，记录 GPU 编程、AI Infra、概率统计与视觉学习。')
    doc=doc.replace('</head>','''<link rel="preload" as="image" href="/img/default.jpg">
<link rel="stylesheet" href="/css/home.css">
<script defer src="/js/home.js"></script>
</head>''')
    cover='''<div class="home-cover" id="banner">
<img src="/img/default.jpg" width="1920" height="1080" alt="" fetchpriority="high">
<h1><span id="subtitle">你是我唯一想要的了解</span><span class="typing-cursor" aria-hidden="true">_</span></h1>
<a class="scroll-down" href="#board" aria-label="向下浏览文章"><svg width="34" height="34" fill="none" stroke="currentColor" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" viewBox="0 0 32 32" aria-hidden="true"><path d="m6 11 10 10 10-10"/></svg></a>
</div>'''
    listing=split(rail('/'),count('最新文章',len(POSTS))+entries(POSTS))
    write('/',doc+'<body id="top" class="notebook home">'+nav+cover+
          '<main class="surface" id="board" tabindex="-1">'+listing+'</main>'+footer()+'</body></html>\n')

def reading_order(posts):
    return sorted(posts, key=lambda p: p.get('series_order', float('inf')))

def topics():
    homepage()
    sections=''
    for name in CATS:
        if name not in groups:continue
        posts=groups[name]
        url=cat(name)
        title,desc=name,CATS[name][1]
        related=sorted({t for p in posts for t in p['tags'] if t!=name},key=lambda t:(t not in ['Triton','MoE'],t))
        chips='<div class="chips">'+''.join(href(tag(t),t+' · '+str(len(tags[t]))) for t in related)+'</div>'
        sections+=f'<section class="category-block"><h2>{href(url,name+" ↗")}<small>{len(posts)} 篇</small></h2><p>{e(desc)}</p>{chips}{entries(posts,True)}</section>'
        for route in ([url,'/ai-infra/'] if name=='AI Infra' else [url]):
            page(route,title,desc,intro(title,desc,'分类　/　'+str(len(posts))+' 篇')+split(rail(url),chips+entries(posts)),'/categories/')
    page('/categories/','分类','按学习方向浏览文章',intro('文章分类',f'{len(groups)} 个分类，{len(POSTS)} 篇文章。Triton 和 MoE 收录在 AI Infra 下。','CATEGORIES')+split(rail(),sections),'/categories/')
    cloud=bars([(name,tag(name),len(ps)) for name,ps in sorted(tags.items(),key=lambda v:(-len(v[1]),v[0]))])
    page('/tags/','标签','按关键词查找文章',intro('全部标签','一篇文章可以带有多个标签。点击标签查看对应文章。',f'TAGS　/　{len(tags)} 个标签')+f'<nav class="tag-grid">{cloud}</nav>','/tags/')
    if len({tag(t).casefold() for t in tags})!=len(tags):raise ValueError('Tag paths collide')
    for name,posts in tags.items():
        if name=='Triton':
            posts=reading_order(posts)
        desc={'Triton':'按学习顺序阅读。先了解 GPU 硬件和 Triton 常用指令，再动手做向量加法和分块矩阵乘法。','MoE':'专家路由、负载均衡与通算融合。'}.get(name,'按发布时间从新到旧排列。')
        page(tag(name),name,desc,intro('#'+name,desc,f'标签　/　{len(posts)} 篇')+split(rail(tag(name)),entries(posts)),'/tags/')
def archives():
    pages={'/archives/':('文章归档',POSTS)}
    links=[('全部年份','/archives/',len(POSTS))]
    for year,ps in years.items():
        pages[archive(year)]=(year+' 年',ps)
        links.append((year+' 年',archive(year),len(ps)))
        for month,ms in months.items():
            if month[:4]!=year: continue
            m=f'{year} 年 {int(month[5:])} 月'
            pages[archive(month)]=(m,ms)
            links.append((m,archive(month),len(ms)))
    for path,(title,ps) in pages.items():
        side='<aside class="rail"><h2>按日期浏览</h2><nav>'+bars(links,path)+'</nav></aside>'
        content=''
        for m in months:
            current=[p for p in ps if p['date'].startswith(m)]
            if not current: continue
            content+=f'<section class="category-block"><h2>{href(archive(m[:4]),m[:4]+" 年")} / {href(archive(m),str(int(m[5:]))+" 月")}<small>{len(current)} 篇</small></h2>{entries(current,True)}</section>'
        page(path,title,'全部文章按年月归档',intro(title,'按发布日期倒序排列，每篇文章只统计一次。',f'ARCHIVES　/　{len(ps)} 篇')+split(side,content),'/archives/')
def extras():
    page('/about/','关于','Baolong Sun',intro('Baolong Sun','你是我唯一想要的了解','ABOUT',True)+
         '<section class="category-block"><h2>博客里写些什么</h2><p>这里记录我在大模型推理、GPU 编程、统计和类脑视觉方面的学习过程。</p><div class="chips">'+
         ''.join(group_link(n) for n in groups)+href('https://github.com/baolongsun','GitHub ↗')+'</div></section>','/about/')
    page('/links/','链接','博客链接',intro('链接','建站工具与参考资料。','LINKS')+'<div class="chips">'+''.join(href(u,n+' ↗') for n,u in [('GitHub','https://github.com/baolongsun'),('Fluid','https://hexo.fluid-dev.com/'),('Fluid 文档','https://hexo.fluid-dev.com/docs/'),('Fluid 仓库','https://github.com/fluid-dev/hexo-theme-fluid')])+'</div>')
    page('/404.html','页面未找到','页面未找到',intro('页面未找到','可以使用顶部搜索，也可以从分类或归档找回文章。','404')+'<div class="chips"><a href="/">返回首页</a><a href="/archives/">查看归档</a></div>')

def related(post):
    key=post.get('series')
    seq=[p for p in reversed(POSTS) if (p.get('series')==key if key else p['category']==post['category'])]
    rel=''
    seq=reading_order(seq)
    if key=='MoE':
        seq.sort(key=lambda p:'fusion-dataflow' in p['url'])
    if len(seq)>1:
        rel='<span>'+e(key or label(post['category']))+' · 阅读顺序</span>'+''.join(
            f'<span aria-current="page">{i:02}　{e(p["title"])}</span>' if p==post else href(p['url'],f'{i:02}　'+p['title'])
            for i,p in enumerate(seq,1))
    else:
        rel='<span>继续阅读</span>'
        index=POSTS.index(post)
        if index>0:rel+=href(POSTS[index-1]['url'],'较新一篇 · '+POSTS[index-1]['title'])
        if index+1<len(POSTS):rel+=href(POSTS[index+1]['url'],'较早一篇 · '+POSTS[index+1]['title'])
    if 'fusion-dataflow' in post['url']:
        rel+=href('https://github.com/baolongsun/baolongsun.github.io/blob/main/ai-infra/moe-fusion-dataflow.md','查看 Markdown 版与 Mermaid 图 ↗')
    return '<nav class="related" aria-label="相关阅读">'+rel+'</nav>'

def render_article(p):
    url=p['url']
    src=filepath(url).read_text()
    if '<!--SITE-START-->' in src:
        src=re.sub(r'<!--SITE-START-->.*?<!--SITE-END-->',lambda _: '<!--SITE-START-->'+header('',True)+'<!--SITE-END-->',src,flags=re.S)
        src=re.sub(r'<!--REL-START-->.*?<!--REL-END-->',lambda _: '<!--REL-START-->'+footer()+'<!--REL-END-->',src,flags=re.S)
        if 'src="/js/notebook.js"' not in src:
            src=src.replace('</head>',ASSETS+'\n<link rel="canonical" href="'+BASE+quote(url)+'">\n</head>')
        write(url,src)
        return plain(src.split('<div class="wrap hero">',1)[-1].split('</main>')[0])
    if '<!--POST-START-->' not in src:
        # New standalone posts stay intact and are still included in every index.
        return plain(src)
    body=src.split('<!--POST-START-->',1)[1].split('<!--POST-END-->',1)[0].strip()
    toc=''.join(href('#'+id_,plain(heading)) for id_,heading in re.findall(r'<h2 id="([^"]+)">(.*?)</h2>',body))
    credit='Baolong Sun · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>' if url.startswith('/2023/') else 'Baolong Sun'
    title,desc=p['title'],p['excerpt']
    lead=f'''<div class="post-head"><div class="entry-meta">{group_link(p['category'])}{taglinks(p)}</div>
<h1>{e(title)}</h1><p>{e(desc)}</p><div class="byline"><time>{p["date"]}</time>　{credit}</div></div>'''
    side=f'<aside class="rail post-toc"><h2>本篇目录</h2><nav>{toc}<a href="#top">↑ 回到顶部</a></nav></aside>'
    extra=' fusion' if 'fusion-dataflow' in url else ''
    doc=head(url,title,desc)
    if extra:doc=doc.replace('</head>','<link rel="stylesheet" href="/css/fusion.css"></head>')
    doc+=f'''<body id="top" class="notebook article{extra}">{header()}
<main class="surface">{lead}<div class="index-layout">{side}
<article class="prose">
<!--POST-START-->
{body}
<!--POST-END-->
{related(p)}</article></div></main>{footer()}</body></html>
'''
    write(url,doc)
    return plain(body)

def search():
    data=[]
    root=ET.Element('search')
    for p in POSTS:
        content=render_article(p)
        item=ET.SubElement(root,'entry')
        ET.SubElement(item,'title').text=p['title']
        ET.SubElement(item,'link',href=p['url'])
        ET.SubElement(item,'url').text=p['url']
        ET.SubElement(item,'content',type='html').text=content
        ET.SubElement(ET.SubElement(item,'categories'),'category').text=p['category']
        kinds=ET.SubElement(item,'tags')
        for t in p['tags']:ET.SubElement(kinds,'tag').text=t
        aliases={'概率论与数理统计':'统计 概率统计 statistics 方差 样本','视觉统计学习':'视觉 视网膜 retinal vision','AI Infra':'AIInfra 推理','Python':'数组 Python numpy'}
        more='卡方 chi-square t分布 F分布' if '三大抽样分布' in p['title'] else ''
        data.append(dict(p,body=content,alias=aliases.get(p['category'],'')+' '+more))
    ET.indent(root)
    xml=ET.tostring(root,encoding='unicode',xml_declaration=True)+'\n'
    for url in ['/local-search.xml','/xml/local-search.xml']:write(url,xml)
    topics=[dict(name=label(n),alias=n,url=cat(n),qty=len(items),kind='分类') for n,items in groups.items()]
    topics.extend(dict(name=n,alias=n,url=tag(n),qty=len(items),kind='标签') for n,items in tags.items() if n not in groups)
    def js(items):
        return json.dumps(items,ensure_ascii=False,indent=1).replace('<',r'\u003c')
    write('/js/catalog.js','window.blogCatalog = '+js(data)+';\nwindow.blogTopics = '+js(topics)+';\n')

if __name__=='__main__':
    search()
    topics()
    archives()
    extras()
    print(f'Built {len(POSTS)} posts, {len(groups)} categories, {len(tags)} tags, {len(years)} years, {len(months)} months')
