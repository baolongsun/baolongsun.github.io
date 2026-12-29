(()=>{
  'use strict';
  const $=q=>document.querySelector(q);
  const theme=$('#siteTheme');
  if(theme){
    function setTheme(light){
      document.documentElement.dataset.theme=light?'light':'dark';
      theme.textContent=light?'☾':'☼';
      theme.title=light?'切换到深色':'切换到浅色';
      theme.setAttribute('aria-label',theme.title);
    }
    try{setTheme(localStorage.getItem('leetgpu-theme')==='light')}catch{setTheme(false)}
    theme.onclick=()=>{
      setTheme(document.documentElement.dataset.theme!=='light');
      try{localStorage.setItem('leetgpu-theme',document.documentElement.dataset.theme)}catch{}
    };
  }
  const modal=$('#finder'),input=$('#query'),results=$('#matches');
  const norm=s=>s.normalize('NFKC').toLowerCase().replace(/[\s_·-]+/g,'');
  const catalog=(window.blogCatalog||[]).map(p=>({
    p,title:norm(p.title),topic:norm([p.category,...p.tags,p.alias].join(' ')),
    desc:norm(p.excerpt),full:norm(p.body+' '+p.date)
  }));
  function search(){
    const terms=input.value.trim().split(/\s+/).map(norm).filter(Boolean);
    const found=[];
    for(const {p,title,topic,desc,full} of catalog){
      let score=0,matched=true;
      for(const word of terms){
        if(title.includes(word))score+=10;
        else if(topic.includes(word))score+=6;
        else if(desc.includes(word))score+=3;
        else if(full.includes(word))score+=1;
        else{matched=false;break}
      }
      if(matched)found.push({p,score});
    }
    found.sort((a,b)=>b.score-a.score);
    results.replaceChildren();
    const quick=$('#suggested');
    quick.replaceChildren();
    if(terms.length){
      const suggestions=(window.blogTopics||[]).filter(t=>terms.every(word=>norm(t.name+' '+t.alias).includes(word)));
      suggestions.sort((a,b)=>Number(norm(b.name)===terms.join(''))-Number(norm(a.name)===terms.join('')));
      for(const t of suggestions.slice(0,4)){
        const a=document.createElement('a');
        a.href=t.url;a.textContent=t.kind+' · '+t.name+' ('+t.qty+')';quick.append(a);
      }
    }
    $('#hits').textContent=found.length?'共 '+found.length+' 篇文章':'没有匹配的文章。试试 Triton、统计或 Python。';
    for(const {p} of found){
      const a=document.createElement('a');
      a.href=p.url;
      for(const [type,value] of [['small',p.date+'　/　'+p.category],['b',p.title],['span',p.excerpt]]){
        const el=document.createElement(type);
        el.textContent=value;
        a.append(el);
      }
      results.append(a);
    }
    results.scrollTop=0;
  }
  function openSearch(){modal.showModal();input.focus();input.select();search()}
  $('#findOpen').onclick=openSearch;
  input.addEventListener('input',search);
  input.addEventListener('keydown',e=>{
    if((e.key==='Enter'||e.key==='ArrowDown')&&!e.isComposing){
      e.preventDefault();
      const first=results.querySelector('a');
      if(e.key==='ArrowDown') first?.focus(); else first?.click();
    }
  });
  modal.addEventListener('click',e=>{
    if(e.target!==modal)return;
    const r=modal.getBoundingClientRect();
    if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)modal.close();
  });
  document.addEventListener('keydown',e=>{
    if(modal.open||e.isComposing||e.target.closest('input,textarea,select,[contenteditable]'))return;
    if(e.key==='/'&&!e.altKey&&!e.metaKey&&!e.ctrlKey){e.preventDefault();openSearch()}
  });
  const chapters=[...document.querySelectorAll('.post-toc a:not([href="#top"])')].map(link=>[link,document.getElementById(link.hash.slice(1))]).filter(([,h])=>h);
  if(chapters.length){
    let current=null;
    function update(){
      let best=chapters[0][0];
      for(const [a,h] of chapters)if(h.getBoundingClientRect().top<=Math.max(90,innerHeight*.2))best=a;
      if(scrollY>0&&scrollY+innerHeight>=document.documentElement.scrollHeight-5)best=chapters.at(-1)[0];
      if(current===best)return;
      current?.removeAttribute('aria-current');
      current=best;
      current.setAttribute('aria-current','location');
      const rail=best.parentElement;
      if(rail.scrollWidth>rail.clientWidth)rail.scrollLeft=best.offsetLeft-rail.clientWidth*.35;
    }
    update();
    addEventListener('scroll',update,{passive:true});addEventListener('resize',update);
  }
  document.querySelectorAll('.prose img').forEach(img=>{
    if(img.closest('a'))return;
    const zoom=document.createElement('a');
    zoom.href=img.src;zoom.className='zoom';zoom.target='_blank';zoom.rel='noopener';
    zoom.title='查看原图';img.before(zoom);zoom.append(img);
  });
  document.querySelectorAll('.prose pre').forEach(pre=>{
    if(!pre.querySelector('code'))return;
    const wrapper=document.createElement('div'),btn=document.createElement('button');
    pre.before(wrapper);wrapper.append(btn,pre);wrapper.className='snippet';
    btn.className='copy-code';btn.textContent='复制';
    btn.onclick=async()=>{
      try{await navigator.clipboard.writeText(pre.textContent);btn.textContent='已复制'}
      catch{const r=document.createRange();r.selectNodeContents(pre);getSelection().removeAllRanges();getSelection().addRange(r);btn.textContent='已选中'}
      setTimeout(()=>btn.textContent='复制',2000);
    };
  });
})();
