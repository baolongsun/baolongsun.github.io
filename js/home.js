(()=>{
  const head=document.querySelector('.site-head');
  const toggle=document.getElementById('menuToggle');
  const cover=document.getElementById('banner');
  const photo=cover.querySelector('img');
  const reduced=matchMedia('(prefers-reduced-motion: reduce)');
  function menu(open){
    toggle.setAttribute('aria-expanded',String(open));
    head.classList.toggle('open',open);
  }
  head.classList.add('ready');
  toggle.onclick=()=>menu(!head.classList.contains('open'));
  document.addEventListener('click',event=>{
    if(!toggle.contains(event.target))menu(false);
  });
  document.addEventListener('keydown',event=>{
    if(event.key==='Escape' && head.classList.contains('open')){menu(false);toggle.focus()}
  });
  let frame;
  function scroll(){
    frame=0;
    const y=Math.max(0,scrollY);
    head.classList.toggle('solid',y>42);
    photo.style.transform=reduced.matches?'none':'translateY('+Math.min(y,cover.offsetHeight)*.32+'px)';
  }
  function schedule(){if(!frame)frame=requestAnimationFrame(scroll)}
  addEventListener('scroll',schedule,{passive:true});
  addEventListener('resize',schedule);
  reduced.addEventListener?.('change',schedule);
  scroll();
  if(!reduced.matches&&scrollY<10&&!location.hash){
    const subtitle=document.getElementById('subtitle');
    const text=subtitle.textContent;
    subtitle.parentElement.setAttribute('aria-label',text);
    subtitle.textContent='';
    let i=0;
    const timer=setInterval(()=>{
      subtitle.textContent=text.slice(0,++i);
      if(i>=text.length)clearInterval(timer);
    },70);
  }
})();
