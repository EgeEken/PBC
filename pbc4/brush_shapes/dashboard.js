const R=RESEARCH, names=R.images, labels=R.labels;
const initial=new Set([R.chosen,'PBC3.1','JPEG','AVIF']);
let enabled=new Set(initial), plotPoints=[], chartScale=null;
const chartImage=$('chartImage'), metric=$('metric'), range=$('range');
names.forEach(n=>chartImage.add(new Option(n,n)));
$('winner').textContent=labels[R.chosen][0];
const best=R.scores[0], control=R.scores.find(r=>r.series==='macro-fovea_full-budget');
const signed=(v,n=2)=>(v>0?'+':'')+v.toFixed(n);
$('winnerNote').textContent='Development-selected · '+best.n+' matched-budget anchors';
$('coverage').textContent=R.measurements+' new measurements · '+R.errors+' failures';
for(const row of R.scores){
 const tr=document.createElement('tr');if(row.series===R.chosen)tr.className='win';
 const cells=[(row.series===R.chosen?'Current PBC4 · ':'')+row.name,signed(row.delta,3)+' dB',signed(row.ssim_delta,4),row.wins+'/'+row.n,signed(row.vs31,3)+' dB',row.mean_budget_pct.toFixed(1)+'%'];
 cells.forEach((v,i)=>{const td=document.createElement('td');td.textContent=v;if(i===1||i===2||i===4)td.className=v.startsWith('+')?'pos':v.startsWith('-')?'neg':'';tr.append(td)});$('rank').querySelector('tbody').append(tr);
}
const geometric=R.scores.filter(x=>x.series.startsWith('shape-')).sort((a,b)=>b.delta-a.delta), bestGeometry=geometric[0];
$('findText').textContent=(R.chosen===control.series?'The learned-budget foveated rectangle remains the strongest fixed candidate in this screen. ':'The best fixed candidate in this screen is '+best.name+'. ')+ 'Best new shape policy: '+bestGeometry.name+' ('+signed(bestGeometry.delta,3)+' dB vs foveated control; '+bestGeometry.wins+'/'+bestGeometry.n+' anchors improved). '+ 'The average is across target budgets, not exactly matched bytes or subjective quality. Use the images below to check whether local structure actually looks better.';
if(R.timing?.length){
 const t=R.timing, b=document.createElement('div');b.innerHTML='<h3>Warm serial decoding (milliseconds)</h3><div class="table-wrap"><table><thead><tr><th>Image / budget</th><th>Current PBC4</th><th>Shape router</th><th>AVIF nearest PSNR</th></tr></thead><tbody></tbody></table></div>';
 for(const name of names.slice(0,3))for(const p of ['compression','high_quality']){
  const tr=document.createElement('tr');for(const v of [name+' / '+p,...['current','router','avif'].map(k=>{const x=t.find(r=>r.image===name&&r.preset===p&&r.role===k);return x?x.median_ms.toFixed(1)+' ms · '+x.psnr.toFixed(2)+' dB':'—'})]){const td=document.createElement('td');td.textContent=v;tr.append(td)}b.querySelector('tbody').append(tr);
 }const note=document.createElement('p');note.className='muted';note.textContent='Three warmed single-thread RGB decodes per stream. AVIF is nearest measured native PSNR (not guaranteed equal rate or quality). The AVIF-speed gate has not been met across images.';b.append(note);$('speedTable').append(b);
}
const fmt=x=>x>=1?x.toPrecision(3):x.toPrecision(2);
const groups=[['Main comparison',[R.chosen,'PBC3.1','JPEG','AVIF']],['New brush geometry',['shape-straight','shape-curved','shape-stencil','shape-router']],['Earlier controls',Object.keys(labels).filter(s=>!['shape-straight','shape-curved','shape-stencil','shape-router','PBC3.1','JPEG','AVIF'].includes(s))]];
function legend(){
 $('legend').replaceChildren();const added=new Set();
 for(const [heading,series] of groups){
  const valid=series.filter(s=>!added.has(s));if(!valid.length)continue;
  const title=document.createElement('div');title.className='legend-section';title.textContent=heading;$('legend').append(title);
  for(const s of valid){added.add(s);const row=document.createElement('label'),input=document.createElement('input'),sw=document.createElement('span'),txt=document.createElement('span');row.className='legend-row';
   input.type='checkbox';input.checked=enabled.has(s);input.disabled=!R.points.some(p=>p.image===chartImage.value&&p.series===s);if(input.disabled)row.classList.add('unavailable');
   input.onchange=()=>{input.checked?enabled.add(s):enabled.delete(s);renderChart()};sw.className='swatch';sw.style.background=s===R.chosen?'#edaa46':labels[s][1];txt.textContent=(s===R.chosen?'Current PBC4 · ':'')+labels[s][0];row.append(input,sw,txt);$('legend').append(row);
  }
 }
}
function frontier(rows,k){
 let best=-Infinity;return rows.filter(p=>Number.isFinite(p[k])).sort((a,b)=>a.bpp-b.bpp||b[k]-a[k]).filter(p=>{if(p[k]<=best)return false;best=p[k];return true});
}
function renderChart(){
 const svg=$('rdPlot'),name=chartImage.value,k=metric.value,rows=R.points.filter(p=>p.image===name),anchors=rows.filter(p=>p.series==='PBC3.1'&&['compression','balanced','quality','high_quality'].includes(p.preset)),pmin=Math.min(...anchors.map(p=>p.bpp)),pmax=Math.max(...anchors.map(p=>p.bpp));
 const active=rows.filter(p=>enabled.has(p.series));const universe=active.length?active:rows;
 let lo=Math.min(...universe.map(p=>p.bpp))*.90,hi=Math.max(...universe.map(p=>p.bpp))*1.1;
 if(range.value==='preset'){lo=pmin*.70;hi=pmax*1.35}else if(range.value==='low'){hi=pmin*1.7;lo=Math.min(lo,pmin*.45)}
 const inside=universe.filter(p=>p.bpp>=lo&&p.bpp<=hi&&Number.isFinite(p[k]));
 if(!inside.length){svg.innerHTML='<text x="460" y="235" text-anchor="middle" fill="#bdc9dc">No measured points in this range. Select another curve or range.</text>';plotPoints=[];return;}
 let ylo=Math.min(...inside.map(p=>p[k])),yhi=Math.max(...inside.map(p=>p[k]));const pad=Math.max((yhi-ylo)*.075,k==='psnr'?.2:.002);ylo-=pad;yhi+=pad;
 const X=82,Y=24,W=805,H=385,l=Math.log10(lo),h=Math.log10(hi),fx=v=>X+(Math.log10(v)-l)/(h-l)*W,fy=v=>Y+H-(v-ylo)/(yhi-ylo)*H;
 let html='<defs><clipPath id="plotClip"><rect x="'+X+'" y="'+Y+'" width="'+W+'" height="'+H+'"/></clipPath></defs>';
 for(let i=0;i<=5;i++){const y=Y+H*i/5,v=yhi-(yhi-ylo)*i/5;html+='<line x1="'+X+'" x2="'+(X+W)+'" y1="'+y+'" y2="'+y+'" stroke="#2b3544"/><text x="'+(X-10)+'" y="'+(y+4)+'" fill="#aebbcf" text-anchor="end" font-size="12">'+v.toFixed(k==='psnr'?1:3)+'</text>'}
 let ticks=[];for(let e=Math.floor(l);e<=Math.ceil(h);e++)for(const a of [1,2,3,5,7]){const v=a*10**e;if(v>=lo&&v<=hi)ticks.push(v)}
 if(ticks.length<3)ticks=Array.from({length:5},(_,i)=>10**(l+(h-l)*i/4));
 let prev=-999;for(const v of ticks){const x=fx(v);if(x-prev<49)continue;prev=x;html+='<line x1="'+x+'" x2="'+x+'" y1="'+Y+'" y2="'+(Y+H)+'" stroke="#2b3544"/><text x="'+x+'" y="'+(Y+H+22)+'" fill="#aebbcf" text-anchor="middle" font-size="12">'+fmt(v)+'</text>'}
 html+='<text x="'+(X+W/2)+'" y="455" fill="#becadd" text-anchor="middle" font-size="13">Complete bitstream (bits/pixel, log scale) · lower is better</text><text transform="translate(21 216) rotate(-90)" text-anchor="middle" fill="#becadd" font-size="13">'+(k==='psnr'?'Native RGB PSNR (dB)':'RGB SSIM (≤1024 px)')+' · higher is better</text><g clip-path="url(#plotClip)">';
 plotPoints=[];
 const order=[...enabled].sort((a,b)=>Number(a===R.chosen)-Number(b===R.chosen));
 for(const s of order){
  const fs=frontier(rows.filter(p=>p.series===s),k),color=s===R.chosen?'#edaa46':labels[s][1],width=s===R.chosen?3.5:2;
  if(!fs.length)continue;
  html+='<path d="'+fs.map((p,i)=>(i?'L':'M')+fx(p.bpp).toFixed(2)+' '+fy(p[k]).toFixed(2)).join(' ')+'" fill="none" stroke="'+color+'" stroke-width="'+width+'" stroke-linejoin="round" '+(s.startsWith('shape-')&&s!==R.chosen?'stroke-dasharray="6 3"':'')+'/>';
  for(const p of fs){const x=fx(p.bpp),y=fy(p[k]);if(x<X||x>X+W||y<Y||y>Y+H)continue;plotPoints.push({p,x,y,color});html+='<circle cx="'+x+'" cy="'+y+'" r="'+(s===R.chosen?4.7:3)+'" fill="'+color+'" stroke="#121721" stroke-width="1"/>'}
 }
 html+='</g>';svg.innerHTML=html;chartScale={X,Y,W,H};
 $('chartInfo').textContent=plotPoints.length+' visible non-dominated measured points · '+[...enabled].filter(s=>rows.some(p=>p.series===s)).length+' curves';
}
function nearest(e){const rect=$('rdPlot').getBoundingClientRect(),x=(e.clientX-rect.left)*920/rect.width,y=(e.clientY-rect.top)*470/rect.height;let best=null,d=Infinity;for(const p of plotPoints){const dd=(p.x-x)**2+(p.y-y)**2;if(dd<d){best=p;d=dd}}return d<650?best:null}
$('rdPlot').onpointermove=e=>{const a=nearest(e),tip=$('chartTip');if(!a){tip.hidden=true;return}const p=a.p;tip.replaceChildren();const title=document.createElement('strong');title.textContent=labels[p.series][0];tip.append(title,document.createElement('br'),document.createTextNode(p.setting+' · '+p.bytes.toLocaleString()+' B'),document.createElement('br'),document.createTextNode(p.bpp.toPrecision(5)+' bpp · '+p.psnr.toFixed(3)+' dB'),document.createElement('br'),document.createTextNode('SSIM '+p.ssim1024.toFixed(5)));tip.hidden=false;const off=$('chartWrap').getBoundingClientRect();tip.style.left=Math.max(5,Math.min(off.width-235,e.clientX-off.left+12))+'px';tip.style.top=Math.max(5,Math.min(off.height-95,e.clientY-off.top-68))+'px'};
$('rdPlot').onpointerleave=()=>{$('chartTip').hidden=true};
$('rdPlot').onclick=e=>{const a=nearest(e);if(!a)return;const p=a.p;const candidates=DATA.map((c,i)=>({c,i})).filter(o=>o.c.image===p.image);if(!candidates.length)return;const exact=candidates.find(o=>o.c.items.some(it=>it.series===p.series&&it.metrics?.bytes===p.bytes));const c=exact||candidates.reduce((a,b)=>Math.abs(Math.log(a.c.bpp/p.bpp))<Math.abs(Math.log(b.c.bpp/p.bpp))?a:b);selector.value=c.i;changeCase();const i=c.c.items.findIndex(it=>it.series===p.series&&it.metrics?.bytes===p.bytes);if(i>=0){right.value=i;load()}$('compare').scrollIntoView({behavior:'smooth'})};
chartImage.onchange=()=>{legend();renderChart()};metric.onchange=renderChart;range.onchange=renderChart;
$('defaults').onclick=()=>{enabled=new Set(initial);legend();renderChart()};$('onlyPBC').onclick=()=>{enabled=new Set([R.chosen,'PBC3.1']);legend();renderChart()};$('allCurves').onclick=()=>{enabled=new Set(Object.keys(labels));legend();renderChart()};
selector.addEventListener('change',()=>{chartImage.value=DATA[Number(selector.value)].image;legend();renderChart()});
legend();renderChart();
