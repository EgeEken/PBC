const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const report = process.argv[2] || 'shape4/report/index.html';
const html = fs.readFileSync(report,'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const data = JSON.parse(fs.readFileSync(path.join(path.dirname(report),'report_data.json'),'utf8'));
const assets = new Map(data.cases.flatMap(c=>c.items.map(i=>[i.path,[c.width,c.height]])));

class Element {
  constructor(tag='div'){
    this.tagName=tag.toUpperCase(); this.children=[]; this.style={}; this.classList={add(){}};
    this.value=''; this.innerHTML=''; this.textContent=''; this.hidden=false;this.events={};
    this.clientWidth=920;this.clientHeight=470;
  }
  add(option){if(!this.children.length)this.value=String(option.value);this.children.push(option)}
  append(...nodes){this.children.push(...nodes)}
  replaceChildren(...nodes){this.children=nodes;this.value=''}
  querySelector(sel){assert.equal(sel,'tbody');return this.tbody ||= new Element('tbody')}
  setAttribute(name,value){this[name]=value}
  addEventListener(name,fn){(this.events[name] ||= []).push(fn)}
  fire(name,event={}){this['on'+name]?.(event);for(const cb of this.events[name]||[])cb(event)}
  getContext(){return new Proxy({}, {get:(obj,key)=>obj[key]||(()=>{}),set:(obj,key,val)=>(obj[key]=val,true)})}
  getBoundingClientRect(){return {left:0,top:0,width:920,height:470}}
  scrollIntoView(){}
  setPointerCapture(){}
}
const elements=Object.fromEntries([...html.matchAll(/\bid="([^"]+)"/g)].map(m=>[m[1],new Element()]));
elements.metric.value='psnr';elements.range.value='preset';elements.divider.value='50';
const $=id=>{assert.ok(elements[id], 'Missing element '+id);return elements[id]};
const documentMock = {getElementById:$,createElement:tag=>new Element(tag),createTextNode:text=>({textContent:text}),activeElement:{tagName:'BODY'}};
Object.defineProperty(globalThis,'top',{value:globalThis,configurable:false,writable:false});
Object.assign(globalThis,{
  document:documentMock,
  window:{devicePixelRatio:1,addEventListener(){}},
  Option:class{constructor(label,value){this.label=label;this.value=String(value)}},
  ResizeObserver:class{constructor(fn){this.fn=fn}observe(){}},
  Image:class{set src(filename){
    const size = assets.get(filename);
    if(!size || !fs.existsSync(path.join(path.dirname(report),filename)))return queueMicrotask(()=>this.onerror());
    [this.naturalWidth,this.naturalHeight]=size;queueMicrotask(()=>this.onload());
  }}
});
const ready=()=>new Promise(resolve=>setImmediate(resolve));
const markers=()=>($('rdPlot').innerHTML.match(/<circle /g)||[]).length;
const checkPlot=()=>{
  assert.ok(markers()>0,'No plotted measurements: '+$('chartImage').value+' '+$('metric').value+' '+$('range').value);
  assert.ok(!/NaN|Infinity/.test($('rdPlot').innerHTML),'Invalid SVG coordinate');
};

(async()=>{
  vm.runInThisContext(script,{filename:report});
  await ready();
  assert.equal($('startupStatus').hidden,true,$('startupStatus').textContent);
  assert.equal($('winner').textContent,data.labels[data.chosen][0]);
  assert.equal($('chartImage').children.length,data.images.length);
  assert.equal($('case').children.length,data.cases.length);
  assert.equal($('loading').hidden,true,$('loading').textContent);
  checkPlot();
  const init=markers();
  $('onlyPBC').fire('click');assert.ok(markers()<init);
  $('allCurves').fire('click');assert.ok(markers()>init);
  let charts=0;
  for(const name of data.images)for(const metric of ['psnr','ssim1024'])for(const range of ['preset','all','low']){
    $('chartImage').value=name;$('chartImage').fire('change');
    $('metric').value=metric;$('metric').fire('change');
    $('range').value=range;$('range').fire('change');
    for(const mode of ['defaults','onlyPBC','allCurves']){
      $(mode).fire('click');checkPlot();charts++;
    }
  }
  $('chartImage').value=data.images[0];$('chartImage').fire('change');$('range').value='preset';$('range').fire('change');$('defaults').fire('click');
  const first=$('legend').children.find(e=>e.className==='legend-row').children[0];
  const before=markers();first.checked=false;first.fire('change');assert.ok(markers()<before);
  first.checked=true;first.fire('change');assert.equal(markers(),before);
  let compared=0;
  for(const [i,c] of data.cases.entries()){
    $('case').value=String(i);$('case').fire('change');await ready();
    assert.equal($('loading').hidden,true,$('loading').textContent);
    assert.equal($('left').children.length,c.items.length);
    assert.equal($('right').children.length,c.items.length);
    for(const j of c.items.keys()){
      $('right').value=String(j);$('right').fire('change');await ready();
      assert.equal($('loading').hidden,true,$('loading').textContent);compared++;
    }
    $('side').fire('click');$('actual').fire('click');assert.equal($('zoom').textContent,'100%');
    $('split').fire('click');$('fit').fire('click');$('flash').fire('click');$('flash').fire('click');
  }
  const point=/<circle cx="([^"]+)" cy="([^"]+)"/.exec($('rdPlot').innerHTML);
  assert.ok(point);const pointer={clientX:Number(point[1]),clientY:Number(point[2])};
  $('rdPlot').fire('pointermove',pointer);assert.equal($('chartTip').hidden,false);
  $('rdPlot').fire('click',pointer);await ready();assert.equal($('loading').hidden,true);
  console.log('PASS:',charts,'chart configurations,',data.cases.length,'comparison cases,',compared,'individual image selections, toggles, marker links and zoom; browser globals simulated, not a browser rendering test.');
})().catch(err=>{console.error(err);process.exitCode=1});
