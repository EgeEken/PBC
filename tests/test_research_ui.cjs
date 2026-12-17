const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {File} = require("node:buffer");
global.File = File;
const archive = require("../pbc4_experimental/archive.json");
const image = Object.keys(archive.images)[0];
const rows = archive.images[image].rows;
const policies = Object.fromEntries([...new Set(rows.filter(r=>r.codec.startsWith("PBC4")).map(r=>r.codec))].map(c=>[c,c]));
const catalog = {current:"PBC4_LAYERED",featured:["PBC4A"],policies,presets:["compression","balanced","quality","high_quality"],extended:["extended2x","extended4x"],archive_images:[image]};
class Element {
  constructor(tag="div") {
    this.tag=tag;this.children=[];this.dataset={};this.style={};
    this.classList={toggle(){},add(){},remove(){}};
    this.checked=false;this.disabled=false;this.value="";this.hidden=false;
  }
  append(...children){for(const c of children){if(typeof c==="object"){c.parentElement=this;this.children.push(c);}}}
  replaceChildren(...children){this.children=[];this.append(...children);if(this.tag==="select")this.value=this.options[0]?.value||"";}
  add(c){this.append(c);}
  get options(){return this.children.filter(c=>c.tag==="option");}
  set innerHTML(html){
    this.children=[];
    const stack=[this];
    for(const m of html.matchAll(/<\/?([\w-]+)([^>]*)>/g)){
      const [,tag,attrs]=m;if(m[0][1]==="/"){if(stack.length>1)stack.pop();continue;}
      const e=new Element(tag);
      for(const a of attrs.matchAll(/([\w-]+)(?:="([^"]*)"|='([^']*)')?/g)){
        const key=a[1],v=a[2]??a[3]??true;
        if(key.startsWith("data-"))e.dataset[key.slice(5).replace(/-([a-z])/g,(_,x)=>x.toUpperCase())]=v;
        else e[key]=v;
      }
      stack.at(-1).append(e);
      if(!["input","img","br","hr"].includes(tag))stack.push(e);
    }
    for(const e of this.querySelectorAll("select"))e.value=e.options.find(o=>o.selected)?.value||e.options[0]?.value||"";
  }
  querySelectorAll(selector){
    const matches=e=>selector==="input:checked:not(:disabled)"?e.tag==="input"&&e.checked&&!e.disabled:selector.startsWith("[data-")?Object.keys(e.dataset).some(k=>k===selector.slice(6,-1).replace(/-([a-z])/g,(_,x)=>x.toUpperCase())):selector===e.tag;
    return this.children.flatMap(e=>[...(matches(e)?[e]:[]),...e.querySelectorAll(selector)]);
  }
  querySelector(s){return this.querySelectorAll(s)[0];}
  removeAttribute(k){delete this[k];}
  on(name,fn){this[name]=fn;}
  removeAllListeners(name){delete this[name];}
}
global.Option=function(label,value){const e=new Element("option");e.value=value;e.textContent=label;return e;};
const body = new Element("body");
for(const id of ["view-benchmark","view-live","view-research"]){const e=new Element();e.id=id;body.append(e);}
for(const benchTab of ["database","live","research"]){const e=new Element("button");e.dataset.benchTab=benchTab;body.append(e);}
function find(e,id){if(e.id===id)return e;for(const c of e.children){const found=find(c,id);if(found)return found;}}
global.document={body,createElement:t=>new Element(t),getElementById:id=>find(body,id),querySelectorAll:s=>body.querySelectorAll(s)};
global.window=global;window.addEventListener=()=>{};
global.createViewerCamera=()=>({reset(){}});
global.loadPlotly=async()=>{};
global.Plotly={react:async(e,traces)=>{e.traces=traces;},purge(){}};
const calls=[];
const response=x=>({ok:true,status:200,json:async()=>x});
global.fetch=async(url,options)=>{
  calls.push(url);
  if(url.endsWith("/catalog"))return response(catalog);
  if(url.endsWith("/experimental"))return response({codecs:{},variants:{},profiles:{}});
  if(url.includes("/source/"))return {ok:true,blob:async()=>new Blob(["image"],{type:"image/png"})};
  if(url.includes("/archive/"))return response({rows,note:"Historical timings"});
  if(url.includes("/jobs?"))return response({jobs:[["PBC4A","compression",null]]});
  if(url.endsWith("/live_source"))return response({token:"test",width:96,height:128});
  if(url.endsWith("/prepare"))return response({targets:{compression:512,balanced:1024,quality:2048,high_quality:4096}});
  if(url.endsWith("/point"))return response(rows.find(r=>r.codec==="PBC4A"&&r.variant==="compression"));
  if(options?.method==="DELETE")return response({});
  throw Error("Unexpected fetch "+url);
};
require("../static/benchmark.js");
const $=id=>document.getElementById(id);
(async()=>{
  await BenchmarkPage.show("research");
  assert.equal($("view-research").hidden,false);
  assert.equal($("view-live").hidden,true);
  assert.deepEqual(new Set($("research-run-codecs").querySelectorAll("input:checked:not(:disabled)").map(e=>e.value)),new Set(["PBC3","JPEG","AVIF","PBC4A","PBC4_LAYERED"]));
  $("research-archive").value=image;
  $("research-archive").onchange();
  await $("research-load-archive").onclick();
  assert.match($("research-status").textContent,/Frozen research/);
  assert.equal($("research-plot-rd").traces.length,5);
  assert.equal($("research-plot-eq").traces.length,5);
  assert.equal($("research-plot-dec").traces[0].x.length,5);
  assert.equal($("research-export").disabled,false);
  const c=$("research-filters").querySelectorAll("input").find(e=>e.value==="PBC4A");c.checked=false;$("research-filters").onchange({target:c});
  assert.equal($("research-plot-rd").traces.length,4);
  for(const e of $("research-run-codecs").querySelectorAll("input"))e.checked=e.value==="PBC4A";
  $("research-trials").value="1";
  await $("research-start").onclick();
  assert.match($("research-status").textContent,/Finished · 1 measurements/);
  assert(calls.some(url=>url.includes("/research/prepare")));
  assert(calls.some(url=>url.includes("/research/point")));
  await BenchmarkPage.show("live");
  assert.equal($("view-research").hidden,true);
  assert.equal($("view-live").hidden,false);
  assert.equal($("live-plot-rd").traces.length,0);
  assert(!$("live-run-codecs").querySelectorAll("input").some(e=>e.value==="PBC4A"));
  console.log("Experimental UI flow passed (mock DOM/network).");
})().catch(err=>{console.error(err);process.exitCode=1;});
