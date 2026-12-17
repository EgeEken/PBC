"use strict";

window.BenchmarkPage = (() => {
  const $ = id => document.getElementById(id);
  const CODECS = ["PBC3","JPEG","JPEG2000","WEBP","JXL","AVIF","PNG","PULSE","JPEG_AI","VVC"];
  const EXPERIMENTAL=["PULSE","JPEG_AI","VVC"];
  let experimental={}, experimentalVariants={}, researchPolicies={}, researchCatalog=null, researchCatalogPromise=null;
  const COLORS = {PBC3:"#ff3b41",JPEG:"#7d8cff",JPEG2000:"#4fa3ff",WEBP:"#54c0ff",JXL:"#c084fc",AVIF:"#34d39a",PNG:"#ef19ef",PULSE:"#f4aa45",JPEG_AI:"#ed729f",VVC:"#f49a7c"};
  const LABELS = {PBC3:"PBC",JPEG:"JPEG",JPEG2000:"JPEG2000",WEBP:"WebP",JXL:"JPEG XL",AVIF:"AVIF",PNG:"PNG",PULSE:"PULSE",JPEG_AI:"JPEG AI",VVC:"VVC"};
  const charts = [
    {id:"rd", title:"Rate–distortion", x:"bpp", y:"quality", wide:true},
    {id:"eq", title:"Quality vs encode time", x:"encode_seconds", y:"quality"},
    {id:"dq", title:"Quality vs decode time", x:"decode_seconds", y:"quality"},
    {id:"enc", title:"Encode speed", bar:"encode_seconds"},
    {id:"dec", title:"Decode speed", bar:"decode_seconds"}
  ];
  const state = {
    database:{points:[],rows:[],show:new Set(CODECS),metric:"psnr",logRate:true,logTime:false},
    live:{points:[],rows:[],show:new Set(CODECS),metric:"psnr",logRate:true,logTime:false},
    research:{points:[],rows:[],show:new Set(["PBC3","JPEG","AVIF"]),metric:"psnr",logRate:true,logTime:false,archived:false,targets:{}}
  };
  let built=false,active="database",visible=false,poll=null,wasRunning=false,requestId=0,fs=null;
  const sessions=Object.fromEntries(["live","research"].map(key=>[key,{file:null,controller:null,paused:false,selection:0,previewUrl:null}]));
  const codesFor=key=>key==="research"?[...CODECS,...Object.keys(researchPolicies)]:CODECS;
  const labelFor=(key,c)=>key==="research"&&c==="PBC3"?"PBC3.1":LABELS[c]||c;
  const researchDefaults=()=>new Set(["PBC3","JPEG","AVIF",researchCatalog?.current,...(researchCatalog?.featured||[])].filter(Boolean));
  const esc = s => String(s ?? "").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
  const number = (v,n=3) => Number.isFinite(v) ? v.toFixed(n) : "—";
  const fmtTime = v => number(v, v<.01?4:3)+"s";
  const root = key => key==="database"?"db":key;
  const liveApi=key=>key==="research"?"/api/benchmark/research":"/api/benchmark";
  async function json(url, options) {
    const res=await fetch(url,options);
    if(!res.ok)throw Error(await res.text());
    return res.json();
  }
  function codecChecks(prefix) {
    const research=prefix.startsWith("research"),run=prefix.endsWith("-run");
    const defaults=research?(run?researchDefaults():state.research.show):null;
    return codesFor(research?"research":"live").map(c=>{
      const disabled=run&&EXPERIMENTAL.includes(c)&&!experimental[c]?.ready;
      const checked=research?defaults.has(c):!(run&&EXPERIMENTAL.includes(c));
      return '<label class="bm-codec" style="--codec:'+COLORS[c]+'"><input type="checkbox" value="'+c+'" '+(checked?'checked ':'')+(disabled?'disabled':'')+'><span>'+esc(labelFor(research?"research":"live",c))+'</span></label>';
    }).join("");
  }
  function chartMarkup(prefix) {
    return '<div class="bm-chart-grid">'+charts.map(c=>
      '<section class="bm-chart'+(c.wide?' bm-wide':'')+'"><div class="bm-chart-head"><h3>'+c.title+'</h3><button class="bm-expand" data-chart="'+c.id+'" title="Fullscreen">⤢</button></div><div class="bm-plot" id="'+prefix+'-plot-'+c.id+'"></div></section>'
    ).join("")+'</div>';
  }
  function filters(prefix) {
    return '<div class="bm-filters"><div class="bm-codecs" id="'+prefix+'-filters">'+codecChecks(prefix)+'</div><div class="bm-controls"><div class="seg" id="'+prefix+'-metric"><button class="seg-btn active" data-metric="psnr">PSNR</button><button class="seg-btn" data-metric="mse">MSE</button></div><label class="bm-check"><input id="'+prefix+'-lograte" type="checkbox" checked> Log bitrate</label><label class="bm-check"><input id="'+prefix+'-logtime" type="checkbox"> Log time</label></div></div>';
  }
  function liveMarkup(key) {
    const research=key==="research";
    return '<div class="bm-intro"><div><p class="eyebrow">PBC · Benchmarks</p><h1>'+(research?'Experimental benchmark':'Live benchmark')+'</h1><p>'+(research?'Compare fixed native-resolution PBC4 policies with PBC3.1 and other codecs.':'Generate rate–distortion and latency curves on your own image.')+'</p></div></div>'+
      (research?'<section class="bm-panel"><div class="bm-panel-heading"><h2>Completed research</h2><span class="bm-sub" id="research-archive-label">Loading snapshot…</span></div><div class="bm-controls"><label class="bm-field bm-run-select">Frozen development image<select id="research-archive"><option value="">Select an image</option></select></label><button class="bm-btn" id="research-load-archive" disabled>Load measurements</button></div><p class="bm-note" id="research-archive-note"></p></section>':'')+
      '<section class="bm-panel bm-live-input"><div class="bm-drop" id="'+key+'-drop"><input type="file" id="'+key+'-file" accept="image/*" hidden><img id="'+key+'-preview" hidden alt="Selected image"><div id="'+key+'-empty"><span class="bm-upload-icon">↥</span><strong>Drop an image, or <span>browse</span></strong><small>Up to 32 MP · 64 MiB</small></div></div><div class="bm-live-actions"><p id="'+key+'-name" class="bm-sub">No image selected</p><div class="bm-codecs" id="'+key+'-run-codecs">'+codecChecks(key+"-run")+'</div>'+
      (research?'<label class="bm-check"><input id="research-extended" type="checkbox"> Also test 2× and 4× HQ byte budgets</label><p class="bm-note" id="research-targets">PBC4 budgets match the measured PBC3.1 preset bytes, never below compression. Select additional variants to test.</p>':'')+
      '<label class="bm-field bm-live-trials">Trials per configuration<select id="'+key+'-trials"><option>1</option><option>2</option><option selected>3</option><option>5</option></select></label><button class="primary-btn bm-primary" id="'+key+'-start" disabled>Run benchmark →</button><button class="bm-btn" id="'+key+'-pause" disabled>Pause</button><button class="bm-btn" id="'+key+'-stop" disabled>Stop</button></div>'+
      '<div class="bm-progress" id="'+key+'-progress" hidden><div class="bm-progress-track"><i></i></div><p id="'+key+'-progress-text"></p></div><p class="bm-status" id="'+key+'-status" role="status"></p></section>'+
      '<section class="bm-results"><div class="bm-panel-heading"><h2>'+(research?'Experimental results':'Live results')+'</h2><span class="bm-sub" id="'+key+'-count"></span>'+(research?'<button class="bm-btn" id="research-export" disabled>Export JSON</button>':'')+'</div>'+filters(key)+chartMarkup(key)+
      '<p class="bm-note" id="'+key+'-results-note">'+(research?'Fresh trials run serially under the existing codec lock. PBC4 initialization-budget inference and brush selection are timed; preset-size discovery, warmup, metrics and transport are excluded. Click a fresh measured point for native-resolution comparison. Speed bars average shown points, not matched-quality speeds.':'Experimental codecs are opt-in; max 13 MP. Their timing scopes differ from in-process codecs; see the codec tooltip. All quality metrics use source-resolution RGB reconstruction. PNG is a lossless reference. Encode timings include PBC reconstruction but exclude metric calculation, transport and quality-setting search.')+'</p><details class="bm-details"><summary>Measured points</summary><div id="'+key+'-table" class="bm-table-wrap"></div></details></section>';
  }
  function build() {
    if(built)return;
    built=true;
    $("view-benchmark").innerHTML=
      '<div class="bm-intro"><div><p class="eyebrow">PBC · Benchmarks</p><h1>Codec benchmarks</h1><p>Compare rate, reconstruction quality and CPU latency on the same images.</p></div><a class="bm-btn" href="/api/benchmark/download_db" download>↓ Download database</a></div>'+
      '<section class="bm-panel"><div class="bm-panel-heading"><h2>Benchmark database</h2><span class="bm-sub" id="db-run-label">Loading runs…</span></div>'+
      '<div class="bm-run-toolbar"><label class="bm-field bm-run-select">Result set<select id="db-run"><option value="latest">Latest complete multi-codec run</option></select></label><label class="bm-field">Min MP<input id="db-minmp" type="number" min="0" step=".1" placeholder="Any"></label><label class="bm-field">Max MP<input id="db-maxmp" type="number" min="0" step=".1" placeholder="Any"></label><button class="bm-btn" id="db-refresh">Refresh</button></div>'+
      '<p class="bm-note" id="db-coverage"></p><details class="bm-details" open><summary>Run a new dataset benchmark</summary><div class="bm-codecs" id="db-run-codecs">'+codecChecks("db-run")+'</div><div class="bm-controls"><label class="bm-field">Trials per configuration<select id="db-trials"><option>1</option><option>2</option><option selected>3</option><option>5</option></select></label><button class="primary-btn bm-primary" id="db-start">Run benchmark →</button><button class="bm-btn" id="db-pause" disabled>Pause</button><button class="bm-btn" id="db-stop" disabled>Stop</button></div><p class="bm-note">New runs are appended to the database. Existing runs are retained. The run uses the bundled dataset; only one benchmark can run at a time.</p></details>'+
      '<div class="bm-progress" id="db-progress" hidden><div class="bm-progress-track"><i></i></div><p id="db-progress-text"></p></div><p class="bm-status" id="db-status" role="status"></p></section>'+
      '<section class="bm-results"><div class="bm-panel-heading"><h2>Benchmark results</h2><span class="bm-sub" id="db-count"></span></div>'+filters("db")+chartMarkup("db")+'<p class="bm-note">Experimental codecs are opt-in. PULSE uses the portable CPU path; JPEG AI and VVC have implementation-specific timing boundaries (see codec tooltip). Speed bars average the displayed operating points; they are descriptive, not a matched-quality speed ranking. Curves use the measured points, without extrapolation. Historical runs may use different codec builds, settings and timing boundaries.</p><details class="bm-details"><summary>Measured points</summary><div id="db-table" class="bm-table-wrap"></div></details></section>'+
      '<section class="bm-panel bm-dataset"><div class="bm-panel-heading"><h2>Benchmark dataset</h2><span class="bm-sub" id="db-dataset-count"></span></div><p>The bundled <code>hpt_data</code> collection spans natural photography, illustrations, screenshots and other images with different source resolutions, detail levels and compression histories.</p><div id="db-gallery" class="bm-gallery"></div></section>';
    for(const key of ["live","research"])$(key==="live"?"view-live":"view-research").innerHTML=liveMarkup(key);
    const fullscreen=document.createElement("div");
    fullscreen.id="bm-fullscreen";fullscreen.hidden=true;
    fullscreen.innerHTML='<div class="bm-fs-panel"><div class="bm-panel-heading"><h2 id="bm-fs-title"></h2><button class="bm-btn" id="bm-fs-close">Close ×</button></div><div id="bm-fs-plot"></div></div>';
    document.body.append(fullscreen);
    $("bm-fs-close").onclick=closeFs;
    fullscreen.onclick=e=>{if(e.target===fullscreen)closeFs();};
    window.addEventListener("keydown",e=>{if(e.key==="Escape"&&fs)closeFs();});
    document.querySelectorAll("[data-bench-tab]").forEach(b=>b.onclick=()=>show(b.dataset.benchTab));
    for(const key of ["database","live","research"]){
      const p=root(key),s=state[key];
      $(p+"-filters").onchange=e=>{const c=e.target.value;if(e.target.checked)s.show.add(c);else s.show.delete(c);render(key);};
      $(p+"-metric").onclick=e=>{const m=e.target.dataset.metric;if(!m)return;s.metric=m;$(p+"-metric").querySelectorAll("button").forEach(b=>b.classList.toggle("active",b.dataset.metric===m));render(key);};
      $(p+"-lograte").onchange=e=>{s.logRate=e.target.checked;render(key);};
      $(p+"-logtime").onchange=e=>{s.logTime=e.target.checked;render(key);};
      const container=$(key==="database"?"view-benchmark":"view-"+key);
      container.querySelectorAll("[data-chart]").forEach(b=>b.onclick=()=>openFs(key,b.dataset.chart));
    }
    $("db-run").onchange=refreshResults;$("db-refresh").onclick=()=>{refreshResults();refreshStatus();};
    for(const id of ["db-minmp","db-maxmp"])$(id).onchange=refreshResults;
    $("db-start").onclick=startDatabase;
    $("db-pause").onclick=async()=>{
      try{await json("/api/benchmark/"+($("db-pause").textContent==="Continue"?"resume":"pause"),{method:"POST"});refreshStatus();}
      catch(e){$("db-status").textContent=e.message;}
    };
    $("db-stop").onclick=async()=>{try{await json("/api/benchmark/stop",{method:"POST"});refreshStatus();}catch(e){$("db-status").textContent=e.message;}};
    for(const key of ["live","research"]){
      const session=sessions[key],drop=$(key+"-drop"),file=$(key+"-file");
      drop.onclick=()=>{if(!session.controller)file.click();};
      file.onclick=e=>e.stopPropagation();
      file.onchange=()=>selectFile(file.files[0],key);
      drop.ondragover=e=>{e.preventDefault();drop.classList.add("drag");};
      drop.ondragleave=()=>drop.classList.remove("drag");
      drop.ondrop=e=>{e.preventDefault();drop.classList.remove("drag");if(!session.controller)selectFile(e.dataTransfer.files[0],key);};
      $(key+"-start").onclick=()=>startLive(key);
      $(key+"-stop").onclick=()=>session.controller?.abort();
      $(key+"-pause").onclick=()=>{
        if(!session.controller)return;
        session.paused=!session.paused;
        $(key+"-pause").textContent=session.paused?"Continue":"Pause";
      };
    }
    $("research-load-archive").onclick=loadResearchArchive;
    $("research-archive").onchange=()=>{$("research-load-archive").disabled=!$("research-archive").value||!!sessions.research.controller;};
    $("research-export").onclick=exportResearch;
    buildComparison();
    loadExperimental();
    researchCatalogPromise=loadResearchCatalog();
  }
  async function loadExperimental(){
    try{
      const data=await json("/api/benchmark/experimental");
      experimental=data.codecs;experimentalVariants=data.variants;
      updateExperimentalAvailability(data.profiles);
    }catch(e){console.warn("Experimental codec availability",e);}
  }
  let experimentalProfiles={};
  function updateExperimentalAvailability(profiles=experimentalProfiles){
    experimentalProfiles=profiles;
    for(const id of ["db-run-codecs","live-run-codecs","research-run-codecs"]){
      for(const input of $(id).querySelectorAll("input"))if(EXPERIMENTAL.includes(input.value)){
        const info=experimental[input.value];
        input.disabled=!info?.ready;
        input.parentElement.title=info?.ready?"Experimental · "+profiles[input.value]:info?.reason||"Unavailable";
      }
    }
    for(const side of ["left","right"]){
      const select=$("bm-"+side+"-codec");
      for(const option of select.options)if(EXPERIMENTAL.includes(option.value))option.disabled=!experimental[option.value]?.ready;
    }
  }
  async function loadResearchCatalog(){
    try{
      researchCatalog=await json("/api/benchmark/research/catalog");
      researchPolicies=researchCatalog.policies;
      const colors=["#ffb74d","#f0df83","#b6a2ff","#86a9a9","#acb6bd","#e18e60","#ee8fbd","#7dd5d9","#d9ce72","#00b9ff","#cfefff","#ff5db7","#e5e5e5"];
      Object.entries(researchPolicies).forEach(([c,label],i)=>{LABELS[c]=label;COLORS[c]=colors[i%colors.length];});
      state.research.show=researchDefaults();
      $("research-run-codecs").innerHTML=codecChecks("research-run");
      $("research-filters").innerHTML=codecChecks("research");
      $("research-archive-label").textContent=researchCatalog.archive_label;
      for(const name of researchCatalog.archive_images)$("research-archive").add(new Option(name,name));
      $("research-archive-note").textContent=researchCatalog.archive_note;
      $("research-start").disabled=!sessions.research.file;
      updateExperimentalAvailability();
    }catch(e){$("research-status").textContent="Experimental registry unavailable: "+e.message;$("research-archive-label").textContent="Unavailable";}
  }
  async function show(key="database") {
    build();visible=true;active=key;
    document.querySelectorAll("[data-bench-tab]").forEach(b=>b.classList.toggle("active",b.dataset.benchTab===key));
    $("view-benchmark").hidden=key!=="database";$("view-live").hidden=key!=="live";$("view-research").hidden=key!=="research";
    closeFs();
    await loadPlotly();
    if(!visible||active!==key)return;
    if(key==="database"){
      refreshResults();refreshStatus();loadDataset();
      if(!poll)poll=setInterval(refreshStatus,2500);
    }else{
      clearInterval(poll);poll=null;
      if(key==="research")await researchCatalogPromise;
      if(visible&&active===key)render(key);
    }
  }
  function hide(){visible=false;clearInterval(poll);poll=null;closeFs();closeImageCompare();}
  let datasetLoaded=false;
  async function loadDataset(){
    if(datasetLoaded)return;
    try{
      const data=await json("/api/benchmark/dataset");
      $("db-dataset-count").textContent=data.count+" images";
      $("db-gallery").innerHTML=(data.images||[]).map(im=>
        '<figure tabindex="0" role="button" data-image="'+esc(im.name)+'"><img loading="lazy" decoding="async" src="/api/benchmark/image/'+encodeURIComponent(im.name)+'" alt="'+esc(im.name)+'"><figcaption><strong>'+esc(im.name)+'</strong><span>'+im.width+' × '+im.height+' · '+number(im.mp,2)+' MP</span></figcaption></figure>'
      ).join("");
      $("db-gallery").querySelectorAll("[data-image]").forEach(card=>{
        card.onclick=()=>loadDatasetImage(card.dataset.image);
        card.onkeydown=e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();card.click();}};
      });
      datasetLoaded=true;
    }catch(e){$("db-dataset-count").textContent="Dataset unavailable";}
  }
  async function refreshResults(){
    const seq=++requestId;
    const run=$("db-run").value||"latest",qs=new URLSearchParams({run_id:run});
    const min=$("db-minmp").value,max=$("db-maxmp").value;
    if(min!=="")qs.set("mp_min",min);if(max!=="")qs.set("mp_max",max);
    try{
      const data=await json("/api/benchmark/results?"+qs);
      if(seq!==requestId)return;
      const runs=data.runs||[];
      const selector=$("db-run");
      selector.innerHTML='<option value="latest">Latest complete multi-codec run</option>'+runs.map(r=>'<option value="'+esc(r.run_id)+'">'+esc(r.run_id+" · "+r.status+(r.metadata?.label?" · "+r.metadata.label:""))+'</option>').join("");
      selector.value=[...selector.options].some(o=>o.value===run)?run:"latest";
      const r=runs.find(x=>x.run_id===data.selected_run);
      $("db-run-label").textContent=r?r.run_id:"No completed run";
      $("db-coverage").textContent=r?((r.metadata?.label||"Historical run")+" · "+r.status+" · "+r.images+" images · "+r.trials+" trial(s) · "+(data.count||0)+" selected samples"+(r.metadata?.codec_revision?" · stream v16":"")):"Select an existing run, or run the benchmark to populate the database.";
      state.database.rows=data.rows||[];
      state.database.points=aggregate(state.database.rows);
      render("database");
    }catch(e){if(seq===requestId)$("db-coverage").textContent="Could not load database: "+e.message;}
  }
  const metrics=["encode_seconds","decode_seconds","bpp","mse","psnr","target_bytes","bytes"];
  function median(xs){xs=xs.filter(Number.isFinite).sort((a,b)=>a-b);const n=xs.length;return n?n%2?xs[n>>1]:(xs[n/2-1]+xs[n/2])/2:NaN;}
  function mean(xs){xs=xs.filter(Number.isFinite);return xs.length?xs.reduce((a,b)=>a+b,0)/xs.length:NaN;}
  function aggregate(rows){
    const groups=new Map();
    for(const row of rows){
      const key=row.codec+"|"+row.variant;
      if(!groups.has(key))groups.set(key,{codec:row.codec,variant:row.variant,q:row.q,images:new Map()});
      const g=groups.get(key),name=row.image||"uploaded";
      if(!g.images.has(name))g.images.set(name,[]);
      g.images.get(name).push(row);
    }
    return [...groups.values()].map(g=>{
      const p={codec:g.codec,variant:g.variant,q:g.q,images:g.images.size};
      for(const m of metrics)p[m]=mean([...g.images.values()].map(rows=>median(rows.map(r=>r[m]))));
      p.timing_scope=[...new Set([...g.images.values()].flat().map(r=>r.timing_scope).filter(Boolean))].join("; ");
      return p;
    });
  }
  function clock(seconds){
    if(!Number.isFinite(seconds))return "–:–:–";
    const n=Math.max(0,Math.floor(seconds));
    return [Math.floor(n/3600),Math.floor(n/60)%60,n%60].map(v=>String(v).padStart(2,"0")).join(":");
  }
  const elapsedLabel=(elapsed,total)=>clock(elapsed)+" / ~"+clock(total==null?NaN:total);
  function progress(prefix,done,total,text){
    const p=$(prefix+"-progress");p.hidden=false;
    p.querySelector("i").style.width=(total?Math.min(100,done/total*100):0)+"%";
    $(prefix+"-progress-text").textContent=text;
  }
  let polling=false;
  async function refreshStatus(){
    if(polling)return;
    polling=true;
    try{
      const s=await json("/api/benchmark/status");
      $("db-start").disabled=!!s.running;$("db-stop").disabled=!s.running;
      $("db-pause").disabled=!s.running;$("db-pause").textContent=s.paused?"Continue":"Pause";
      if(s.running){
        progress("db",s.done||0,s.total,(s.done||0)+" / "+(s.total||"…")+" · "+(s.current?[LABELS[s.current.codec]||s.current.codec,s.current.variant,s.current.image].filter(Boolean).join(" · "):"Preparing"));
        $("db-status").textContent=(s.paused?(s.paused_at?"Benchmark paused":"Pausing after current measurement"):"Benchmark running")+" · "+elapsedLabel(s.elapsed,s.eta_total)+(s.run_id?" · "+s.run_id:"");
      }else{
        $("db-progress").hidden=!wasRunning;
        if(wasRunning){progress("db",s.done||0,s.total,(s.done||0)+" / "+(s.total||"…")+" · finished");if(s.run_id&&!Array.from($("db-run").options).some(o=>o.value===s.run_id))$("db-run").add(new Option(s.run_id,s.run_id));if(s.run_id)$("db-run").value=s.run_id;refreshResults();}
        $("db-status").textContent=s.error||"Ready";
      }
      wasRunning=!!s.running;
    }catch(e){$("db-status").textContent="Could not get benchmark status";}
    finally{polling=false;}
  }
  async function startDatabase(){
    $("db-start").disabled=true;
    const codecs=[...$("db-run-codecs").querySelectorAll("input:checked")].map(x=>x.value);
    try{
      if(!codecs.length)throw Error("Select at least one codec.");
      const r=await json("/api/benchmark/start",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({codecs,n_trials:+$("db-trials").value})});
      if(r.error)throw Error(r.error);
      wasRunning=true;refreshStatus();
    }catch(e){$("db-status").textContent=e.message;$("db-start").disabled=false;}
  }
  async function loadDatasetImage(name){
    const session=sessions.live;
    if(session.controller){toast("Stop the current live benchmark first.");return;}
    const seq=++session.selection;
    await show("live");
    if(seq!==session.selection)return;
    $("live-start").disabled=true;
    $("live-status").textContent="Loading "+name+"…";
    try{
      const [res,data]=await Promise.all([fetch("/api/benchmark/source/"+encodeURIComponent(name)),json("/api/benchmark/results?"+new URLSearchParams({run_id:"complete",image:name}))]);
      if(!res.ok)throw Error("Could not load source image");
      const blob=await res.blob();
      if(seq!==session.selection)return;
      selectFile(new File([blob],name,{type:blob.type}),"live");
      state.live.rows=data.rows||[];state.live.points=aggregate(state.live.rows);
      $("live-status").textContent=state.live.rows.length?"Loaded "+state.live.rows.length+" measurements from "+data.selected_run:"No complete database benchmark yet. Run to measure this image.";
      render("live");
    }catch(e){if(seq===session.selection)$("live-status").textContent=e.message;}
  }
  async function loadResearchArchive(){
    const session=sessions.research,name=$("research-archive").value;
    if(!name||session.controller)return;
    const seq=++session.selection;
    $("research-load-archive").disabled=true;$("research-status").textContent="Loading frozen "+name+"…";
    try{
      const [res,data]=await Promise.all([fetch("/api/benchmark/source/"+encodeURIComponent(name)),json("/api/benchmark/research/archive/"+encodeURIComponent(name))]);
      if(!res.ok)throw Error("Could not load source image");
      const blob=await res.blob();if(seq!==session.selection)return;
      selectFile(new File([blob],name,{type:blob.type}),"research");
      const s=state.research;s.rows=data.rows;s.points=aggregate(s.rows);s.archived=true;s.show=researchDefaults();$("research-filters").innerHTML=codecChecks("research");
      $("research-status").textContent="Frozen research · "+s.rows.length+" measurements · click a point to reconstruct and verify pixels.";
      $("research-results-note").textContent=data.note+" Historical JPEG/AVIF include multiple encoder configurations; an exact pixel hash is required to show an archive reconstruction.";
      render("research");
    }catch(e){if(seq===session.selection)$("research-status").textContent=e.message;}
    finally{$("research-load-archive").disabled=!$("research-archive").value||!!session.controller;}
  }
  const freshResearchNote="Fresh trials run serially under the existing codec lock. PBC4 budget inference and brush selection are timed; preset-size discovery, warmup, metrics and transport are excluded. RD curves show the measured non-dominated points; the table retains every point. Click a measured point for native-resolution reconstruction. Speed bars average shown points, not matched-quality speeds.";
  function selectFile(file,key="live"){
    if(!file)return;
    const session=sessions[key],s=state[key],el=id=>$(key+"-"+id);
    if(file.size>64*1024*1024){el("status").textContent="File exceeds 64 MiB.";return;}
    ++session.selection;session.file=file;s.rows=[];s.points=[];
    if(key==="research"){s.archived=false;s.targets={};el("results-note").textContent=freshResearchNote;el("targets").textContent="PBC4 budgets match measured PBC3.1 preset bytes, never below compression.";}
    el("progress").hidden=true;el("progress").classList.remove("complete");el("status").classList.remove("complete");
    if(visible&&active===key)render(key);
    if(session.previewUrl)URL.revokeObjectURL(session.previewUrl);
    session.previewUrl=URL.createObjectURL(file);
    el("preview").src=session.previewUrl;el("preview").hidden=false;el("empty").hidden=true;
    el("name").textContent=file.name+" · "+number(file.size/1024/1024,2)+" MiB";
    el("start").disabled=key==="research"&&!researchCatalog;el("status").textContent="";
  }
  function exportResearch(){
    const s=state.research;
    if(!s.rows.length)return;
    const payload={image:sessions.research.file?.name,source:s.archived?"frozen research":"fresh HF run",current:researchCatalog?.current,targets:s.targets,note:$("research-results-note").textContent,rows:s.rows};
    const url=URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)],{type:"application/json"}));
    const a=document.createElement("a");a.href=url;a.download="pbc4-research-"+(payload.image||"results")+".json";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  }
  async function startLive(key="live"){
    const session=sessions[key],s=state[key],el=id=>$(key+"-"+id),api=liveApi(key),research=key==="research";
    if(!session.file||session.controller)return;
    const ctrl=new AbortController();session.controller=ctrl;session.paused=false;
    const source=session.file,trials=+el("trials").value;
    el("start").disabled=true;el("stop").disabled=false;el("pause").disabled=false;el("pause").textContent="Pause";el("trials").disabled=true;
    el("progress").classList.remove("complete");el("status").classList.remove("complete");
    if(research){
      s.archived=false;s.targets={};el("results-note").textContent=freshResearchNote;el("load-archive").disabled=true;el("archive").disabled=true;el("extended").disabled=true;
    }
    s.rows=[];s.points=[];render(key);
    let total=0,done=0,failures=[],token=null,complete=false,pausedAt=null,pausedMs=0,current="Preparing image";
    const started=performance.now();
    const update=()=>{
      const elapsed=(performance.now()-started-pausedMs-(pausedAt===null?0:performance.now()-pausedAt))/1000;
      progress(key,done,total,done+" / "+(total||"…")+" · "+current);
      el("status").textContent=(session.paused?(pausedAt===null?"Pausing after current measurement":"Benchmark paused"):"Benchmark running")+" · "+elapsedLabel(elapsed,done?elapsed*total/done:NaN);
    };
    const timer=setInterval(update,500);update();
    async function upload(){
      const fd=new FormData();fd.append("image",source);
      const r=await json("/api/benchmark/live_source",{method:"POST",body:fd,signal:ctrl.signal});
      token=r.token;el("name").textContent=source.name+" · "+r.width+" × "+r.height;
    }
    try{
      const selected=[...el("run-codecs").querySelectorAll("input:checked:not(:disabled)")].map(x=>x.value);
      if(!selected.length)throw Error("Select at least one codec");
      if(research){s.show=new Set(selected);el("filters").innerHTML=codecChecks(key);}
      const params=new URLSearchParams({codecs:selected.join(",")});
      if(research)params.set("extended",String(el("extended").checked));
      const {jobs}=await json(api+"/jobs?"+params,{signal:ctrl.signal});
      total=jobs.length*trials;await upload();
      if(research){
        current="Measuring PBC3.1 byte budgets and warming PBC4";update();
        const fd=new FormData();fd.append("token",token);fd.append("codecs",selected.join(","));
        const prepared=await json(api+"/prepare",{method:"POST",body:fd,signal:ctrl.signal});s.targets=prepared.targets;
        const presets=[...researchCatalog.presets,...(el("extended").checked?researchCatalog.extended:[])];
        el("targets").textContent=presets.filter(p=>s.targets[p]).map(p=>p.replaceAll("_"," ")+": "+s.targets[p].toLocaleString()+" B").join(" · ")||"No PBC4 policy selected.";
      }
      for(let trial=1;trial<=trials;trial++){
        const order=jobs.slice();
        for(let i=order.length-1;i>0;i--){const k=Math.floor(Math.random()*(i+1));[order[i],order[k]]=[order[k],order[i]];}
        for(const [codec,variant] of order){
          if(session.paused){
            pausedAt=performance.now();
            while(session.paused&&!ctrl.signal.aborted)await new Promise(r=>setTimeout(r,200));
            pausedMs+=performance.now()-pausedAt;pausedAt=null;
          }
          if(ctrl.signal.aborted)throw new DOMException("Stopped","AbortError");
          current=labelFor(key,codec)+" "+variant+" · trial "+trial+"/"+trials;update();
          try{
            const measure=()=>{const fd=new FormData();fd.append("token",token);fd.append("codec",codec);fd.append("variant",variant);return fetch(api+"/point",{method:"POST",body:fd,signal:ctrl.signal});};
            let res=await measure();
            if(res.status===410){await upload();res=await measure();}
            if(!res.ok)throw Error(await res.text());
            const row=await res.json();row.trial=trial;s.rows.push(row);
          }catch(e){if(ctrl.signal.aborted)throw e;failures.push(current+": "+e.message);}
          done++;s.points=aggregate(s.rows);
          if(visible&&active===key)render(key);update();
        }
      }
      complete=failures.length===0;
      const elapsed=(performance.now()-started-pausedMs)/1000;
      el("status").textContent=(complete?"Finished":"Finished with errors")+" · "+s.rows.length+" measurements · "+clock(elapsed)+(failures.length?" · "+failures.length+" failed: "+failures.slice(0,3).join("; "):"");
      el("progress").classList.toggle("complete",complete);el("status").classList.toggle("complete",complete);
      progress(key,done,total,done+" / "+total);
    }catch(e){el("status").textContent=ctrl.signal.aborted?"Stopped; partial results retained.":e.message;}
    finally{
      clearInterval(timer);session.controller=null;session.paused=false;
      if(token)fetch("/api/benchmark/live_source/"+token,{method:"DELETE"}).catch(()=>{});
      el("start").disabled=!session.file;el("stop").disabled=true;el("pause").disabled=true;el("pause").textContent="Pause";el("trials").disabled=false;
      if(research){el("archive").disabled=false;el("load-archive").disabled=!el("archive").value;el("extended").disabled=false;}
      if(visible&&active===key)render(key);
    }
  }

  let compareCamera, compareSource, compareKey="live", compareArchive=false, compareGeneration=0;
  const compareSides={left:{},right:{}};
  function buildComparison(){
    const modal=document.createElement("div");modal.id="bm-image-compare";modal.className="viewer bm-image-compare";modal.hidden=true;
    modal.innerHTML='<button class="viewer-close" id="bm-image-close" aria-label="Close">×</button><h2 id="bm-image-title">Image comparison</h2><div id="bm-image-stage" class="viewer-stage bm-image-stage">'+["left","right"].map(side=>'<section class="bm-image-side"><div class="bm-image-select"><select id="bm-'+side+'-codec" aria-label="'+side+' codec"></select><select id="bm-'+side+'-variant" aria-label="'+side+' configuration"></select></div><div class="viewer-img-frame" id="bm-'+side+'-frame"><img draggable="false" alt="" hidden><span class="bm-image-loading">Loading…</span></div><p class="bm-image-stats" id="bm-'+side+'-stats"></p></section>').join("")+'</div><p class="bm-note">Scroll to zoom · drag to pan · views are synchronized</p>';
    document.body.append(modal);
    compareCamera=createViewerCamera($("bm-image-stage"));
    $("bm-image-close").onclick=closeImageCompare;
    modal.onclick=e=>{if(e.target===modal)closeImageCompare();};
    window.addEventListener("keydown",e=>{if(e.key==="Escape"&&!modal.hidden){e.stopImmediatePropagation();closeImageCompare();}},{capture:true});
    for(const side of ["left","right"]){
      const codec=$("bm-"+side+"-codec");
      codec.replaceChildren(...["Original",...CODECS].map(c=>{const o=new Option(LABELS[c]||c,c);if(EXPERIMENTAL.includes(c))o.disabled=!experimental[c]?.ready;return o;}));
      codec.onchange=()=>{fillVariants(side);loadComparisonSide(side);};
      $("bm-"+side+"-variant").onchange=()=>loadComparisonSide(side);
    }
  }
  function fillVariants(side,variant){
    const codec=$("bm-"+side+"-codec").value,select=$("bm-"+side+"-variant");
    let options=compareArchive&&codec!=="Original"?state.research.rows.filter(r=>r.codec===codec).map(r=>r.variant):researchPolicies[codec]?[...researchCatalog.presets,...researchCatalog.extended]:EXPERIMENTAL.includes(codec)?(experimentalVariants[codec]||[]).map(v=>v[0]):codec==="Original"?[""]:codec==="PBC3"?["compression","balanced","quality","high_quality"]:codec==="PNG"?["lossless"]:Array.from({length:codec==="JPEG"?95:96},(_,i)=>"q"+(i+(codec==="JPEG"?1:0)));
    select.replaceChildren(...options.map(v=>new Option(v.replaceAll("_"," "),v)));
    select.hidden=codec==="Original";
    select.value=options.includes(variant)?variant:codec==="PBC3"&&options.includes("quality")?"quality":options[0];
  }
  async function openImageCompare(key,codec,variant){
    const source=sessions[key]?.file;
    if(!source)return;
    closeFs();closeImageCompare();
    compareSource=source;compareKey=key;compareArchive=!!state[key].archived;
    $("bm-image-title").textContent=compareArchive?"Archive comparison · verified pixels, historical timings":"Image comparison";
    const modal=$("bm-image-compare");modal.hidden=false;
    const sourceImage=new Image(),url=URL.createObjectURL(compareSource);
    sourceImage.src=url;
    const gen=++compareGeneration;
    try{await sourceImage.decode();}catch(e){if(gen===compareGeneration)closeImageCompare();return;}finally{URL.revokeObjectURL(url);}
    if(gen!==compareGeneration)return;
    compareCamera.reset();
    const scale=Math.min(innerWidth*.43/sourceImage.naturalWidth,innerHeight*.63/sourceImage.naturalHeight);
    for(const side of ["left","right"]){
      const frame=$("bm-"+side+"-frame");
      frame.style.width=Math.max(1,sourceImage.naturalWidth*scale)+"px";frame.style.height=Math.max(1,sourceImage.naturalHeight*scale)+"px";
      const select=$("bm-"+side+"-codec");
      select.replaceChildren(...["Original",...codesFor(key).filter(c=>!compareArchive||state.research.rows.some(r=>r.codec===c))].map(c=>{const o=new Option(labelFor(key,c),c);if(EXPERIMENTAL.includes(c))o.disabled=!experimental[c]?.ready;return o;}));
      select.value=side==="left"?"Original":codec;
      fillVariants(side,side==="right"?variant:null);
      loadComparisonSide(side);
    }
  }
  async function loadComparisonSide(side){
    const state=compareSides[side],frame=$("bm-"+side+"-frame"),img=frame.querySelector("img"),loader=frame.querySelector("span");
    state.ctrl?.abort();if(state.url)URL.revokeObjectURL(state.url);state.url=null;state.meta=null;state.original=false;
    const ctrl=new AbortController();state.ctrl=ctrl;
    const codec=$("bm-"+side+"-codec").value,variant=$("bm-"+side+"-variant").value,source=compareSource;
    img.hidden=true;img.removeAttribute("src");loader.hidden=false;loader.textContent="Loading…";renderComparisonStats();
    try{
      let blob=source,meta=null;
      if(codec!=="Original"){
        const fd=new FormData();fd.append("codec",codec);fd.append("variant",variant);
        if(compareArchive)fd.append("name",source.name);else fd.append("image",source);
        const res=await fetch(liveApi(compareKey)+(compareArchive?"/archive/reconstruct":"/reconstruct"),{method:"POST",body:fd,signal:ctrl.signal});
        if(!res.ok)throw Error(await res.text());
        const parts=await res.formData();meta=JSON.parse(parts.get("metadata"));blob=parts.get("preview");
      }
      if(ctrl.signal.aborted)return;
      const url=URL.createObjectURL(blob);state.url=url;img.src=url;
      await img.decode();if(ctrl.signal.aborted)return;
      img.hidden=false;loader.hidden=true;
      state.meta=meta;state.original=codec==="Original";renderComparisonStats();
    }catch(e){if(!ctrl.signal.aborted){loader.textContent="Could not load reconstruction: "+e.message;console.error(e);}}
  }
  function renderComparisonStats(){
    for(const side of ["left","right"]){
      const state=compareSides[side],other=compareSides[side==="left"?"right":"left"],el=$("bm-"+side+"-stats");
      el.replaceChildren();
      if(state.original){el.textContent="Original";continue;}
      if(!state.meta)continue;
      for(const [key,format] of [["bpp",v=>number(v,5)+" bpp"],["mse",v=>"MSE "+number(v,2)],["psnr",v=>number(v,2)+" dB"],["encode_seconds",v=>"Encode "+fmtTime(v)],["decode_seconds",v=>"Decode "+fmtTime(v)]]){
        if(el.childNodes.length)el.append(" · ");
        const span=document.createElement("span"),a=state.meta[key],b=other.meta?.[key];
        span.textContent=format(a);
        if(Number.isFinite(a)&&Number.isFinite(b)&&a!==b)span.className=(key==="psnr"?a>b:a<b)?"bm-metric-better":"bm-metric-worse";
        el.append(span);
      }
    }
  }
  function closeImageCompare(){
    ++compareGeneration;
    const modal=$("bm-image-compare");if(!modal)return;
    modal.hidden=true;compareCamera?.reset();
    for(const side of ["left","right"]){const s=compareSides[side];s.ctrl?.abort();if(s.url)URL.revokeObjectURL(s.url);s.url=null;s.meta=null;s.original=false;const img=$("bm-"+side+"-frame").querySelector("img");img.hidden=true;img.removeAttribute("src");}
    compareSource=null;
  }
  function plot(key,def,el){
    const s=state[key],points=s.points.filter(p=>s.show.has(p.codec));
    if(!window.Plotly){el.textContent="Plot library unavailable. Measured points are listed below.";return;}
    const axis=(name,log)=>({title:{text:name,font:{size:12}},type:log?"log":"linear",gridcolor:"rgba(255,255,255,.07)",zeroline:false,automargin:true});
    const layout={paper_bgcolor:"transparent",plot_bgcolor:"transparent",font:{color:"#b5b5bc",size:12},margin:{l:65,r:18,t:18,b:56},legend:{orientation:"h",y:1.04,x:0},hoverlabel:{bgcolor:"#202024"},uirevision:key+"-"+def.id+"-"+s.metric+"-"+s.logRate+"-"+s.logTime};
    const opts={responsive:true,displaylogo:false,displayModeBar:false};
    if(!points.length){Plotly.react(el,[],{...layout,xaxis:{visible:false},yaxis:{visible:false},annotations:[{text:"No measured results",xref:"paper",yref:"paper",x:.5,y:.5,showarrow:false,font:{color:"#82828a"}}]},opts);return;}
    if(def.bar){
      const codes=codesFor(key).filter(c=>points.some(p=>p.codec===c));
      const vals=codes.map(c=>mean(points.filter(p=>p.codec===c).map(p=>p[def.bar])));
      const trace={type:"bar",x:codes.map(c=>labelFor(key,c)),y:vals,marker:{color:codes.map(c=>COLORS[c])},text:vals.map(fmtTime),textposition:"outside",cliponaxis:false,hovertemplate:"%{x}: %{y:.4f}s<extra></extra>"};
      Plotly.react(el,[trace],{...layout,showlegend:false,margin:{l:65,r:18,t:32,b:50},xaxis:{tickangle:-20,gridcolor:"rgba(255,255,255,.04)",automargin:true},yaxis:axis("seconds",s.logTime),bargap:.35},opts);
    }else{
      const traces=codesFor(key).filter(c=>points.some(p=>p.codec===c)).map(c=>{
        let pts=points.filter(p=>p.codec===c&&Number.isFinite(p[def.x])&&Number.isFinite(p[s.metric])).sort((a,b)=>a[def.x]-b[def.x]);
        if(key==="research"&&def.x==="bpp"){
          let best=s.metric==="psnr"?-Infinity:Infinity;
          pts=pts.filter(p=>{const value=p[s.metric],win=s.metric==="psnr"?value>best:value<best;if(win)best=value;return win;});
        }
        return {type:"scatter",mode:"lines+markers",name:labelFor(key,c),customdata:pts.map(p=>[p.codec,p.variant]),x:pts.map(p=>p[def.x]),y:pts.map(p=>p[s.metric]),line:{color:COLORS[c],width:2},marker:{color:COLORS[c],size:7},text:pts.map(p=>esc(labelFor(key,c)+" · "+p.variant)+"<br>PSNR "+number(p.psnr,2)+" dB · MSE "+number(p.mse,2)+"<br>"+number(p.bpp,5)+" bpp<br>Encode "+fmtTime(p.encode_seconds)+" · decode "+fmtTime(p.decode_seconds)+(Number.isFinite(p.target_bytes)?"<br>Target "+number(p.target_bytes,0)+" B":"")+(p.timing_scope?"<br>"+esc(p.timing_scope):"")+(key==="database"?"<br>"+p.images+" images":"")),hovertemplate:"%{text}<extra></extra>"};
      });
      const bitrate=def.x==="bpp",title=bitrate?"bits / pixel":def.x==="encode_seconds"?"encode seconds":"decode seconds";
      Plotly.react(el,traces,{...layout,xaxis:axis(title,bitrate?s.logRate:s.logTime),yaxis:axis(s.metric==="psnr"?"PSNR (dB)":"MSE",false)},opts).then(()=>{
        el.removeAllListeners?.("plotly_click");
        if(key!=="database")el.on("plotly_click",e=>{const data=e.points[0]?.customdata;if(data)openImageCompare(key,...data);});
      });
    }
  }
  function render(key){
    const p=root(key),s=state[key],points=s.points.filter(row=>s.show.has(row.codec));
    $(p+"-count").textContent=points.length+" operating points · "+s.rows.length+" measurements";
    if(key==="research")$("research-export").disabled=!s.rows.length;
    for(const def of charts)plot(key,def,$(p+"-plot-"+def.id));
    const ordered=points.slice().sort((a,b)=>codesFor(key).indexOf(a.codec)-codesFor(key).indexOf(b.codec)||a.bpp-b.bpp);
    $(p+"-table").innerHTML='<table class="bm-table"><thead><tr><th>Codec</th><th>Preset / q</th><th>Images</th><th>bpp</th><th>MSE</th><th>PSNR</th><th>Encode (s)</th><th>Decode (s)</th>'+(key==="research"?'<th>Target bytes</th><th>Timing provenance</th>':'')+'</tr></thead><tbody>'+ordered.map(r=>'<tr><td style="color:'+COLORS[r.codec]+'">'+labelFor(key,r.codec)+'</td><td>'+esc(r.variant)+'</td><td>'+r.images+'</td><td>'+number(r.bpp,5)+'</td><td>'+number(r.mse,2)+'</td><td>'+number(r.psnr,2)+'</td><td>'+number(r.encode_seconds,4)+'</td><td>'+number(r.decode_seconds,4)+'</td>'+(key==="research"?'<td>'+number(r.target_bytes,0)+'</td><td>'+esc(r.timing_scope||"Fresh serial trial")+'</td>':'')+'</tr>').join("")+'</tbody></table>';
    if(fs&&fs.key===key)plot(key,charts.find(c=>c.id===fs.id),$("bm-fs-plot"));
  }
  function openFs(key,id){
    fs={key,id};$("bm-fullscreen").hidden=false;
    const def=charts.find(c=>c.id===id);$("bm-fs-title").textContent=def.title;
    plot(key,def,$("bm-fs-plot"));
    requestAnimationFrame(()=>window.Plotly?.Plots.resize($("bm-fs-plot")));
  }
  function closeFs(){if(!fs)return;fs=null;$("bm-fullscreen").hidden=true;if(window.Plotly)Plotly.purge($("bm-fs-plot"));}
  return {show,hide};
})();
