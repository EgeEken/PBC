"use strict";

window.BenchmarkPage = (() => {
  const $ = id => document.getElementById(id);
  const CODECS = ["PBC3","JPEG","JPEG2000","WEBP","JXL","AVIF","PNG","PULSE","JPEG_AI","VVC"];
  const EXPERIMENTAL=["PULSE","JPEG_AI","VVC"];
  let experimental={}, experimentalVariants={};
  const COLORS = {PBC3:"#ff3b41",JPEG:"#7d8cff",JPEG2000:"#4fa3ff",WEBP:"#54c0ff",JXL:"#c084fc",AVIF:"#34d39a",PNG:"#ef19ef",PULSE:"#f4aa45",JPEG_AI:"#ed729f",VVC:"#51c7ba"};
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
    live:{points:[],rows:[],show:new Set(CODECS),metric:"psnr",logRate:true,logTime:false}
  };
  let built=false,active="database",visible=false,poll=null,wasRunning=false,requestId=0,liveController=null,fs=null;
  let liveRenderTimer=null, livePreviewUrl=null;
  const esc = s => String(s ?? "").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
  const number = (v,n=3) => Number.isFinite(v) ? v.toFixed(n) : "—";
  const fmtTime = v => number(v, v<.01?4:3)+"s";
  const root = key => key==="database"?"db":"live";
  async function json(url, options) {
    const res=await fetch(url,options);
    if(!res.ok)throw Error(await res.text());
    return res.json();
  }
  function codecChecks(prefix) {
    return CODECS.map(c=>'<label class="bm-codec" style="--codec:'+COLORS[c]+'"><input type="checkbox" value="'+c+'" '+((prefix==="db-run"||prefix==="live-run")&&EXPERIMENTAL.includes(c)?"disabled":"checked")+'><span>'+LABELS[c]+'</span></label>').join("");
  }
  function chartMarkup(prefix) {
    return '<div class="bm-chart-grid">'+charts.map(c=>
      '<section class="bm-chart'+(c.wide?' bm-wide':'')+'"><div class="bm-chart-head"><h3>'+c.title+'</h3><button class="bm-expand" data-chart="'+c.id+'" title="Fullscreen">⤢</button></div><div class="bm-plot" id="'+prefix+'-plot-'+c.id+'"></div></section>'
    ).join("")+'</div>';
  }
  function filters(prefix) {
    return '<div class="bm-filters"><div class="bm-codecs" id="'+prefix+'-filters">'+codecChecks(prefix)+'</div><div class="bm-controls"><div class="seg" id="'+prefix+'-metric"><button class="seg-btn active" data-metric="psnr">PSNR</button><button class="seg-btn" data-metric="mse">MSE</button></div><label class="bm-check"><input id="'+prefix+'-lograte" type="checkbox" checked> Log bitrate</label><label class="bm-check"><input id="'+prefix+'-logtime" type="checkbox"> Log time</label></div></div>';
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
    $("view-live").innerHTML=
      '<div class="bm-intro"><div><p class="eyebrow">PBC · Benchmarks</p><h1>Live benchmark</h1><p>Generate rate–distortion and latency curves on your own image.</p></div></div>'+
      '<section class="bm-panel bm-live-input"><div class="bm-drop" id="live-drop"><input type="file" id="live-file" accept="image/*" hidden><img id="live-preview" hidden alt="Selected image"><div id="live-empty"><span class="bm-upload-icon">↥</span><strong>Drop an image, or <span>browse</span></strong><small>Up to 32 MP · 64 MiB</small></div></div><div class="bm-live-actions"><p id="live-name" class="bm-sub">No image selected</p><div class="bm-codecs" id="live-run-codecs">'+codecChecks("live-run")+'</div><p id="experimental-status" class="bm-note"></p><label class="bm-field bm-live-trials">Trials per configuration<select id="live-trials"><option>1</option><option>2</option><option selected>3</option><option>5</option></select></label><button class="primary-btn bm-primary" id="live-start" disabled>Run benchmark →</button><button class="bm-btn" id="live-pause" disabled>Pause</button><button class="bm-btn" id="live-stop" disabled>Stop</button></div>'+
      '<div class="bm-progress" id="live-progress" hidden><div class="bm-progress-track"><i></i></div><p id="live-progress-text"></p></div><p class="bm-status" id="live-status" role="status"></p></section>'+
      '<section class="bm-results"><div class="bm-panel-heading"><h2>Live results</h2><span class="bm-sub" id="live-count"></span></div>'+filters("live")+chartMarkup("live")+'<p class="bm-note">Experimental codecs are opt-in; max 13 MP. Their timing scopes differ from in-process codecs; see the codec tooltip. All quality metrics use source-resolution RGB reconstruction. PNG is a lossless reference. Encode timings include PBC reconstruction but exclude metric calculation, transport and quality-setting search.</p><details class="bm-details"><summary>Measured points</summary><div id="live-table" class="bm-table-wrap"></div></details></section>';
    const fullscreen=document.createElement("div");
    fullscreen.id="bm-fullscreen";fullscreen.hidden=true;
    fullscreen.innerHTML='<div class="bm-fs-panel"><div class="bm-panel-heading"><h2 id="bm-fs-title"></h2><button class="bm-btn" id="bm-fs-close">Close ×</button></div><div id="bm-fs-plot"></div></div>';
    document.body.append(fullscreen);
    $("bm-fs-close").onclick=closeFs;
    fullscreen.onclick=e=>{if(e.target===fullscreen)closeFs();};
    window.addEventListener("keydown",e=>{if(e.key==="Escape"&&fs)closeFs();});
    document.querySelectorAll("[data-bench-tab]").forEach(b=>b.onclick=()=>show(b.dataset.benchTab));
    for(const key of ["database","live"]){
      const p=root(key),s=state[key];
      $(p+"-filters").onchange=e=>{const c=e.target.value;if(e.target.checked)s.show.add(c);else s.show.delete(c);render(key);};
      $(p+"-metric").onclick=e=>{const m=e.target.dataset.metric;if(!m)return;s.metric=m;$(p+"-metric").querySelectorAll("button").forEach(b=>b.classList.toggle("active",b.dataset.metric===m));render(key);};
      $(p+"-lograte").onchange=e=>{s.logRate=e.target.checked;render(key);};
      $(p+"-logtime").onchange=e=>{s.logTime=e.target.checked;render(key);};
      const container=$(key==="database"?"view-benchmark":"view-live");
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
    const drop=$("live-drop"),file=$("live-file");
    drop.onclick=()=>{if(!liveController)file.click();};
    file.onclick=e=>e.stopPropagation();
    file.onchange=()=>selectFile(file.files[0]);
    drop.ondragover=e=>{e.preventDefault();drop.classList.add("drag");};
    drop.ondragleave=()=>drop.classList.remove("drag");
    drop.ondrop=e=>{e.preventDefault();drop.classList.remove("drag");if(!liveController)selectFile(e.dataTransfer.files[0]);};
    $("live-start").onclick=startLive;
    $("live-stop").onclick=()=>liveController?.abort();
    $("live-pause").onclick=()=>{
      if(!liveController)return;
      livePaused=!livePaused;
      $("live-pause").textContent=livePaused?"Continue":"Pause";
    };
    buildComparison();
    loadExperimental();
  }
  async function loadExperimental(){
    try{
      const data=await json("/api/benchmark/experimental");
      experimental=data.codecs;experimentalVariants=data.variants;
      for(const id of ["db-run-codecs","live-run-codecs"]){
        for(const input of $(id).querySelectorAll("input"))if(EXPERIMENTAL.includes(input.value)){
          const info=experimental[input.value];
          input.disabled=!info?.ready;
          input.parentElement.title=info?.ready?"Experimental · "+data.profiles[input.value]:info?.reason||"Unavailable";
        }
      }
      for(const side of ["left","right"]){
        const select=$("bm-"+side+"-codec");
        for(const option of select.options)if(EXPERIMENTAL.includes(option.value))option.disabled=!experimental[option.value]?.ready;
      }
      $("experimental-status").textContent=EXPERIMENTAL.map(c=>LABELS[c]+": "+(experimental[c]?.ready?(c==="PULSE"?"ready ("+experimental[c].backend+")":"ready"):"unavailable")).join(" · ")+" · Experimental, opt-in";
    }catch(e){$("experimental-status").textContent="Experimental codec status unavailable";console.warn("Experimental codec availability",e);}
  }
  async function show(key="database") {
    build();visible=true;active=key;
    document.querySelectorAll("[data-bench-tab]").forEach(b=>b.classList.toggle("active",b.dataset.benchTab===key));
    $("view-benchmark").hidden=key!=="database";$("view-live").hidden=key!=="live";
    closeFs();
    await loadPlotly();
    if(!visible||active!==key)return;
    if(key==="database"){
      refreshResults();refreshStatus();loadDataset();
      if(!poll)poll=setInterval(refreshStatus,2500);
    }else{
      clearInterval(poll);poll=null;
      render("live");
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
  const metrics=["encode_seconds","decode_seconds","bpp","mse","psnr"];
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
  let selectedFile=null, livePaused=false, selectionId=0;
  async function loadDatasetImage(name){
    if(liveController){toast("Stop the current live benchmark first.");return;}
    const seq=++selectionId;
    await show("live");
    if(seq!==selectionId)return;
    $("live-start").disabled=true;
    $("live-status").textContent="Loading "+name+"…";
    try{
      const [res,data]=await Promise.all([fetch("/api/benchmark/source/"+encodeURIComponent(name)),json("/api/benchmark/results?"+new URLSearchParams({run_id:"complete",image:name}))]);
      if(!res.ok)throw Error("Could not load source image");
      const blob=await res.blob();
      if(seq!==selectionId)return;
      selectFile(new File([blob],name,{type:blob.type}));
      state.live.rows=data.rows||[];state.live.points=aggregate(state.live.rows);
      $("live-status").textContent=state.live.rows.length?"Loaded "+state.live.rows.length+" measurements from "+data.selected_run:"No complete database benchmark yet. Run to measure this image.";
      render("live");
    }catch(e){if(seq===selectionId)$("live-status").textContent=e.message;}
  }
  function selectFile(file){
    if(!file)return;
    if(file.size>64*1024*1024){$("live-status").textContent="File exceeds 64 MiB.";return;}
    ++selectionId;
    selectedFile=file;
    state.live.rows=[];state.live.points=[];
    $("live-progress").hidden=true;
    $("live-progress").classList.remove("complete");$("live-status").classList.remove("complete");
    if(visible&&active==="live")render("live");
    if(livePreviewUrl)URL.revokeObjectURL(livePreviewUrl);
    livePreviewUrl=URL.createObjectURL(file);
    $("live-preview").src=livePreviewUrl;$("live-preview").hidden=false;$("live-empty").hidden=true;
    $("live-name").textContent=file.name+" · "+number(file.size/1024/1024,2)+" MiB";
    $("live-start").disabled=false;$("live-status").textContent="";
  }
  async function startLive(){
    if(!selectedFile||liveController)return;
    const ctrl=new AbortController();liveController=ctrl;livePaused=false;
    const source=selectedFile, trials=+$("live-trials").value;
    $("live-start").disabled=true;$("live-stop").disabled=false;$("live-pause").disabled=false;$("live-pause").textContent="Pause";$("live-trials").disabled=true;
    $("live-progress").classList.remove("complete");$("live-status").classList.remove("complete");
    state.live.rows=[];state.live.points=[];render("live");
    let total=0,done=0,failures=[],token=null,complete=false,pausedAt=null,pausedMs=0,current="Preparing image";
    const started=performance.now();
    const update=()=>{
      const elapsed=(performance.now()-started-pausedMs-(pausedAt===null?0:performance.now()-pausedAt))/1000;
      progress("live",done,total,done+" / "+(total||"…")+" · "+current);
      $("live-status").textContent=(livePaused?(pausedAt===null?"Pausing after current measurement":"Benchmark paused"):"Benchmark running")+" · "+elapsedLabel(elapsed,done?elapsed*total/done:NaN);
    };
    const timer=setInterval(update,500);update();
    async function upload(){
      const fd=new FormData();fd.append("image",source);
      const r=await json("/api/benchmark/live_source",{method:"POST",body:fd,signal:ctrl.signal});
      token=r.token;$("live-name").textContent=source.name+" · "+r.width+" × "+r.height;
    }
    try{
      const selected=[...$("live-run-codecs").querySelectorAll("input:checked")].map(x=>x.value);
      if(!selected.length)throw Error("Select at least one codec");
      const {jobs}=await json("/api/benchmark/jobs?"+new URLSearchParams({codecs:selected.join(",")}),{signal:ctrl.signal});
      total=jobs.length*trials;await upload();
      for(let trial=1;trial<=trials;trial++){
        const order=jobs.slice();
        for(let i=order.length-1;i>0;i--){const k=Math.floor(Math.random()*(i+1));[order[i],order[k]]=[order[k],order[i]];}
        for(const [codec,variant] of order){
          if(livePaused){
            pausedAt=performance.now();
            while(livePaused&&!ctrl.signal.aborted)await new Promise(r=>setTimeout(r,200));
            pausedMs+=performance.now()-pausedAt;pausedAt=null;
          }
          if(ctrl.signal.aborted)throw new DOMException("Stopped","AbortError");
          current=LABELS[codec]+" "+variant+" · trial "+trial+"/"+trials;update();
          try{
            const measure=()=>{const fd=new FormData();fd.append("token",token);fd.append("codec",codec);fd.append("variant",variant);return fetch("/api/benchmark/point",{method:"POST",body:fd,signal:ctrl.signal});};
            let res=await measure();
            if(res.status===410){await upload();res=await measure();}
            if(!res.ok)throw Error(await res.text());
            const row=await res.json();row.trial=trial;state.live.rows.push(row);
          }catch(e){if(ctrl.signal.aborted)throw e;failures.push(current+": "+e.message);}
          done++;state.live.points=aggregate(state.live.rows);
          if(visible&&active==="live")render("live");update();
        }
      }
      complete=failures.length===0;
      const elapsed=(performance.now()-started-pausedMs)/1000;
      $("live-status").textContent=(complete?"Finished":"Finished with errors")+" · "+state.live.rows.length+" measurements · "+clock(elapsed)+(failures.length?" · "+failures.length+" failed: "+failures.slice(0,3).join("; "):"");
      $("live-progress").classList.toggle("complete",complete);$("live-status").classList.toggle("complete",complete);
      progress("live",done,total,done+" / "+total);
    }catch(e){$("live-status").textContent=ctrl.signal.aborted?"Stopped; partial results retained.":e.message;}
    finally{
      clearInterval(timer);liveController=null;livePaused=false;
      if(token)fetch("/api/benchmark/live_source/"+token,{method:"DELETE"}).catch(()=>{});
      $("live-start").disabled=!selectedFile;$("live-stop").disabled=true;$("live-pause").disabled=true;$("live-pause").textContent="Pause";$("live-trials").disabled=false;
      if(visible&&active==="live")render("live");
    }
  }

  let compareCamera, compareSource, compareGeneration=0;
  const compareSides={left:{},right:{}};
  function buildComparison(){
    const modal=document.createElement("div");modal.id="bm-image-compare";modal.className="viewer bm-image-compare";modal.hidden=true;
    modal.innerHTML='<button class="viewer-close" id="bm-image-close" aria-label="Close">×</button><h2>Image comparison</h2><div id="bm-image-stage" class="viewer-stage bm-image-stage">'+["left","right"].map(side=>'<section class="bm-image-side"><div class="bm-image-select"><select id="bm-'+side+'-codec" aria-label="'+side+' codec"></select><select id="bm-'+side+'-variant" aria-label="'+side+' configuration"></select></div><div class="viewer-img-frame" id="bm-'+side+'-frame"><img draggable="false" alt="" hidden><span class="bm-image-loading">Loading…</span></div><p class="bm-image-stats" id="bm-'+side+'-stats"></p></section>').join("")+'</div><p class="bm-note">Scroll to zoom · drag to pan · views are synchronized</p>';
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
    let options=EXPERIMENTAL.includes(codec)?(experimentalVariants[codec]||[]).map(v=>v[0]):codec==="Original"?[""]:codec==="PBC3"?["compression","balanced","quality","high_quality"]:codec==="PNG"?["lossless"]:Array.from({length:codec==="JPEG"?95:96},(_,i)=>"q"+(i+(codec==="JPEG"?1:0)));
    select.replaceChildren(...options.map(v=>new Option(v.replaceAll("_"," "),v)));
    select.hidden=codec==="Original";
    select.value=options.includes(variant)?variant:codec==="PBC3"?"quality":options[0];
  }
  async function openImageCompare(codec,variant){
    if(!selectedFile)return;
    closeFs();closeImageCompare();
    compareSource=selectedFile;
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
      $("bm-"+side+"-codec").value=side==="left"?"Original":codec;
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
        const fd=new FormData();fd.append("image",source);fd.append("codec",codec);fd.append("variant",variant);
        const res=await fetch("/api/benchmark/reconstruct",{method:"POST",body:fd,signal:ctrl.signal});
        if(!res.ok)throw Error(await res.text());
        const parts=await res.formData();meta=JSON.parse(parts.get("metadata"));blob=parts.get("preview");
      }
      if(ctrl.signal.aborted)return;
      const url=URL.createObjectURL(blob);state.url=url;img.src=url;
      await img.decode();if(ctrl.signal.aborted)return;
      img.hidden=false;loader.hidden=true;
      state.meta=meta;state.original=codec==="Original";renderComparisonStats();
    }catch(e){if(!ctrl.signal.aborted){loader.textContent="Could not load reconstruction";console.error(e);}}
  }
  function renderComparisonStats(){
    for(const side of ["left","right"]){
      const state=compareSides[side],other=compareSides[side==="left"?"right":"left"],el=$("bm-"+side+"-stats");
      el.replaceChildren();
      if(state.original){el.textContent="Original";continue;}
      if(!state.meta)continue;
      for(const [key,format] of [["bpp",v=>number(v,5)+" bpp"],["mse",v=>"MSE "+number(v,2)],["encode_seconds",v=>"Encode "+fmtTime(v)],["decode_seconds",v=>"Decode "+fmtTime(v)]]){
        if(el.childNodes.length)el.append(" · ");
        const span=document.createElement("span"),a=state.meta[key],b=other.meta?.[key];
        span.textContent=format(a);
        if(Number.isFinite(a)&&Number.isFinite(b)&&a!==b)span.className=a<b?"bm-metric-better":"bm-metric-worse";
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
      const codes=CODECS.filter(c=>points.some(p=>p.codec===c));
      const vals=codes.map(c=>mean(points.filter(p=>p.codec===c).map(p=>p[def.bar])));
      const trace={type:"bar",x:codes.map(c=>LABELS[c]),y:vals,marker:{color:codes.map(c=>COLORS[c])},text:vals.map(fmtTime),textposition:"outside",cliponaxis:false,hovertemplate:"%{x}: %{y:.4f}s<extra></extra>"};
      Plotly.react(el,[trace],{...layout,showlegend:false,margin:{l:65,r:18,t:32,b:50},xaxis:{tickangle:-20,gridcolor:"rgba(255,255,255,.04)",automargin:true},yaxis:axis("seconds",s.logTime),bargap:.35},opts);
    }else{
      const traces=CODECS.filter(c=>points.some(p=>p.codec===c)).map(c=>{
        const pts=points.filter(p=>p.codec===c&&Number.isFinite(p[def.x])&&Number.isFinite(p[s.metric])).sort((a,b)=>a[def.x]-b[def.x]);
        return {type:"scatter",mode:"lines+markers",name:LABELS[c],customdata:pts.map(p=>[p.codec,p.variant]),x:pts.map(p=>p[def.x]),y:pts.map(p=>p[s.metric]),line:{color:COLORS[c],width:2},marker:{color:COLORS[c],size:7},text:pts.map(p=>esc(LABELS[c]+" · "+p.variant)+"<br>PSNR "+number(p.psnr,2)+" dB · MSE "+number(p.mse,2)+"<br>"+number(p.bpp,5)+" bpp<br>Encode "+fmtTime(p.encode_seconds)+" · decode "+fmtTime(p.decode_seconds)+(key==="database"?"<br>"+p.images+" images":"")),hovertemplate:"%{text}<extra></extra>"};
      });
      const bitrate=def.x==="bpp",title=bitrate?"bits / pixel":def.x==="encode_seconds"?"encode seconds":"decode seconds";
      Plotly.react(el,traces,{...layout,xaxis:axis(title,bitrate?s.logRate:s.logTime),yaxis:axis(s.metric==="psnr"?"PSNR (dB)":"MSE",false)},opts).then(()=>{
        el.removeAllListeners?.("plotly_click");
        if(key==="live")el.on("plotly_click",e=>{const data=e.points[0]?.customdata;if(data)openImageCompare(...data);});
      });
    }
  }
  function render(key){
    const p=root(key),s=state[key],points=s.points.filter(row=>s.show.has(row.codec));
    $(p+"-count").textContent=points.length+" operating points · "+s.rows.length+" measurements";
    for(const def of charts)plot(key,def,$(p+"-plot-"+def.id));
    const ordered=points.slice().sort((a,b)=>CODECS.indexOf(a.codec)-CODECS.indexOf(b.codec)||a.bpp-b.bpp);
    $(p+"-table").innerHTML='<table class="bm-table"><thead><tr><th>Codec</th><th>Preset / q</th><th>Images</th><th>bpp</th><th>MSE</th><th>PSNR</th><th>Encode (s)</th><th>Decode (s)</th></tr></thead><tbody>'+ordered.map(r=>'<tr><td style="color:'+COLORS[r.codec]+'">'+LABELS[r.codec]+'</td><td>'+esc(r.variant)+'</td><td>'+r.images+'</td><td>'+number(r.bpp,5)+'</td><td>'+number(r.mse,2)+'</td><td>'+number(r.psnr,2)+'</td><td>'+number(r.encode_seconds,4)+'</td><td>'+number(r.decode_seconds,4)+'</td></tr>').join("")+'</tbody></table>';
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
