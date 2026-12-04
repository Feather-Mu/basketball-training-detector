"use strict";
(() => {
  let image = null, points = [], lines = [], candidates = [], preview = null;
  let sourceInput = "", applied = false, dragging = -1, displayedJob = null;
  const canvas = $("court-canvas"), ctx = canvas.getContext("2d"), dialog = $("court-dialog");
  const names = ["① 底线左角", "② 底线右角", "③ 远端右角", "④ 远端左角"];
  const notify = () => { $("court-calibration-status").textContent = applied ? "已确认标定 · 固定机位可用于整段视频" : "尚未确认标定，请打开标定窗口。"; };
  function invalidate() { applied = false; notify(); }
  function error(message) { $("court-dialog-error").textContent=message; $("court-dialog-error").hidden=false; }
  function draw() {
    ctx.clearRect(0,0,canvas.width,canvas.height);
    if (image) ctx.drawImage(image,0,0,canvas.width,canvas.height);
    ctx.lineWidth=2; ctx.strokeStyle="#ffcf55"; ctx.globalAlpha=.65;
    for(const [x1,y1,x2,y2] of lines){ctx.beginPath();ctx.moveTo(x1*canvas.width,y1*canvas.height);ctx.lineTo(x2*canvas.width,y2*canvas.height);ctx.stroke();}
    ctx.globalAlpha=1; ctx.strokeStyle="#56e6bf"; ctx.fillStyle="#38c99d24"; ctx.lineWidth=3;
    if(points.length){ctx.beginPath();points.forEach(([x,y],i)=>i?ctx.lineTo(x*canvas.width,y*canvas.height):ctx.moveTo(x*canvas.width,y*canvas.height));if(points.length===4){ctx.closePath();ctx.fill();}ctx.stroke();}
    points.forEach(([x,y],i)=>{ctx.beginPath();ctx.arc(x*canvas.width,y*canvas.height,11,0,2*Math.PI);ctx.fillStyle="#087d69";ctx.fill();ctx.strokeStyle="#fff";ctx.stroke();ctx.fillStyle="#fff";ctx.font="bold 16px sans-serif";ctx.textAlign="center";ctx.fillText(i+1,x*canvas.width,y*canvas.height+6);});
    $("court-point-hint").textContent=points.length<4?`请点击 ${names[points.length]} · 已标 ${points.length}/4 点` : "四点已齐，可拖动调整；确认底线方向后点击“确认并使用标定”。";
  }
  function guide() {
    const g=$("court-guide").getContext("2d"), key=$("court-reference").value==="key";
    g.fillStyle="#e7f0eb";g.fillRect(0,0,300,310);g.strokeStyle="#577666";g.lineWidth=2;
    g.strokeRect(35,40,230,230);g.strokeRect(112,40,76,95);g.beginPath();g.arc(150,135,29,0,2*Math.PI);g.stroke();
    g.beginPath();g.arc(150,70,103,.02,Math.PI-.02);g.stroke();
    g.fillStyle="#285441";g.font="15px sans-serif";g.textAlign="center";g.fillText("底线 / 篮筐一端",150,22);g.fillText("中线方向",150,299);
    const corners=key?[[112,40],[188,40],[188,135],[112,135]]:[[35,40],[265,40],[265,270],[35,270]];
    corners.forEach(([x,y],i)=>{g.beginPath();g.arc(x,y,12,0,2*Math.PI);g.fillStyle="#087d69";g.fill();g.fillStyle="#fff";g.fillText(i+1,x,y+5);});
  }
  function normalized(event) {
    const r=canvas.getBoundingClientRect();
    return [Math.max(0,Math.min(1,(event.clientX-r.left)/r.width)),Math.max(0,Math.min(1,(event.clientY-r.top)/r.height))];
  }
  canvas.addEventListener("pointerdown",event=>{
    if(!image)return;
    const point=normalized(event), distances=points.map(p=>Math.hypot(p[0]-point[0],p[1]-point[1]));
    const nearest=distances.length?distances.indexOf(Math.min(...distances)):-1;
    if(nearest>=0&&distances[nearest]<.04)dragging=nearest;
    else if(points.length<4){points.push(point);dragging=points.length-1;}
    else return;
    canvas.setPointerCapture(event.pointerId);invalidate();draw();
  });
  canvas.addEventListener("pointermove",event=>{if(dragging>=0){points[dragging]=normalized(event);invalidate();draw();}});
  canvas.addEventListener("pointerup",()=>{dragging=-1;});
  canvas.addEventListener("pointercancel",()=>{dragging=-1;});
  function currentConfig() {
    if(!preview||sourceInput!==$("source").value.trim())throw new Error("视频已变化，请重新加载标定帧。");
    if(points.length!==4)throw new Error("请先标记四个对应的地面交点。");
    const turns=points.map((a,i)=>{const b=points[(i+1)%4],c=points[(i+2)%4];return(b[0]-a[0])*(c[1]-b[1])-(b[1]-a[1])*(c[0]-b[0]);});
    if(!turns.every(t=>t>1e-6)&&!turns.every(t=>t< -1e-6))throw new Error("标定点交叉、重合或近似共线，请按四角顺序重选。");
    const area=Math.abs(points.reduce((sum,p,i)=>sum+p[0]*points[(i+1)%4][1]-p[1]*points[(i+1)%4][0],0))/2;
    if(area<.001)throw new Error("标定区域过小，请选择分布更开的四个地面交点。");
    const width=Number($("court-width").value),length=Number($("court-length").value),trail=Number($("court-trail").value);
    if(!Number.isFinite(width)||width<5||width>30||!Number.isFinite(length)||length<6||length>35||!Number.isFinite(trail)||trail<0||trail>30)throw new Error("请检查球场尺寸和轨迹长度。");
    return {source:preview.source,image_points:points.map(p=>p.slice()),width,length,reference:$("court-reference").value,trail_seconds:trail};
  }
  async function load(detect=false) {
    $("court-dialog-error").hidden=true;
    const source=$("source").value.trim();
    if(!source){error("请先选择或上传视频。");return;}
    $("court-load").disabled=$("court-detect").disabled=true;
    $("court-detection-message").textContent=detect?"正在检测可见标线与候选边界…":"正在读取视频帧…";
    try{
      const data=await api("/api/court/preview",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({source,seconds:Number($("court-seconds").value),detect})});
      if(source!==$("source").value.trim())throw new Error("视频选择已改变，请重新加载。");
      if(sourceInput!==source){points=[];invalidate();}
      sourceInput=source;preview=data;lines=data.lines;candidates=data.candidates;
      image=await new Promise((resolve,reject)=>{const i=new Image();i.onload=()=>resolve(i);i.onerror=()=>reject(new Error("预览图加载失败"));i.src=data.image;});
      canvas.width=image.naturalWidth;canvas.height=image.naturalHeight;
      $("court-detection-message").textContent=data.message||"自动找线结果仅作参考，需核对篮球场边界。";
      $("court-candidates-field").hidden=!candidates.length;
      $("court-candidates").replaceChildren(...candidates.map((item,index)=>{const option=document.createElement("option");option.value=index;option.textContent=`候选 ${index+1} · 评分 ${item.score}`;return option;}));
      if(detect&&candidates.length){points=candidates[0].points.map(p=>p.slice());invalidate();}
      draw();guide();
    }catch(e){error(e.message);}finally{$("court-load").disabled=$("court-detect").disabled=false;}
  }
  $("court-open").onclick=()=>{dialog.showModal();guide();if(!image||sourceInput!==$("source").value.trim())load();};
  $("court-close").onclick=()=>dialog.close();
  $("court-load").onclick=()=>load();$("court-detect").onclick=()=>load(true);
  $("court-enabled").onchange=()=>{$("court-options").hidden=!$("court-enabled").checked;};
  $("source").addEventListener("input",invalidate);
  $("court-clear").onclick=()=>{points=[];invalidate();draw();};
  $("court-reference").onchange=()=>{invalidate();guide();};
  $("court-candidates").onchange=()=>{points=candidates[Number($("court-candidates").value)].points.map(p=>p.slice());invalidate();draw();};
  $("court-rotate").onclick=()=>{if(points.length===4){points.push(points.shift());invalidate();draw();}};
  $("court-reverse").onclick=()=>{if(points.length===4){points=[points[0],points[3],points[2],points[1]];invalidate();draw();}};
  $("court-apply").onclick=()=>{try{currentConfig();applied=true;notify();dialog.close();}catch(e){error(e.message);}};
  $("court-template").onchange=()=>{const name=$("court-template").value;if(name!=="custom"){$("court-width").value=15;$("court-length").value=name==="half"?14:11;}invalidate();};
  for(const id of ["court-width","court-length"])$(id).addEventListener("input",()=>{$("court-template").value="custom";invalidate();});
  $("court-export").onclick=()=>{try{const config=currentConfig(),url=URL.createObjectURL(new Blob([JSON.stringify(config,null,2)],{type:"application/json"}));const a=document.createElement("a");a.href=url;a.download="court_calibration.json";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}catch(e){error(e.message);}};
  $("court-import").onchange=async event=>{try{const file=event.target.files[0];if(!file)return;if(file.size>1024*1024)throw new Error("标定文件过大。");const data=JSON.parse(await file.text());if(!preview||data.source!==preview.source)throw new Error("请先加载与标定文件相同的视频。");if(!Array.isArray(data.image_points)||data.image_points.length!==4||data.image_points.some(p=>!Array.isArray(p)||p.length!==2||p.some(v=>!Number.isFinite(v)||v<0||v>1)))throw new Error("无效的标定点。");points=data.image_points;$("court-width").value=data.width;$("court-length").value=data.length;$("court-reference").value=data.reference;$("court-template").value="custom";invalidate();draw();guide();}catch(e){error(e.message);}finally{event.target.value="";}};
  $("run-form").addEventListener("reset",()=>{points=[];preview=null;image=null;applied=false;sourceInput="";displayedJob=null;setTimeout(()=>{$("court-options").hidden=true;notify();draw();},0);});
  $("court-render").onclick=async()=>{if(!selectedJob)return;starting=true;updateStart();$("court-render").disabled=true;$("error").hidden=true;try{const value=$("court-focus").value;const job=await api(`/api/jobs/${selectedJob}/court/render`,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({focus_id:value===""?null:Number(value)})});activeJob=job.id;await selectJob(job.id);}catch(e){showError(e);}finally{starting=false;updateStart();$("court-render").disabled=!!activeJob;}};
  window.courtUI={
    configuration(){if(!$("court-enabled").checked)return null;if(!applied)throw new Error("请先打开球场标定，确认四个参考点。");return currentConfig();},
    update(job){
      $("court-results").hidden=!job.court||job.status!=="completed";
      if(!job.court)return;
      if(displayedJob!==job.id){const all=document.createElement("option");all.value="";all.textContent="所有球员";$("court-focus").replaceChildren(all,...job.court.ids.map(item=>{const option=document.createElement("option");option.value=item.id;option.textContent=`ID ${item.id} · ${item.inside_frames??item.frames} 帧在场 / ${item.frames} 帧`;return option;}));$("court-focus").value=job.court.focus_id===null?"":String(job.court.focus_id);displayedJob=job.id;}
      $("court-render").disabled=!!activeJob||starting;
      $("court-result-info").textContent=`${job.court.width} × ${job.court.length} m · ${job.court.ids.length} 个 ID · ${job.court.note}`;
    }
  };
  guide();
})();
