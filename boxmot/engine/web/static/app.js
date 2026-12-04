"use strict";
const $ = id => document.getElementById(id);
const labels = {running:"运行中",cancelling:"正在停止",cancelled:"已停止",completed:"已完成",failed:"失败",interrupted:"已中断"};
const stages = {loading:"正在加载模型",inference:"正在推理",render:"正在渲染 3D 网格",court_render:"正在生成球场位置对比",encoding:"正在准备视频播放",done:"分析完成"};
let catalog, selectedJob, timer, uploading = false, starting = false, activeJob = null;
const mode = () => document.querySelector('[name="mode"]:checked').value;
function showError(error) { $("error").textContent = error?.message || String(error); $("error").hidden = false; }
async function api(url, options = {}) {
  const response = await fetch(url, options);
  if (!response.ok) {
    let detail;
    try { detail = (await response.json()).detail; } catch { detail = response.statusText; }
    if (Array.isArray(detail)) detail = detail.map(item => item.msg).join("；");
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return response.json();
}
function updateStart() { $("start").disabled = uploading || starting || !!activeJob || !catalog; }
function updateFields() {
  const isPose = mode() === "pose", is3D = mode() === "comotion", pose = $("pose-model").value;
  $("pose-fields").hidden = !isPose;
  $("pose-weight-field").hidden = false;
  $("native-field").hidden = !is3D;
  $("comotion-fields").hidden = !is3D;
  $("tracker-fields").hidden = is3D;
  $("detector-field").hidden = (isPose && pose === "yolo") || (is3D && $("native").checked);
  $("detector-hint").textContent = "所选检测器提供人体框，跟踪器负责身份关联。";
  const customDetector = $("detector").value === "__custom__";
  $("detector-custom-field").hidden = !customDetector;
  $("detector-custom").required = customDetector && !$("detector-field").hidden;
  $("pose-custom-field").hidden = $("pose-weights").value !== "__custom__";
  $("pose-custom").required = !$("pose-custom-field").hidden && isPose;
  $("mode-hint").textContent = is3D ? "CoMotion 负责 3D 姿态与身份，可使用外部检测器提升召回。" : isPose ? (pose === "yolo" ? "YOLO-Pose 同时提供人体检测和关键点；跟踪器与 ReID 维护身份。" : "选择人体检测器与姿态权重，跟踪器维护身份。") : "人体检测器 + BoxMOT 跟踪器，可选 ReID 身份关联。";
  const tracker = catalog?.trackers.find(item => item.name === $("tracker").value);
  if (tracker) {
    $("use-reid").disabled = !tracker.reid || tracker.requires_reid;
    if (!tracker.reid) $("use-reid").checked = false;
    if (tracker.requires_reid) $("use-reid").checked = true;
    $("reid-hint").textContent = !tracker.reid ? "该跟踪器仅使用运动与位置" : tracker.requires_reid ? "该跟踪器需要 ReID" : "减少遮挡后的 ID 切换";
  }
  $("reid-field").hidden = !$("use-reid").checked;
  $("reid-custom-field").hidden = $("reid-weights").value !== "__custom__";
  $("reid-custom").required = !$("reid-custom-field").hidden && !$("reid-field").hidden && !is3D;
}
function fillList(id, values) {
  $(id).replaceChildren(...values.map(value => { const item = document.createElement("option"); item.value = value; return item; }));
}
function fillModelSelect(id, references, defaultPath, autoLabel) {
  const automatic = document.createElement("option");
  automatic.value = ""; automatic.textContent = autoLabel;
  $(id).replaceChildren(automatic, ...references.map(path => {
    const option = document.createElement("option");
    option.value = path;
    const filename = path.replace(/^models[\/]/, "");
    option.textContent = /lmbn[-_]n[-_]duke/i.test(filename) ? `lmbn-n-duke · ${filename}` : filename;
    return option;
  }));
  const custom = document.createElement("option");
  custom.value = "__custom__"; custom.textContent = "自定义模型 / 路径…";
  $(id).append(custom);
  $(id).value = references.includes(defaultPath) ? defaultPath : "";
  for (const option of $(id).options) option.defaultSelected = option.selected;
}
function fillPoseWeights() {
  const pose = $("pose-model").value;
  const references = catalog.weights.filter(path => pose === "yolo" ? /yolo.*pose.*\.(pt|engine)$/i.test(path) : new RegExp(`${pose}.*\\.onnx$`, "i").test(path));
  fillModelSelect("pose-weights", references, pose === "yolo" ? "models/yolo26s-pose.pt" : "", "自动选择默认姿态权重");
}
function fillWeightSelectors() {
  const detectors = catalog.weights.filter(path => /(?:^|[\/])(?:yolo|rt[-_]?detr)/i.test(path));
  fillModelSelect("detector", detectors, "models/yolo26n.pt", "自动选择默认人体检测器");
  const reid = catalog.weights.filter(path => !/yolo|pose|rt[-_]?detr/i.test(path));
  fillModelSelect("reid-weights", reid, "models/osnet_x0_25_msmt17.pt", "自动选择默认 ReID 权重");
  fillPoseWeights();
}
async function history() {
  const jobs = await api("/api/jobs");
  activeJob = jobs.find(item => ["running", "cancelling"].includes(item.status))?.id || null;
  updateStart();
  $("history").replaceChildren();
  if (!jobs.length) { const p = document.createElement("p"); p.className="muted"; p.textContent="暂无运行记录"; $("history").append(p); }
  for (const job of jobs) {
    const button = document.createElement("button"); button.type="button"; button.className="history-row";
    const name = document.createElement("span"); name.textContent = `${job.source} · ${job.mode === "pose" ? job.pose_model.toUpperCase() : job.mode === "comotion" ? "CoMotion" : "目标跟踪"}`;
    const status = document.createElement("small"); status.textContent = `${labels[job.status] || job.status} · ${new Date(job.created * 1000).toLocaleTimeString("zh-CN",{hour:"2-digit",minute:"2-digit"})}`;
    button.append(name,status); button.onclick=()=>selectJob(job.id); $("history").append(button);
  }
  return jobs;
}
async function selectJob(id) {
  clearTimeout(timer); selectedJob = id;
  $("result-video").pause(); $("result-video").removeAttribute("src"); $("result-video").hidden = true;
  $("preview").hidden = true; $("empty").hidden = false;
  try { await poll(id); } catch(error) { showError(error); }
}
async function poll(id) {
  try {
    const job = await api(`/api/jobs/${id}`);
    if (selectedJob !== id) return;
    const running = ["running", "cancelling"].includes(job.status), p = job.progress;
    $("status").textContent = labels[job.status] || job.status;
    $("status").className = `status ${job.status}`;
    $("cancel").hidden = !running; $("cancel").disabled = job.status === "cancelling";
    $("stage").textContent = job.status === "failed" ? job.error : running ? (stages[p.stage] || "正在启动推理进程") : labels[job.status];
    $("metrics").textContent = p.elapsed !== undefined ? `${p.frame || 0}${p.total ? " / " + p.total : ""} 帧 · ${p.tracks || 0} 个目标 · ${p.elapsed} 秒` : "首次使用的模型可能需要下载权重";
    if (running && !p.total) $("progress").removeAttribute("value");
    else $("progress").value = job.status === "completed" ? 100 : p.total ? Math.min(100, p.frame / p.total * 100) : 0;
    if (job.preview && $("result-video").hidden) {
      $("preview").src = `/api/jobs/${id}/preview?t=${Date.now()}`;
      $("preview").hidden = false; $("empty").hidden = true;
    }
    $("log").textContent = job.log || "正在启动…";
    $("files").replaceChildren();
    if (!job.files.length || running) { const p = document.createElement("p"); p.className="muted"; p.textContent = running ? "任务完成后可下载结果。" : "此任务没有输出文件。"; $("files").append(p); }
    if (!running) for (const file of job.files) {
      const link = document.createElement("a"); link.textContent=file; link.href=`/api/jobs/${id}/files/${encodeURIComponent(file)}`; link.download=file; $("files").append(link);
    }
    $("config-link").hidden = false; $("config-link").href=`/api/jobs/${id}/config`;
    if (job.status === "completed" && job.files.includes("preview.webm") && $("result-video").hidden) {
      $("result-video").src = `/api/jobs/${id}/files/preview.webm`; $("result-video").hidden=false; $("preview").hidden=true; $("empty").hidden=true;
    }
    if (job.status === "failed") $("log").parentElement.open = true;
    await history();
    window.courtUI?.update(job);
    // Keep polling while another job is active so opening history cannot hide completion.
    if (running || activeJob) timer = setTimeout(()=>poll(id), 1000);
  } catch(error) {
    if (selectedJob === id) { showError(error); timer = setTimeout(()=>poll(id), 3000); }
  }
}
$("run-form").addEventListener("change", updateFields);
$("pose-model").addEventListener("change", fillPoseWeights);
$("tracker").addEventListener("change", () => { const t=catalog.trackers.find(t=>t.name===$("tracker").value); if(t?.reid) $("use-reid").checked=true; updateFields(); });
$("run-form").addEventListener("reset", () => setTimeout(() => { $("tracker").value="botsort"; fillWeightSelectors(); $("error").hidden=true; $("upload-status").textContent=""; $("upload-name").textContent="MP4 / MOV / AVI / MKV / WebM"; updateFields(); }, 0));
$("upload").addEventListener("change", async event => {
  const file=event.target.files[0]; if(!file) return;
  if (file.size > 2 * 1024**3) { showError(new Error("上传上限为 2 GB，请使用本地视频路径。")); return; }
  uploading=true; updateStart(); $("upload-status").textContent="正在上传视频…"; $("error").hidden=true;
  try {
    const result=await api(`/api/uploads?filename=${encodeURIComponent(file.name)}`, {method:"POST",body:file});
    $("source").value=result.source; $("upload-name").textContent=file.name; $("upload-status").textContent="视频已就绪";
  } catch(error) { showError(error); $("upload-status").textContent="上传失败"; }
  finally { uploading=false; updateStart(); event.target.value=""; }
});
$("run-form").addEventListener("submit", async event => {
  event.preventDefault(); $("error").hidden=true; starting=true; updateStart();
  let courtConfig;
  try { courtConfig = window.courtUI?.configuration() || null; }
  catch(error) { showError(error); starting=false; updateStart(); return; }
  const value=id=>$(id).value.trim() || null, number=id=>Number($(id).value), checked=id=>$(id).checked;
  const model=(id,custom)=>$(id).value === "__custom__" ? value(custom) : value(id);
  const config={mode:mode(),source:value("source"),detector:mode() === "pose" && $("pose-model").value === "yolo" ? null : model("detector","detector-custom"),pose_model:$("pose-model").value,
    pose_weights:model("pose-weights","pose-custom"),tracker:$("tracker").value,reid_weights:model("reid-weights","reid-custom"),use_reid:checked("use-reid"),
    device:value("device"),image_size:number("image-size"),confidence:number("confidence"),max_frames:number("max-frames"),
    save_video:checked("save-video"),native:checked("native"),save_mesh:checked("save-mesh"),cleanup:checked("cleanup"),
    smpl_model:value("smpl-model"),focal:value("focal") ? number("focal") : null,max_tracks:number("max-tracks"),
    init_conf_thr:number("init-conf"),init_match_thr:number("init-match"),min_match_iou:number("min-iou"),court:courtConfig};
  try { const job=await api("/api/jobs",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(config)}); activeJob=job.id; await selectJob(job.id); }
  catch(error) { showError(error); }
  finally { starting=false; updateStart(); }
});
$("cancel").onclick=async()=>{try{await api(`/api/jobs/${selectedJob}/cancel`,{method:"POST"});}catch(error){showError(error);}};
$("refresh").onclick=()=>history().catch(showError);
async function initialize() {
  updateStart(); catalog=await api("/api/catalog");
  fillList("video-list",catalog.videos); fillList("detector-list",catalog.weights); fillList("pose-list",catalog.weights.filter(p=>/pose/i.test(p))); fillList("reid-list",catalog.weights.filter(p=>!/yolo|pose/i.test(p)));
  fillWeightSelectors();
  for(const t of catalog.trackers){const option=document.createElement("option");option.value=t.name;option.textContent=t.name;$("tracker").append(option);}
  $("tracker").value="botsort";
  $("environment").textContent=`Python · ${catalog.python}`; $("environment").title=catalog.workspace;
  updateFields(); updateStart();
  const jobs=await history(); if(jobs.length) await selectJob(activeJob || jobs[0].id);
}
window.addEventListener("DOMContentLoaded", () => initialize().catch(showError), {once:true});
