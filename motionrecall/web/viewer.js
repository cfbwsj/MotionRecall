"use strict";

const $ = id => document.getElementById(id);
const states = {same: "ID 保持", changed: "ID 变化", missing: "缺少匹配"};
const tags = {similar_appearance: "相似外观", pose_change: "姿态变化", occlusion: "遮挡"};
const verdicts = {confirmed: "标签获支持", rejected: "标签被否决", uncertain: "归因待定"};
let cases = [], ranked = [], active, clip, frame, timer, request = 0;
let images = new Map();
let selection = 0;
const formatID = id => id == null ? "缺匹配" : `ID ${id}`;
const frameURL = (item, index) => `/api/frame?${new URLSearchParams({id: item.case_id, frame: index})}`;

async function api(path, method = "GET") {
  const response = await fetch(`/api/${path}`, {method});
  const body = await response.json();
  if (!response.ok) throw Error(body.error || "请求失败");
  return body;
}

function element(name, text, className = "") {
  const node = document.createElement(name);
  node.textContent = text;
  node.className = className;
  return node;
}

function showResults(preferred = active?.case_id) {
  const variant = $("variant").value;
  const filter = $("outcome").value;
  const items = ranked.filter(item => filter === "all" || item.outcomes[variant] === filter);
  $("results").replaceChildren();
  $("count").textContent = `${items.length} / ${cases.length}`;
  $("empty").hidden = Boolean(items.length);
  $("clip").hidden = !items.length;
  for (const item of items) {
    const button = element("button", "", "result");
    button.dataset.id = item.case_id;
    const thumb = new Image();
    thumb.loading = "lazy";
    thumb.alt = "";
    thumb.src = frameURL(item, item.frame);
    const info = element("div", "");
    info.append(element("strong", item.sequence), element("span", `第 ${item.frame} 帧 · GT ${item.gt_id}`));
    if (item.score != null) info.append(element("span", `相似度 ${item.score.toFixed(3)}`));
    const outcome = item.outcomes[variant];
    const dot = element("i", "", `dot ${outcome}`);
    dot.title = states[outcome];
    dot.setAttribute("aria-label", dot.title);
    button.append(thumb, info, dot);
    button.onclick = () => select(item);
    $("results").append(button);
  }
  const chosen = items.find(item => item.case_id === preferred) || items[0];
  if (chosen && chosen.case_id === active?.case_id && clip) {
    highlight();
    drawPairs();
    showFrame(frame);
  } else {
    select(chosen);
  }
}

function highlight() {
  for (const button of $("results").children) {
    const selected = button.dataset.id === active.case_id;
    button.setAttribute("aria-current", selected);
    if (selected) button.scrollIntoView({block: "nearest", inline: "nearest"});
  }
}

async function search() {
  const token = ++request;
  const query = $("query").value.trim();
  $("searchStatus").textContent = "";
  if (query && $("mode").value === "semantic") {
    $("searchStatus").textContent = "正在计算片段相似度…";
    try {
      const hits = await api(`search?q=${encodeURIComponent(query)}`);
      if (token !== request) return;
      const byID = new Map(cases.map(item => [item.case_id, item]));
      ranked = hits.map(hit => ({...byID.get(hit.case_id), score: hit.score}));
      $("searchStatus").textContent = "";
    } catch (error) {
      if (token === request) $("searchStatus").textContent = error.message;
      return;
    }
  } else {
    ranked = cases.filter(item => {
      const review = item.review;
      const fields = [item.case_id, `GT ${item.gt_id}`, review?.description, review?.review_note,
                      review?.tags, tags[review?.tags]];
      return fields.join(" ").toLowerCase().includes(query.toLowerCase());
    });
  }
  $("results").scrollTop = 0;
  showResults(null);
}

async function select(item) {
  pause();
  const token = ++selection;
  active = item;
  clip = null;
  images = new Map();
  $("error").textContent = $("runStatus").textContent = "";
  $("clip").hidden = true;
  if (!item) return;
  highlight();
  history.replaceState(null, "", `#${encodeURIComponent(item.case_id)}`);
  try {
    const data = await api(`clip?id=${encodeURIComponent(item.case_id)}`);
    if (token !== selection) return;
    clip = data;
    $("sequence").textContent = item.sequence;
    $("target").textContent = `GT ${item.gt_id}`;
    $("event").textContent = `身份切换 · 第 ${item.frame} 帧`;
    $("before").textContent = `上次匹配 ${item.before}`;
    $("jump").textContent = `事件帧 ${item.frame}`;
    $("frame").min = $("start").textContent = item.start;
    $("frame").max = $("end").textContent = item.end;
    $("frame").parentElement.style.setProperty("--event", (item.frame - item.start) / (item.end - item.start));
    const review = item.review;
    $("notes").hidden = !review;
    if (review) {
      $("tag").textContent = `Qwen · ${tags[review.tags] || review.tags}`;
      $("verdict").dataset.verdict = review.visual_review;
      $("verdict").textContent = verdicts[review.visual_review] || review.visual_review;
      $("note").textContent = review.review_note;
      $("description").textContent = review.description;
    }
    drawPairs();
    await showFrame(item.frame);
    if (token === selection) {
      $("clip").hidden = false;
      // Keep a bounded decoded-frame cache even for long gaps.
      for (let i = Math.max(item.start, item.frame - 9); i <= Math.min(item.end, item.frame + 9); i++) {
        imageAt(i).catch(() => { if (token === selection) images.delete(i); });
      }
    }
  } catch (error) {
    if (token === selection) $("error").textContent = error.message;
  }
}

function imageAt(index) {
  if (!images.has(index)) {
    const picture = new Image();
    picture.src = frameURL(active, index);
    images.set(index, picture.decode().then(() => picture));
    if (images.size > 24) images.delete(images.keys().next().value);
  }
  return images.get(index);
}

function drawPairs() {
  for (const [side, label] of [["left", "fixed"], ["right", $("variant").value]]) {
    const data = clip.tracks[label];
    $(side + "Pair").replaceChildren(element("span", `${active.before} → ${active.frame} 帧`),
      element("strong", `${formatID(data.old)} → ${formatID(data.new)}`),
      element("b", states[data.outcome], data.outcome));
  }
}

function draw(side, image, data, color) {
  const canvas = $(side);
  canvas.width = 1280;
  canvas.height = 720;
  const ctx = canvas.getContext("2d");
  const scale = Math.min(canvas.width / image.width, canvas.height / image.height);
  ctx.translate((canvas.width - image.width * scale) / 2, (canvas.height - image.height * scale) / 2);
  ctx.drawImage(image, 0, 0, image.width * scale, image.height * scale);
  const id = data.ids[frame];
  $(side + "ID").textContent = formatID(id);
  function box(coords, text, fill, focused) {
    const [x, y, right, bottom] = coords.map(value => value * scale);
    ctx.strokeStyle = fill;
    ctx.lineWidth = focused ? 6 : 3;
    ctx.strokeRect(x, y, right - x, bottom - y);
    ctx.font = `bold ${focused ? 33 : 25}px Arial`;
    const height = focused ? 45 : 34;
    const width = ctx.measureText(text).width + 19;
    const left = Math.min(x, image.width * scale - width);
    const top = y < height ? y : y - height;
    ctx.fillStyle = fill;
    ctx.fillRect(left, top, width, height);
    ctx.fillStyle = focused ? "#0a1d23" : "white";
    ctx.fillText(text, left + 9, top + height * .76);
  }
  if (!$("focus").checked) {
    for (const [tid, coords] of Object.entries(data.boxes[frame])) {
      if (+tid !== id) box(coords, tid, "rgba(20,40,61,.74)", false);
    }
  }
  if (id == null) {
    ctx.setLineDash([14, 9]);
    if (clip.target[frame]) box(clip.target[frame], `GT ${active.gt_id}`, "#ffd970", true);
    return;
  }
  ctx.beginPath();
  for (let i = frame; i >= Math.max(active.start, frame - 12); i--) {
    const coords = data.boxes[i][id];
    if (!coords) break;
    ctx.lineTo((coords[0] + coords[2]) / 2 * scale, coords[3] * scale);
  }
  ctx.lineWidth = 6;
  ctx.strokeStyle = color;
  ctx.stroke();
  box(data.boxes[frame][id], formatID(id), color, true);
}

async function showFrame(index) {
  if (!clip) return;
  const token = selection;
  const item = active;
  frame = Math.max(item.start, Math.min(index, item.end));
  const requested = frame;
  $("frame").value = frame;
  try {
    const picture = await imageAt(requested);
    if (token !== selection || frame !== requested) return;
    $("error").textContent = "";
    draw("left", picture, clip.tracks.fixed, "#ff9061");
    draw("right", picture, clip.tracks[$("variant").value], "#48f6cd");
    $("current").textContent = `第 ${frame} 帧`;
    $("prev").disabled = frame === item.start;
    $("next").disabled = frame === item.end;
    $("before").classList.toggle("active", frame === item.before);
    $("jump").classList.toggle("active", frame === item.frame);
  } catch (error) {
    if (token !== selection || frame !== requested) return;
    pause();
    for (const side of ["left", "right"]) {
      $(side).getContext("2d").clearRect(0, 0, $(side).width, $(side).height);
      $(side + "ID").textContent = "—";
    }
    $("current").textContent = `第 ${frame} 帧`;
    images.delete(frame);
    $("error").textContent = `第 ${frame} 帧读取失败，请检查原始图像。`;
  }
}

function pause() {
  clearTimeout(timer);
  timer = null;
  $("play").classList.remove("playing");
  $("play").setAttribute("aria-label", "播放");
}

function seek(index) {
  pause();
  showFrame(index);
}

function play() {
  if (timer) return pause();
  if (!clip) return;
  $("play").classList.add("playing");
  $("play").setAttribute("aria-label", "暂停");
  if (frame === active.end) showFrame(active.start);
  function step() {
    if (frame >= active.end) return pause();
    showFrame(frame + 1);
    timer = setTimeout(step, 1000 / +$("speed").value);
  }
  timer = setTimeout(step, 1000 / +$("speed").value);
}

async function rerun() {
  const item = active;
  const variant = $("variant").value;
  const status = $("runStatus");
  const current = () => active === item && $("variant").value === variant;
  const name = $("variant").selectedOptions[0].textContent;
  $("rerun").disabled = true;
  status.dataset.state = "pending";
  status.textContent = `正在从第 1 帧重跑${name}，共 ${item.end} 帧…`;
  try {
    const params = new URLSearchParams({id: item.case_id, variant});
    const result = await api(`replay?${params}`, "POST");
    if (!current()) return;
    status.dataset.state = result.equal ? "ok" : "error";
    const check = result.equal ? "窗口内逐帧预测框和目标匹配均与已存结果一致" : "与已存窗口存在差异，请核查输入与关联参数";
    status.textContent = `${name}重跑完成（1–${item.end} 帧） · ${formatID(result.old)} → ${formatID(result.new)} · ${check}`;
  } catch (error) {
    if (current()) {
      status.dataset.state = "error";
      status.textContent = error.message;
    }
  } finally {
    $("rerun").disabled = false;
  }
}

$("search").onsubmit = event => { event.preventDefault(); search(); };
$("query").oninput = () => {
  request++;
  $("searchStatus").textContent = "";
  if ($("mode").value === "text" || !$("query").value) search();
};
$("mode").onchange = () => {
  $("query").placeholder = $("mode").value === "semantic" ? "输入场景描述，回车检索" : "序列、帧号或复核关键词";
  search();
};
$("outcome").onchange = () => showResults();
$("variant").onchange = () => { $("runStatus").textContent = ""; showResults(); };
$("focus").onchange = () => showFrame(frame);
$("prev").onclick = () => seek(frame - 1);
$("next").onclick = () => seek(frame + 1);
$("play").onclick = play;
$("frame").oninput = event => seek(+event.target.value);
$("before").onclick = () => seek(active.before);
$("jump").onclick = () => seek(active.frame);
$("rerun").onclick = rerun;
document.onkeydown = event => {
  if (!clip || event.target.matches("input,select,summary") || event.altKey || event.ctrlKey || event.metaKey) return;
  if (event.key === " " && event.target.matches("button")) return;
  if (event.key === " ") play();
  else if (event.key === "ArrowLeft") seek(frame - 1);
  else if (event.key === "ArrowRight") seek(frame + 1);
  else return;
  event.preventDefault();
};

async function init() {
  const data = await api("cases");
  cases = ranked = data.cases;
  $("mode").hidden = !data.semantic;
  $("rerun").hidden = !data.rerun;
  showResults(decodeURIComponent(location.hash.slice(1)));
}
init().catch(error => { $("error").textContent = error.message; });
