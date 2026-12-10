import {findRoute} from './model.mjs';
import {decimal, drawMap, downloadMap, green, ink, label, orange, slate, svg, violet} from './map.mjs';

const $ = id => document.getElementById(id);
const live = new URLSearchParams(location.search).has('live');
const dataURL = path => path.startsWith('data:image/jpeg;base64,') ? path : '/data/' + path;
const colors = [green, '#336d93', violet, '#a35b36'];
let bundle, diagnostics, truth, index = 0, selectedNode, selectedRef, goal, timer, livePaused = false;
let layer = 'physical';
let showTruth = false;

function el(parent, tag, content, cls) {
  const node = document.createElement(tag);
  if (content !== undefined) node.textContent = content;
  if (cls) node.className = cls;
  parent.append(node);
  return node;
}

function selectNode(node, ref) {
  selectedNode = node;
  selectedRef = ref;
  render();
}

function renderMap(frame) {
  const route = findRoute(bundle.map, frame?.tracker.node, goal);
  const cutoff = Number($('cosine-threshold').value);
  const visual = (bundle.map.visual_pairs ?? bundle.map.visual_edges).filter(e=>e.score >= cutoff);
  $('cosine-control').hidden = layer !== 'visual';
  const legend = {
    physical: [['Переход', slate], ['Найденный путь', green], ['Выбранный узел', orange]],
    references: [['Направление камеры', violet], ['Выбранный эталон', orange]],
    visual: [['Связь по cosine', violet], ['Выбранный узел', orange]],
    overlap: [['Выбор Dominating Set', violet], ['Остальные эталоны', slate]],
  }[layer].concat(showTruth && layer !== 'overlap' ? [['Ground truth', '#276b9a']] : []);
  const counts = {
    physical: bundle.map.edges.length,
    references: bundle.references.length,
    visual: visual.length,
    overlap: bundle.map.overlap?.edges.length ?? 0,
  };
  const notes = {
    physical: 'Границы мест заданы при разметке обхода. Связи подтверждены проездом youBot в обе стороны.',
    references: bundle.map.selection,
    visual: `Пара мест связана при максимальном cosine эталонов ≥ ${decimal(cutoff)}.`,
    overlap: `Совпадение видимых вокселей ${decimal(bundle.map.overlap?.voxel_m, 3)} м, порог IoU ${decimal(bundle.map.overlap?.threshold)}. Диаграмма по направлениям съёмки.`,
  };
  const past = bundle.frames.slice(0, index + 1);
  drawMap($('map'), {bundle: {...bundle,map:{...bundle.map,visual_edges:visual}}, layer, frame, selectedNode, selectedRef, route, select: selectNode,
    truth: showTruth ? past.map(f => truth.get(f.id)).filter(Boolean) : [],
    history: past.map(f => f.tracker.node)});
  $('legend').replaceChildren();
  for (const [name,color] of legend) {
    const item = el($('legend'), 'span');
    el(item, 'i').style.background = color;
    item.append(document.createTextNode(name));
  }
  $('map-count').textContent = String(counts[layer]);
  $('layer-detail').textContent = notes[layer];
  $('export').onclick = () => downloadMap($('map'), {bundle,frame,layer,caption: notes[layer],legend});
  $('route').textContent = route.nodes.length
    ? `${route.nodes.join(' → ')} · ${decimal(route.length)} м`
    : 'Путь недоступен для текущего состояния';
  $('node-select').value = selectedNode;
  const refs = bundle.references.filter(ref => ref.node === selectedNode);
  $('node-info').textContent = `${refs.length} эталонов по углам обзора · ${bundle.map.edges.filter(e => [e.source,e.target].includes(selectedNode)).length} подтверждённых перехода`;
  $('reference-list').replaceChildren();
  for (const ref of refs) {
    const button = el($('reference-list'), 'button', undefined, 'reference');
    button.setAttribute('aria-pressed', String(ref.id === selectedRef));
    const img = el(button, 'img');
    img.src = dataURL(ref.rgb);
    img.alt = ref.id;
    el(button, 'span', decimal(ref.yaw * 180 / Math.PI, 0) + '°');
    button.onclick = () => selectNode(ref.node, ref.id);
  }
}

function renderVision(frame) {
  $('query-img').hidden = !frame;
  $('query-empty').hidden = !!frame;
  if (frame) $('query-img').src = dataURL(frame.rgb);
  $('query-id').textContent = frame?.id ?? '';
  $('prediction').textContent = frame?.tracker.node ?? '—';
  $('confidence').textContent = decimal(frame?.tracker.confidence, 3);
  $('decision-note').textContent = frame ? (frame.rejected
    ? 'Отказ по порогу визуального сходства'
    : Object.entries(frame.tracker.posterior).map(([id, p]) => `${id} ${decimal(p, 2)}`).join(' · ')) : '';
  $('candidates').replaceChildren();
  for (const [i, candidate] of (frame?.candidates ?? []).entries()) {
    const button = el($('candidates'), 'button', undefined, 'candidate');
    button.setAttribute('aria-pressed', String(candidate.reference_id === (selectedRef ?? frame.candidates[0].reference_id)));
    el(button, 'span', String(i+1), 'rank mono');
    const img = el(button, 'img');
    img.alt = candidate.reference_id;
    img.src = dataURL(candidate.rgb);
    const name = el(button, 'span', undefined, 'name');
    el(name,'strong',candidate.node);
    el(name,'small',candidate.reference_id);
    el(button,'span',decimal(candidate.score,3),'score mono');
    button.onclick = () => selectNode(candidate.node,candidate.reference_id);
  }
}

function renderGeometry(frame) {
  const plot = $('matches'), cloud = $('cloud');
  plot.replaceChildren(); cloud.replaceChildren();
  const ref = selectedRef ?? frame?.candidates[0]?.reference_id;
  const candidate = frame?.candidates.find(c => c.reference_id === ref);
  const pair = diagnostics.get(frame?.id)?.pairs.find(p => p.reference_id === ref);
  $('diag-info').textContent = pair
    ? `${pair.model} · ${pair.inliers}/${pair.matches.length} инлайеров · ${decimal(pair.latency_ms,1)} мс · ${pair.status}`
    : 'Для выбранной пары геометрическая проверка недоступна';
  $('geometry-note').textContent = '';
  if (!pair || !candidate) return;
  const drawImage = (source,size,x) => {
    const scale = Math.min(330/size[0], 220/size[1]);
    const y = (240-size[1]*scale)/2;
    svg(plot,'image',{href:dataURL(source),x,y,width:size[0]*scale,height:size[1]*scale});
    return point => [x+point[0]*scale,y+point[1]*scale];
  };
  const q = drawImage(frame.rgb,pair.query_size,10), r = drawImage(candidate.rgb,pair.reference_size,370);
  for (const match of pair.matches) {
    if ($('inliers-only').checked && !match.inlier) continue;
    const [x1,y1] = q(match.q), [x2,y2] = r(match.r), stroke = match.inlier ? '#6fe9b6' : '#f4985f';
    svg(plot,'line',{x1,y1,x2,y2,stroke,'stroke-width':1,'stroke-opacity':.75});
    svg(plot,'circle',{cx:x1,cy:y1,r:2.4,fill:stroke});
    svg(plot,'circle',{cx:x2,cy:y2,r:2.4,fill:stroke});
  }
  const points = pair.points_xyz_m;
  if (!points.length) return;
  const xMax = Math.max(1,...points.map(p => Math.abs(p[0])));
  const zMax = Math.max(1,...points.map(p => p[2]));
  const scale = Math.min(163/xMax,188/zMax);
  const x = v => 195+v*scale, z = v => 211-v*scale;
  svg(cloud,'line',{x1:14,x2:375,y1:211,y2:211,stroke:slate});
  svg(cloud,'line',{x1:195,x2:195,y1:11,y2:211,stroke:slate});
  label(cloud,345,231,'X, м'); label(cloud,203,19,'Z, м');
  for (let m=1; m<=zMax; m++) {
    svg(cloud,'line',{x1:186,x2:195,y1:z(m),y2:z(m),stroke:slate});
    if (m % Math.max(1,Math.ceil(18/scale)) === 0) label(cloud,169,z(m)+4,String(m),{'font-size':10});
  }
  for (const p of points) svg(cloud,'circle',{cx:x(p[0]),cy:z(p[2]),r:2.5,fill:violet,'fill-opacity':.8});
  const T = pair.T_query_reference;
  if (T) {
    const origin = [0,1,2].map(j => -[0,1,2].reduce((sum,i) => sum + T[i][j]*T[i][3],0));
    if (Math.abs(origin[0]) <= xMax && origin[2] >= -0.5 && origin[2] <= zMax) {
      svg(cloud,'circle',{cx:x(origin[0]),cy:z(origin[2]),r:5,fill:orange});
    }
    $('geometry-note').textContent = `Камера запроса в системе эталона (X, Y, Z), м · ${origin.map(n=>decimal(n)).join(' / ')}`;
  }
}

function renderHistory() {
  $('track').replaceChildren(); $('history-rows').replaceChildren(); $('track-legend').replaceChildren();
  const nodeColors = new Map(bundle.map.nodes.map((node,i) => [node.id,colors[i % colors.length]]));
  nodeColors.set('unknown','#9aa79d');
  for (const [id,color] of nodeColors) {
    const chip = el($('track-legend'),'span'); el(chip,'i').style.background=color; chip.append(id);
  }
  $('history-count').textContent = `${bundle.frames.length} кадров`;
  for (const [j,frame] of bundle.frames.entries()) {
    const button = el($('track'),'button');
    button.style.background = nodeColors.get(frame.tracker.node) ?? ink;
    button.title = `${j+1} · ${frame.tracker.node}`;
    button.setAttribute('aria-label', button.title);
    if (j === index) button.setAttribute('aria-current','true');
    button.onclick = () => seek(j);
  }
  for (const [offset,frame] of bundle.frames.slice(Math.max(0,index-7),index+8).entries()) {
    const j = offset+Math.max(0,index-7);
    const row = el($('history-rows'),'tr',undefined,j===index?'current':undefined);
    el(el(row,'td'),'button',String(j+1)).onclick=()=>seek(j);
    for (const item of [decimal(frame.t),frame.independent.node,frame.tracker.node,decimal(frame.tracker.confidence,3)]) el(row,'td',item);
    const gt = el(row,'td',showTruth ? truth.get(frame.id)?.truth ?? '—' : ''); gt.hidden=!showTruth;
  }
  document.querySelector('th.truth-col').hidden = !showTruth;
}

function renderMetrics() {
  const section = $('metrics');
  section.replaceChildren();
  $('selection-results').replaceChildren();
  function metric(title, value) {
    const item = el(section,'div',undefined,'metric');
    el(item,'span',title); el(item,'strong',value);
  }
  if (live) {
    metric('RGB → решение, мс',decimal(bundle.frames[index]?.latency_ms,1));
    return;
  }
  for (const [name, values] of Object.entries(bundle.evaluation?.metrics ?? {})) {
    metric(name === 'independent' ? 'Независимые кадры' : 'Физический граф', `${values.known_correct}/${values.known_frames}`);
    metric(`Отказы · ${name}`, `${values.unknown_rejected}/${values.unknown_frames}`);
  }
  const compared = bundle.cosplace;
  if (compared) {
    metric('CosPlace · покадрово', `${compared.independent.known_correct}/${compared.independent.known_frames}`);
    metric('CosPlace · физический граф', `${compared.tracker.known_correct}/${compared.tracker.known_frames}`);
    metric('CosPlace · отказы вне карты', `${compared.tracker.unknown_rejected}/${compared.tracker.unknown_frames}`);
  }
  const geo = bundle.geometryMetrics;
  if (geo) for (const [key,labelText] of [['matches','XFeat · число пар'],['pnp','XFeat · PnP']]) {
    metric(labelText,`${geo.correct[key]}/${geo.known}`);
  }
  metric('Поиск и фильтр p95, мс',decimal(bundle.summary.engine_ms?.p95,3));
  if (geo) {
    metric('EigenPlaces до отказа', `${geo.correct.vpr}/${geo.known}`);
    metric('XFeat и PnP p50, мс',decimal(geo.median_geometry_ms,1));
  }
  const variants = Object.entries(bundle.evaluation?.selection ?? {});
  if (!variants.length) return;
  const table = el($('selection-results'),'table');
  const head = el(el(table,'thead'),'tr');
  for (const title of ['Отбор','Кадров','Top-1','Фильтр','Отказы / вне карты']) el(head,'th',title);
  const rows = el(table,'tbody');
  for (const [method,s] of variants) {
    const row = el(rows,'tr');
    const label = method.startsWith('uniform') ? 'Равномерный' : 'Facility Location';
    for (const v of [label,s.reference_ids.length,`${s.independent.known_correct}/${s.independent.known_frames}`,
      `${s.tracker.known_correct}/${s.tracker.known_frames}`,`${s.tracker.unknown_rejected}/${s.tracker.unknown_frames}`]) el(row,'td',v);
  }
}

function render() {
  const frame = bundle.frames[index];
  $('seek').max = String(Math.max(0,bundle.frames.length-1));
  $('seek').value = String(index);
  $('seek').disabled = $('prev').disabled = $('next').disabled = !frame;
  $('frame-number').textContent = frame ? `Кадр ${index+1} / ${bundle.frames.length}` : 'Ожидание кадра';
  $('time').textContent = frame ? `${decimal(frame.t)} с` : '—';
  renderMap(frame); renderVision(frame); renderGeometry(frame); renderHistory(); renderMetrics();
}
function seek(j) {
  index = Math.max(0,Math.min(j,bundle.frames.length-1));
  selectedRef = null;
  render();
}
function stop() {
  clearTimeout(timer);
  timer = undefined;
  $('play').textContent = '▶ Пуск';
}
function schedule() {
  if (index >= bundle.frames.length-1) { stop(); return; }
  const dt = bundle.frames[index+1].t - bundle.frames[index].t;
  timer = setTimeout(()=>{ seek(index+1); schedule(); }, Math.max(20,dt*1000 / Number($('speed').value)));
}

async function start() {
  const response = await fetch('/data/bundle.json');
  if (!response.ok) throw new Error(`Пакет replay · HTTP ${response.status}`);
  bundle = await response.json();
  truth = new Map((bundle.evaluation?.frames ?? []).map(f=>[f.id,f]));
  diagnostics = new Map();
  if (!live) {
    const response = await fetch('/data/diagnostics.json');
    if (response.ok) {
      const report = await response.json();
      diagnostics = new Map(Object.entries(report.frames));
      bundle.geometryMetrics = report.metrics;
    }
    const cosplace = await fetch('/data/cosplace.json');
    if (cosplace.ok) bundle.cosplace = await cosplace.json();
  } else {
    bundle.frames = [];
    truth.clear();
  }
  selectedNode = bundle.map.nodes[0].id;
  goal = bundle.goal;
  for (const name of ['goal','node-select']) for (const n of bundle.map.nodes) el($(name),'option',n.id).value=n.id;
  $('goal').value = goal;
  $('goal').onchange = e=>{ goal=e.target.value; render(); };
  $('node-select').onchange = e=>selectNode(e.target.value,null);
  $('inliers-only').onchange = ()=>renderGeometry(bundle.frames[index]);
  $('cosine-threshold').value = bundle.map.visual_threshold;
  $('cosine-threshold').oninput = render;
  $('layers').onclick = e=>{
    if (!e.target.dataset.layer) return;
    layer=e.target.dataset.layer;
    for (const b of $('layers').querySelectorAll('button')) b.setAttribute('aria-pressed',String(b===e.target));
    render();
  };
  if (!live && truth.size) {
    const toggle=el($('layers'),'button','Ground truth');
    toggle.setAttribute('aria-pressed','false');
    toggle.onclick=()=>{ showTruth=!showTruth; toggle.setAttribute('aria-pressed',String(showTruth)); render(); };
  }
  $('seek').oninput=e=>{ if(live) livePaused=true; seek(Number(e.target.value)); };
  $('prev').onclick=()=>{ if(live) livePaused=true; seek(index-1); };
  $('next').onclick=()=>{ if(live) livePaused=true; seek(index+1); };
  $('speed').disabled = live;
  $('speed').onchange = ()=>{ if(timer!==undefined){clearTimeout(timer);schedule();} };
  $('play').disabled = $('export').disabled = false;
  $('play').onclick=()=>{
    if (live) {
      livePaused=!livePaused;
      $('play').textContent=livePaused?'▶ В эфир':'Ⅱ Пауза';
      if(!livePaused) seek(bundle.frames.length-1);
    } else if (timer!==undefined) stop();
    else {
      if (index>=bundle.frames.length-1) seek(0);
      $('play').textContent='Ⅱ Пауза'; schedule();
    }
  };
  $('scene').textContent=bundle.scene;
  $('dataset-info').textContent=`${bundle.model} · ${bundle.references.length} эталонов · ${bundle.map.nodes.length} места`;
  if (live) {
    $('mode-link').href=location.pathname;
    $('mode-link').textContent='К записи ↗';
    $('mode').textContent='Подключение ROS';
    $('play').textContent='Ⅱ Пауза';
    const feed = new EventSource('/api/live');
    let sourceSession;
    feed.onopen=()=>{ $('mode').textContent='Ожидание RGB'; $('error').hidden=true; };
    feed.onerror=()=>{ $('mode').textContent='Нет связи с ROS'; };
    feed.onmessage=e=>{
      const packet=JSON.parse(e.data);
      if (sourceSession !== packet.session) {
        bundle.frames = [];
        diagnostics.clear();
        index = 0;
        sourceSession = packet.session;
      }
      $('mode').textContent=packet.source;
      bundle.frames.push(packet.frame);
      if (packet.diagnostics) diagnostics.set(packet.frame.id,packet.diagnostics);
      if (bundle.frames.length>300) {
        diagnostics.delete(bundle.frames.shift().id);
        index=Math.max(0,index-1);
      }
      if (!livePaused) seek(bundle.frames.length-1); else render();
    };
  }
  render();
}
start().catch(error=>{ $('error').hidden=false; $('error').textContent=error.message; console.error(error); });
