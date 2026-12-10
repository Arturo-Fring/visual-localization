import {projectMap} from './model.mjs';

const ns = 'http://www.w3.org/2000/svg';
export const ink = '#213b32', green = '#187759', orange = '#ba5724', slate = '#667e71', violet = '#685982';
export const decimal = (n, digits=2) => Number.isFinite(n) ? n.toLocaleString('ru-RU',{minimumFractionDigits:digits,maximumFractionDigits:digits}) : '—';
export const layerNames = {physical:'Физические переходы',references:'Эталонные наблюдения',visual:'Визуальное сходство',overlap:'Геометрическое перекрытие'};
export function svg(parent, name, attrs = {}, text) {
  const el = document.createElementNS(ns,name);
  for (const [k,v] of Object.entries(attrs)) el.setAttribute(k,String(v));
  if (text !== undefined) el.textContent = text;
  parent.append(el);
  return el;
}
export function label(parent,x,y,text,attrs={}) {
  return svg(parent,'text',{x,y,fill:ink,'font-size':13,'font-family':'DejaVu Sans, Arial, sans-serif',...attrs},text);
}
function pick(group, action, text) {
  group.setAttribute('role','button');group.setAttribute('tabindex','0');group.setAttribute('aria-label',text);
  group.style.cursor='pointer';svg(group,'title',{},text);group.addEventListener('click',action);
  group.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();action();}});
}
function line(parent,x1,y1,x2,y2,stroke,width=1,extra={}) {
  return svg(parent,'line',{x1,y1,x2,y2,stroke,'stroke-width':width,...extra});
}
function metricGrid(root,p,w,h) {
  const options=[.01,.02,.05,.1,.2,.5,1,2,5,10,20,50,100];
  const step = options.find(s=>s*p.scale>=43) ?? 100;
  const left = p.cx - w/(2*p.scale), right = p.cx + w/(2*p.scale);
  const bottom = p.cy - h/(2*p.scale), top = p.cy + h/(2*p.scale);
  for(let n=Math.ceil(left/step); n<=Math.floor(right/step); n++){
    const pos = p.x(n*step);line(root,pos,0,pos,h,'#dfe5dc');
    if(pos>38 && pos<w-40)label(root,pos,h-8,decimal(n*step,step>=1?0:1),{'text-anchor':'middle','font-size':10,fill:slate});
  }
  for(let n=Math.ceil(bottom/step); n<=Math.floor(top/step); n++){
    const pos=p.y(n*step);line(root,0,pos,w,pos,'#dfe5dc');
    if(pos>30 && pos<h-25)label(root,6,pos-3,decimal(n*step,step>=1?0:1),{'font-size':10,fill:slate});
  }
  label(root,w-6,h-8,'X, м',{'text-anchor':'end','font-size':12,fill:slate});label(root,7,17,'Y, м',{'font-size':12,fill:slate});
}
function overlapDiagram(root, bundle, selectedRef, select) {
  const overlap = bundle.map.overlap;
  if (!overlap) {label(root,370,180,'Данные о перекрытии отсутствуют',{'text-anchor':'middle'});return;}
  const groups=bundle.map.nodes.map(n=>({id:n.id,refs:bundle.references.filter(r=>r.node===n.id)}));
  const columns=Math.ceil(Math.sqrt(groups.length*2));
  const rows=Math.ceil(groups.length/columns), cw=740/columns, ch=350/rows;
  const size=Math.min(cw*.32,ch*.31,80), positions=new Map();
  for(const [index,group] of groups.entries()){
    const cx=(index%columns+.5)*cw, cy=(Math.floor(index/columns)+.5)*ch;
    svg(root,'circle',{cx,cy,r:size,stroke:'#d5dfd4',fill:'none','stroke-dasharray':'3 4'});
    group.refs.forEach((ref,i)=>{const a=Number.isFinite(ref.yaw)?ref.yaw:2*Math.PI*i/group.refs.length;positions.set(ref.id,{x:cx+size*Math.cos(a),y:cy-size*Math.sin(a),ref});});
    label(root,cx,cy+size+27,group.id,{'text-anchor':'middle','font-weight':640});
  }
  for (const e of overlap.edges) {
    const a=positions.get(e.source), b=positions.get(e.target);if(!a||!b)continue;
    const focus=e.source===selectedRef||e.target===selectedRef;
    const l=line(root,a.x,a.y,b.x,b.y,focus?violet:'#a8b6a8',focus?2.8:1,{'stroke-opacity':focus?1:.62});
    svg(l,'title',{},`${e.source} ↔ ${e.target} · IoU ${decimal(e.iou,3)}`);
  }
  const chosen=new Set(overlap.selected);
  for(const [id,p] of positions){
    const g=svg(root,'g');pick(g,()=>select(p.ref.node,id),`${id} · ${p.ref.node}`);
    if(id===selectedRef)svg(g,'circle',{cx:p.x,cy:p.y,r:10,fill:'none',stroke:orange,'stroke-width':2});
    svg(g,'circle',{cx:p.x,cy:p.y,r:6,fill:chosen.has(id)?violet:'#f7f9f4',stroke:chosen.has(id)?violet:slate,'stroke-width':1.8});
  }
}
export function drawMap(root,{bundle,layer,frame,selectedNode,selectedRef,route,select,truth=[],history=[]}) {
  root.replaceChildren();svg(root,'title',{},`${bundle.scene} · ${layerNames[layer]}`);
  svg(root,'rect',{x:0,y:0,width:740,height:350,fill:'#f7f9f4'});
  if(layer==='overlap'){overlapDiagram(root,bundle,selectedRef,select);return;}
  const map=bundle.map, bounds=map.nodes.flatMap(n=>Array.isArray(n.bounds_xy)?[{x:n.bounds_xy[0],y:n.bounds_xy[1]},{x:n.bounds_xy[2],y:n.bounds_xy[3]}]:[]);
  const p=projectMap([...map.nodes,...bounds,...truth.filter(t=>Number.isFinite(t.x)&&Number.isFinite(t.y)),...bundle.references.filter(r=>Number.isFinite(r.x)&&Number.isFinite(r.y))],740,350);
  const nodes=new Map(map.nodes.map(n=>[n.id,n]));metricGrid(root,p,740,350);
  for(const n of map.nodes) {
    if(n.bounds_xy?.length!==4)continue;const [left,bottom,right,top]=n.bounds_xy;
    svg(root,'rect',{x:p.x(left),y:p.y(top),width:(right-left)*p.scale,height:(top-bottom)*p.scale,fill:'#e5ede2','fill-opacity':.6,stroke:'#b9cab9','stroke-dasharray':'4 4'});
  }
  const edges=layer==='physical'?map.edges:layer==='visual'?(map.visual_edges||[]):[];
  for(const e of edges){
    const a=nodes.get(e.source),b=nodes.get(e.target);if(!a||!b)continue;
    const active=layer==='physical'&&route.nodes.some((id,i)=>i>0&&((id===e.source&&route.nodes[i-1]===e.target)||(id===e.target&&route.nodes[i-1]===e.source)));
    const l=line(root,p.x(a.x),p.y(a.y),p.x(b.x),p.y(b.y),active?green:layer==='physical'?slate:violet,active?5:3,{'stroke-linecap':'round'});
    svg(l,'title',{},`${e.source} ↔ ${e.target} · ${layer==='physical'?decimal(e.length_m)+' м':'cosine '+decimal(e.score,3)}`);
  }
  if (layer === 'physical') {
    for (let i=1; i<history.length; i++) {
      const a=nodes.get(history[i-1]), b=nodes.get(history[i]);
      if (a && b && a !== b) line(root,p.x(a.x),p.y(a.y)+7,p.x(b.x),p.y(b.y)+7,green,1.3,{'stroke-dasharray':'3 4','stroke-opacity':0.55});
    }
  }
  const positions=truth.filter(t=>Number.isFinite(t.x)&&Number.isFinite(t.y));
  if (positions.length) {
    svg(root,'polyline',{points:positions.map(t=>[p.x(t.x),p.y(t.y)].join(',')).join(' '),
                        fill:'none',stroke:'#276b9a','stroke-width':2,'stroke-dasharray':'2 4'});
    const t=positions.at(-1);
    svg(root,'circle',{cx:p.x(t.x),cy:p.y(t.y),r:5,fill:'#276b9a',stroke:'white','stroke-width':1.3});
  }
  if(layer==='references') {
    for(const r of bundle.references){
      if(![r.x,r.y,r.yaw].every(Number.isFinite))continue;
      const x=p.x(r.x),y=p.y(r.y),len=25,dx=Math.cos(r.yaw),dy=-Math.sin(r.yaw),tip=[x+len*dx,y+len*dy];
      const color=r.id===selectedRef?orange:violet;
      const g=svg(root,'g');pick(g,()=>select(r.node,r.id),`${r.id} · ${decimal(r.yaw*180/Math.PI,0)}°`);
      line(g,x,y,...tip,color,r.id===selectedRef?3:1.6);svg(g,'circle',{cx:tip[0],cy:tip[1],r:6,fill:color,'fill-opacity':.9,stroke:'white','stroke-width':1.5});
    }
  }
  for(const n of map.nodes){
    const x=p.x(n.x),y=p.y(n.y),g=svg(root,'g');pick(g,()=>select(n.id,null),`Узел ${n.id}`);
    if(n.id===selectedNode)svg(g,'circle',{cx:x,cy:y,r:13,stroke:orange,'stroke-width':1.5,fill:'none'});
    svg(g,'circle',{cx:x,cy:y,r:7,stroke:'white','stroke-width':2,fill:n.id===frame?.tracker.node?green:ink});
    label(g,x,y-(layer==='references'?36:18),n.id,{'text-anchor':'middle','font-size':14,'font-weight':650,'paint-order':'stroke',stroke:'#f7f9f4','stroke-width':4,'stroke-linejoin':'round'});
  }
}

export function downloadMap(original, {bundle,frame,layer,caption,legend}) {
  const output=document.createElementNS(ns,'svg');
  output.setAttribute('width','900');output.setAttribute('height','542');output.setAttribute('viewBox','0 0 900 542');
  svg(output,'title',{},`${bundle.scene} · ${layerNames[layer]}`);
  svg(output,'desc',{},caption);svg(output,'rect',{width:900,height:542,fill:'#fff'});
  label(output,30,38,`${bundle.scene} · ${layerNames[layer]}`,{'font-size':24,'font-weight':650});
  label(output,30,63,`${bundle.model}   |   ${frame?.id ?? 'ожидание кадра'}   |   t = ${decimal(frame?.t)} с`,{fill:slate});
  const chart=original.cloneNode(true);chart.setAttribute('x','25');chart.setAttribute('y','80');chart.setAttribute('width','850');chart.setAttribute('height','402');
  chart.removeAttribute('id');for(const e of chart.querySelectorAll('[tabindex]')){e.removeAttribute('tabindex');e.removeAttribute('role');e.removeAttribute('style');}output.append(chart);
  let x=30;for(const [title,color] of legend){svg(output,'circle',{cx:x+4,cy:505,r:4,fill:color});label(output,x+14,509,title,{'font-size':12});x+=title.length*7+35;}
  const blob=new Blob([new XMLSerializer().serializeToString(output)],{type:'image/svg+xml;charset=utf-8'});
  const url=URL.createObjectURL(blob), a=document.createElement('a');a.href=url;a.download=`${bundle.scene}-${layer}-${frame?.id??'map'}.svg`.replace(/[^\p{L}\p{N}._-]/gu,'-');a.click();setTimeout(()=>URL.revokeObjectURL(url),2000);
}
