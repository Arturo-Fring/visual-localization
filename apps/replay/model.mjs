export function findRoute(map, start, goal) {
  const adjacent = new Map(map.nodes.map(node => [node.id, []]));
  const missing = {nodes: [], length: null};
  if (!adjacent.has(start) || !adjacent.has(goal)) return missing;
  for (const edge of map.edges) {
    if (!Number.isFinite(edge.length_m) || edge.length_m < 0 || !adjacent.has(edge.source) || !adjacent.has(edge.target)) continue;
    adjacent.get(edge.source).push([edge.target, edge.length_m]);
    if (edge.directed !== true) adjacent.get(edge.target).push([edge.source, edge.length_m]);
  }
  const pending = new Set(adjacent.keys());
  const distance = new Map([[start, 0]]);
  const parent = new Map();
  while (pending.size) {
    let nearest;
    let best = Infinity;
    for (const id of pending) {
      if ((distance.get(id) ?? Infinity) < best) { nearest = id; best = distance.get(id); }
    }
    if (nearest === undefined) break;
    if (nearest === goal) {
      const nodes = [goal];
      while (parent.has(nodes[0])) nodes.unshift(parent.get(nodes[0]));
      return {nodes, length: best};
    }
    pending.delete(nearest);
    for (const [next, cost] of adjacent.get(nearest)) {
      if (pending.has(next) && best + cost < (distance.get(next) ?? Infinity)) {
        distance.set(next, best + cost);
        parent.set(next, nearest);
      }
    }
  }
  return missing;
}

export function projectMap(points, width, height) {
  const xs = points.map(p => p.x).filter(Number.isFinite);
  const ys = points.map(p => p.y).filter(Number.isFinite);
  const xmin = xs.length ? Math.min(...xs) : 0, xmax = xs.length ? Math.max(...xs) : 1;
  const ymin = ys.length ? Math.min(...ys) : 0, ymax = ys.length ? Math.max(...ys) : 1;
  const scale = Math.min((width-130)/Math.max(xmax-xmin,1), (height-105)/Math.max(ymax-ymin,1));
  const cx = (xmin+xmax)/2, cy = (ymin+ymax)/2;
  return {scale, cx, cy, x:x => width/2+(x-cx)*scale, y:y => height/2-(y-cy)*scale};
}

export function colorRange(points) {
  const depths = points.map(p => p[2]).filter(z => Number.isFinite(z) && z > 0);
  return depths.length ? [Math.min(...depths), Math.max(...depths)] : [];
}
