import { strict as assert } from 'node:assert';
import { test } from 'node:test';
import { findRoute, projectMap, colorRange } from './model.mjs';

test('shortest route stays on physical edges even when visual graph supplies a shortcut', () => {
  const map = {nodes: ['a','b','c','d'].map(id => ({id})), edges: [
    {source:'b', target:'a', length_m:2}, {source:'b', target:'c', length_m:1},
    {source:'a', target:'c', length_m:7}], visual_edges:[{source:'a',target:'c',score:1}]};
  assert.deepEqual(findRoute(map,'a','c'), {nodes:['a','b','c'],length:3});
  assert.deepEqual(findRoute(map,'c','c'), {nodes:['c'],length:0});
  assert.deepEqual(findRoute(map,'unknown','a'), {nodes:[],length:null});
  assert.deepEqual(findRoute(map,'c','d'), {nodes:[],length:null});
});

test('metric projection uses equal scale and positive y goes up', () => {
  const p = projectMap([{x:-4,y:-1},{x:4,y:1}], 640, 320);
  assert.equal(p.x(1)-p.x(0),p.y(0)-p.y(1));
  assert.ok(p.x(-4)>0 && p.x(4)<640 && p.y(-1)<320 && p.y(1)>0);
  assert.ok(Number.isFinite(projectMap([{x:1,y:1}],640,320).x(1)));
});

test('depth limits use only finite positive optical depths', () => {
  assert.deepEqual(colorRange([[1,2,-1],[0,2,4],[1,1,1],[1,1,NaN]]),[1,4]);
  assert.deepEqual(colorRange([]),[]);
});
