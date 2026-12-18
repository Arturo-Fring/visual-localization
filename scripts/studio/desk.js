"use strict";
const $ = (id) => document.getElementById(id);
const map = $("map"),
  ctx = map.getContext("2d");
const labels = {
  joint: "Replica · локальные опоры",
  "joint-office": "Office · локальные опоры",
  survey: "Replica · один проход",
  replica: "Replica · стерео",
  office: "Office · стерео",
  dust: "Dust II · Court",
  "replica-d": "Replica · RGB-D",
  "office-d": "Office · RGB-D",
  "replica-m": "Replica · SfM",
};
const advice = {
  info: "Щелчок по карте покажет допуск, место и соседей.",
  photo: "Выберите камеру, затем точку на её снимке.",
  a: "Выберите центр платформы в начале пути.",
  b: "Выберите центр платформы в конце пути.",
  add: "Добавьте препятствие в клетке или контуре.",
  remove: "Уберите препятствие в клетке или контуре.",
  pass: "Разрешите участок только после проверки.",
  block: "Отметьте участок, который нужно исключить.",
};
let key = new URLSearchParams(location.search).get("key") || "replica",
  name = "base";
let conflicts = [];
if (new URLSearchParams(location.search).get("review") === "1") $("layer").value = "control";
let state,
  bg,
  overlay,
  scale,
  dx,
  dy,
  mode = "info",
  pending = [],
  patch = [],
  ends,
  dirty = false,
  historyEdits = [];
let pointer,
  marked,
  probe,
  active = -1,
  loading = 0;
function message(s, bad = false) {
  $("status").textContent = s;
  $("status").classList.toggle("err", bad);
}
window.onunhandledrejection = (e) => message(e.reason.message, true);
function url(route, options = {}) {
  return "/" + route + "?" + new URLSearchParams({ key, ...options });
}
async function api(route, options = {}, body) {
  const res = await fetch(
    url(route, options),
    body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {},
  );
  const data = await res.json();
  if (!res.ok) throw Error(data);
  return data;
}
async function image(src) {
  const im = new Image();
  im.src = src;
  await im.decode();
  return im;
}
function options(id, values, value, fmt = (v) => v) {
  $(id).replaceChildren(...values.map((v) => new Option(fmt(v), v)));
  $(id).value = value;
}
function change() {
  dirty = true;
  message("Есть изменения · требуется расчёт");
}
function fit() {
  if (!state) return;
  const [w, h] = state.shape;
  scale = Math.min((map.clientWidth - 48) / w, (map.clientHeight - 64) / h);
  dx = (map.clientWidth - w * scale) / 2;
  dy = (map.clientHeight - h * scale) / 2;
  draw();
}
const project = ([i, j]) => [
  dx + (i + 0.5) * scale,
  dy + (state.shape[1] - j - 0.5) * scale,
];
const cell = (x, y) => [
  Math.floor((x - dx) / scale),
  state.shape[1] - 1 - Math.floor((y - dy) / scale),
];
function stroke(points, col, width, fill = false) {
  if (!points.length) return;
  ctx.beginPath();
  for (const p of points) ctx.lineTo(...project(p));
  if (fill) {
    ctx.closePath();
    ctx.fillStyle = col + "44";
    ctx.fill();
  }
  ctx.lineWidth = width;
  ctx.strokeStyle = col;
  ctx.stroke();
}
function dot(point, col, r, text) {
  const [x, y] = project(point);
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.fillStyle = col;
  ctx.fill();
  ctx.strokeStyle = "#102030";
  ctx.lineWidth = 1;
  ctx.stroke();
  if (text) {
    ctx.font = "bold 12px system-ui";
    ctx.textAlign = "center";
    ctx.fillStyle = "#0a1823";
    ctx.fillText(text, x, y + 4);
  }
}
function draw() {
  if (!state || !bg) return;
  const [w, h] = state.shape;
  ctx.clearRect(0, 0, map.clientWidth, map.clientHeight);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(bg, dx, dy, w * scale, h * scale);
  ctx.imageSmoothingEnabled = false;
  if (overlay) {
    ctx.globalAlpha = +$("alpha").value;
    ctx.drawImage(overlay, dx, dy, w * scale, h * scale);
    ctx.globalAlpha = 1;
  }
  if ($("graph").checked) {
    state.edges.forEach(([u, v], k) => {
      const [, i, j, x, y] = state.portals[k],
        q = [(i + x) / 2, (j + y) / 2];
      stroke([state.centers[u], q, state.centers[v]], "#60ceff", 2);
      dot(q, "#ffc24a", 3);
    });
    state.centers.forEach((p, i) => {
      const label = state.centers.length < 28 || scale > 4;
      dot(p, "#e2f5ff", label ? 12 : 3, label ? String(i) : null);
    });
  }
  if ($("path").checked) {
    stroke(state.path, "#00342c", 5);
    stroke(state.path, "#53ffbc", 2.5);
    for (const p of conflicts) dot(p, "#ff5364", 3);
    ends.forEach((p, i) =>
      dot(p, i ? "#ffc14d" : "#62ffcc", 12, i ? "B" : "A"),
    );
  }
  if ($("cams").checked) {
    state.cams.forEach(([x, y], i) => {
      const [u, v] = state.axis[i];
      stroke(
        [
          [x, y],
          [x + 5 * u, y + 5 * v],
        ],
        "#fac34f",
        1,
      );
      dot([x, y], "#faf8f1", 2.5);
    });
    if (active >= 0) dot(state.cams[active], "#ff606b", 6);
  }
  for (const p of patch) {
    if (!dirty && ["add", "remove"].includes(p.action)) continue;
    if ($("layer").value === "original_obs") continue;
    const color = {pass:"#49c1ff", block:"#ff5364", add:"#ffc548", remove:"#49c1ff"}[p.action];
    if (p.cells.length === 1) dot(p.cells[0], color, 3);
    else stroke(p.cells, color, 1.5, true);
  }
  if (pending.length) {
    stroke(pending, "#fff", 2);
    pending.forEach((q) => dot(q, "#fff", 4));
  }
  if (marked) {
    const [x, y] = project(marked);
    for (const [cells, color] of [[probe.unknown, "#78baff99"], [probe.hits, "#ff174e"]]) {
      ctx.fillStyle = color;
      for (const q of cells) {
        const [u, v] = project(q);
        ctx.fillRect(u-scale/2, v-scale/2, scale, scale);
      }
    }
    ctx.save();
    ctx.strokeStyle = "#ffd145";
    ctx.lineWidth = 2;
    for (const radius of [probe.half, probe.k + 0.5]) {
      const r = radius * scale;
      ctx.strokeRect(x-r, y-r, 2*r, 2*r);
      ctx.setLineDash([4, 3]);
    }
    ctx.restore();
    dot(marked, "#ffd145", 3);
  }
  const unit =
    [0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20].find(
      (x) => (x * scale) / state.cell > 45,
    ) || 20;
  ctx.fillStyle = "#0e1821e0";
  ctx.fillRect(map.clientWidth - 156, 10, 145, 35);
  ctx.fillStyle = "#fff";
  ctx.fillRect(map.clientWidth - 142, 34, (unit * scale) / state.cell, 2);
  ctx.font = "12px system-ui";
  ctx.textAlign = "left";
  ctx.fillText(unit + " м", map.clientWidth - 142, 29);
}
async function layers() {
  const id = ++loading,
    layer = $("layer").value;
  const [back, over, review] = await Promise.all([
    image(url($("bg").value + ".jpg")),
    layer ? image(url("overlay", { name, layer })) : null,
    layer === "control" ? api("review", { name }) : null,
  ]);
  if (id !== loading) return;
  conflicts = review?.bad || [];
  $("review").hidden = !review;
  if (review) {
    $("review").textContent = review.n
      ? "Контроль сохранённого пути · вне допуска " + conflicts.length + " из " + review.n +
        " проб" + (conflicts.length ? ". Первая [" + conflicts[0].join(", ") + "]" : "") +
        ". Порог симулятора 0,45 м фиксирован для всех профилей."
      : "Нет пути для проверки.";
  }
  bg = back;
  overlay = over;
  const pairs = {
    control: [["совпадение допуска", "#2dc99e"], ["вне контроля 45 см", "#ff5364"]],
    mask: [
      ["доступно", "#2dc99e"],
      ["правка +", "#49c1ff"],
      ["правка −", "#ff5364"],
    ],
    original_obs: [["авто", "#f8425c"]],
    obstacle: [["авто", "#f8425c"], ["добавлено", "#ffc548"], ["снято", "#49c1ff"]],
    support: [["измерено", "#2dc99e"], ["интерполяция", "#ffc24a"], ["нет опоры", "#526077"]],
    slope: [["0°", "#2dc99e"], ["порог профиля", "#ff5364"]],
    residual: [["0 мм", "#2dc99e"], ["порог профиля", "#ff5364"]],
    margin: [["граница", "#2dc99e"], ["≥ 0,5 м", "#49c1ff"]],
    reason: state.legend.map(([t, c]) => [t, "rgb(" + c + ")"]),
    labels: [
      ["места", "#eab04d"],
      ["границы", "#fff"],
    ],
    parents: [
      ["области", "#eab04d"],
      ["границы", "#fff"],
    ],
    diff: [
      ["добавлено", "#49c1ff"],
      ["убрано", "#ff5364"],
    ],
  };
  let items = pairs[layer] || [];
  if ($("graph").checked)
    items = [...items, ["контакт", "#ffc24a"], ["связь", "#60ceff"]];
  if ($("path").checked) items = [...items, ["путь", "#53ffbc"]];
  $("legend").innerHTML = items
    .map(
      ([t, c]) => '<span><i style="background:' + c + '"></i>' + t + "</span>",
    )
    .join("");
  draw();
}
async function load(k, n, reset) {
  message("Загрузка…");
  const enabled = ["replica", "office"].includes(k);
  $("layer").querySelector('[value="control"]').disabled = !enabled;
  if (!enabled && $("layer").value === "control") $("layer").value = "mask";
  key = k;
  name = n;
  const data = await api("state", { name });
  state = data;
  options("scene", data.builds, key, (v) => labels[v]);
  options(
    "version",
    data.versions,
    name,
    (v) => ({ base: "База", small: "Сторона 60 см" })[v] || v,
  );
  history.replaceState(null, "", url("", { name, review: Number($("layer").value === "control") }));
  const c = state.config;
  ends = structuredClone(c.ends);
  patch = structuredClone(state.patch.polygons);
  dirty = false;
  pending = [];
  historyEdits = [];
  hide();
  choose("info");
  $("params").innerHTML = Object.entries(state.params)
    .map(
      ([id, [t, , min, max, step]]) =>
        "<label>" +
        t +
        '<input required type="number" id="' +
        id +
        '" min="' +
        min +
        '" max="' +
        max +
        '" step="' +
        step +
        '" value="' +
        c.parameters[id] +
        '"></label>',
    )
    .join("");
  const rows = {
    area: "Площадь, м²",
    parts: "Компоненты",
    parents: "Области",
    places: "Места",
    edges: "Связи",
    radius: "Полусторона*, м",
    length: "Путь, м",
  };
  $("stats").innerHTML =
    "<tr><th>Метрика</th><th>База</th><th>Версия</th></tr>" +
    Object.entries(rows)
      .map(
        ([id, t]) =>
          "<tr><td>" +
          t +
          "</td><td>" +
          (state.base[id] ?? "—") +
          "</td><td>" +
          (c.stats[id] ?? "—") +
          "</td></tr>",
      )
      .join("");
  $("route").textContent =
    "* С запасом и округлением вверх. " + c.stats.status + ".";
  $("sequence").textContent = data.names.map((x) => "M" + x).join(" → ");
  const command = {
    joint: "bash scripts/survey_lab/joint/run.sh map apartment_0",
    "joint-office": "bash scripts/survey_lab/joint/run.sh map office",
    survey: "bash scripts/survey_lab/run.sh route",
  }[key] || "bash scripts/studio/run.sh show " + key;
  $("cmd").textContent = command + " " + name;
  if (reset) fit();
  await layers();
  message("Контуров в версии · " + patch.length);
}
function choose(next) {
  if (pending.length && mode !== next)
    return message("Замкните контур или нажмите Esc", true);
  mode = next;
  document
    .querySelectorAll("[data-mode]")
    .forEach((b) => b.classList.toggle("on", b.dataset.mode === mode));
  $("help").textContent =
    advice[mode] +
    " " +
    (["pass", "block", "add", "remove"].includes(mode)
      ? "Щёлкайте по вершинам. Esc сбрасывает контур."
      : "Колесо меняет масштаб. Перетаскивание сдвигает карту.");
  if (mode === "photo") $("cams").checked = true;
  const single = ["add", "remove"].includes(mode) && pending.length === 1;
  $("close").textContent = single ? "Одна клетка" : "Замкнуть";
  $("close").disabled = !single && pending.length < 3;
  draw();
}
function hide() {
  active = -1;
  marked = null;
  $("detail").hidden = true;
  $("photo").hidden = true;
  $("links").replaceChildren();
  draw();
}
function detail(t, info) {
  $("detail").hidden = false;
  $("title").textContent = t;
  $("info").textContent = info;
  $("links").replaceChildren();
  document.querySelector("aside").scrollTop = 0;
}
async function camera(index, row) {
  const v = await api("observe", row == null ? { index } : { index, row }),
    im = await image(url("photo", { index }));
  active = index;
  draw();
  detail(
    "Снимок " + v.frame,
    v.rows.length +
      " наблюдений · XYZ, м " +
      v.xyz.map((x) => x.toFixed(2)).join(" / "),
  );
  const photo = $("photo"),
    p = photo.getContext("2d");
  photo.hidden = false;
  p.drawImage(im, 0, 0);
  v.uv.forEach(([x, y], j) => {
    const match = v.rows[j] === row;
    p.beginPath();
    p.arc(x, y, match ? 9 : 4, 0, Math.PI * 2);
    p.strokeStyle = match ? "#ff5379" : "#60ffb0";
    p.lineWidth = match ? 5 : 2;
    p.stroke();
  });
  photo.onclick = (e) => {
    const x = (e.offsetX * 480) / photo.clientWidth,
      y = (e.offsetY * 360) / photo.clientHeight;
    const j = nearest(v.uv, x, y);
    if (j >= 0) camera(index, v.rows[j]);
  };
  if (v.links) {
    $("links").textContent =
      "Трек " +
      v.track +
      " · XYZ, м " +
      v.point.map((x) => x.toFixed(2)).join(" / ") +
      " · Снимки ";
    for (const [j, id, r] of v.links) {
      const b = document.createElement("button");
      b.textContent = id;
      b.disabled = j === index;
      b.onclick = () => camera(j, r);
      $("links").append(b);
    }
  }
}
function nearest(rows, x, y) {
  let id = -1,
    d = Infinity;
  rows.forEach(([a, b], i) => {
    const r = (a - x) ** 2 + (b - y) ** 2;
    if (r < d) {
      d = r;
      id = i;
    }
  });
  return id;
}
function remember() {
  historyEdits.push(structuredClone({ ends, patch }));
}
async function pick(q) {
  const [x, y] = q;
  if (!q.every((n, i) => n >= 0 && n < state.shape[i])) return;
  hide();
  if (mode === "info") {
    const review = $("layer").value === "control";
    const v = await api("inspect", { name, x, y, review: Number(review) });
    marked = q;
    probe = v;
    detail(
      (v.place < 0 ? "Вне мест" : "M" + v.place + " · область " + v.region) +
        (v.allowed ? " · допуск" : " · запрет"),
      (dirty ? "До пересчёта. " : "") +
        `[${x}, ${y}] · ` +
        v.reason +
        (review ? " · просвет в симуляторе " + (v.reference_m ?? "вне сетки") + " м" : "") +
        (v.edit ? " · ручная правка" : "") +
        ". Высота " +
        (v.floor ?? "—") +
        " м, уклон " +
        v.slope +
        "°, неровность " +
        v.mm +
        " мм. Запас центра " +
        v.margin +
        " м. Контур — корпус, пунктир — проверяемые клетки. " +
        `Без опоры (голубые) — ${v.unknown.length}${v.outside ? ", край карты" : ""}. ` +
        `Препятствия (красные) — ${v.hits.length} ` +
        v.hits.slice(0, 8).map(q => "[" + q.join(", ") + "]").join(" ") +
        (v.hits.length > 8 ? "…" : ""),
    );
    if (v.links.length)
      $("links").textContent =
        "Связи и запас в контакте · " +
        v.links.map(([id, m]) => "M" + id + " (" + m + " м)").join(", ");
  } else if (mode === "photo") {
    await camera(nearest(state.cams, x, y));
  } else if (mode === "a" || mode === "b") {
    remember();
    ends[mode === "a" ? 0 : 1] = q;
    $("path").checked = true;
    change();
    choose("info");
  } else {
    pending.push(q);
    change();
    choose(mode);
  }
  draw();
}
map.onpointerdown = (e) => {
  map.setPointerCapture(e.pointerId);
  pointer = { x: e.offsetX, y: e.offsetY, dx, dy, moved: false };
};
map.onpointermove = (e) => {
  const x = e.offsetX,
    y = e.offsetY;
  if (
    pointer &&
    (pointer.moved || Math.hypot(x - pointer.x, y - pointer.y) > 3)
  ) {
    pointer.moved = true;
    dx = pointer.dx + x - pointer.x;
    dy = pointer.dy + y - pointer.y;
    draw();
  }
  const q = cell(x, y);
  $("pos").textContent =
    q.join(", ") +
    "  ·  " +
    q.map((v, i) => (state.origin[i] + state.cell * v).toFixed(2)).join(" / ") +
    " м";
};
map.onpointerup = (e) => {
  if (pointer && !pointer.moved) pick(cell(e.offsetX, e.offsetY));
  pointer = null;
};
map.onpointercancel = () => {
  pointer = null;
};
map.onwheel = (e) => {
  e.preventDefault();
  const next = Math.min(
    90,
    Math.max(0.15, scale * Math.exp(-e.deltaY * 0.0012)),
  );
  dx = e.offsetX - ((e.offsetX - dx) * next) / scale;
  dy = e.offsetY - ((e.offsetY - dy) * next) / scale;
  scale = next;
  draw();
};
$("close").onclick = () => {
  remember();
  patch.push({ action: mode, cells: pending });
  pending = [];
  choose("info");
  change();
};
$("undo").onclick = () => {
  if (pending.length) pending.pop();
  else if (historyEdits.length) ({ ends, patch } = historyEdits.pop());
  else if (patch.length) patch.pop();
  else return;
  choose(mode);
  change();
};
function payload() {
  if (pending.length) throw Error("Замкните контур или нажмите Esc");
  const parameters = Object.fromEntries(
    Object.keys(state.params).map((id) => [id, $(id).valueAsNumber]),
  );
  return {
    key,
    signature: state.config.signature,
    parameters,
    polygons: patch,
    ends,
  };
}
$("form").onsubmit = async (e) => {
  e.preventDefault();
  $("apply").disabled = true;
  try {
    message("Пересчёт…");
    const answer = await api("build", {}, payload());
    await load(key, answer.name, false);
  } finally {
    $("apply").disabled = false;
  }
};
$("save").onclick = async () => {
  if (!$("form").reportValidity()) return;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob([JSON.stringify(payload(), null, 2)], {
      type: "application/json",
    }),
  );
  a.download = key + "-" + name + ".json";
  a.click();
  URL.revokeObjectURL(a.href);
};
$("form").oninput = change;
function switchTo(k, n) {
  if (!dirty || confirm("Отбросить несохранённые изменения?"))
    load(k, n, k !== key);
  else {
    $("version").value = name;
    $("scene").value = key;
  }
}
$("scene").onchange = (e) => switchTo(e.target.value, "base");
$("version").onchange = (e) => switchTo(key, e.target.value);
$("fit").onclick = fit;
$("hide").onclick = hide;
$("alpha").oninput = draw;
for (const id of ["layer", "bg", "graph", "path", "cams"])
  $(id).onchange = layers;
document
  .querySelectorAll("[data-mode]")
  .forEach((b) => (b.onclick = () => choose(b.dataset.mode)));
window.onkeydown = (e) => {
  if (e.key === "Escape") {
    pending = [];
    choose("info");
    hide();
  }
};
new ResizeObserver(() => {
  const dpi = devicePixelRatio;
  map.width = Math.round(map.clientWidth * dpi);
  map.height = Math.round(map.clientHeight * dpi);
  ctx.setTransform(dpi, 0, 0, dpi, 0, 0);
  fit();
}).observe($("space"));
load(key, new URLSearchParams(location.search).get("name") || "base", true);
