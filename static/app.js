// Slider definitions: [label, min, max, step, default]
const size = (d) => ({ size: ["Filter size", 3, 9, 2, d] });
const d0 = (d) => ({ d0: ["Cutoff frequency (D0)", 5, 200, 1, d] });

// The user sees goals; each goal maps to an operation name on the server.
const GROUPS = {
  "Basics": [
    ["grayscale", "Convert to grayscale", "Removes the colors."],
    ["binary", "Black & white", "Only two levels: black or white.", { t: ["Threshold", 0, 255, 1, 128] }],
    ["brightness", "Brighter / darker", "Move right to brighten, left to darken.", { bias: ["Brightness", -150, 150, 5, 40] }],
  ],
  "Enhance": [
    ["stretch", "Improve contrast (gentle)", "Uses the full 0–255 range."],
    ["equalize", "Improve contrast (strong)", "Spreads the gray levels evenly."],
    ["fix_dark", "Fix a dark image", "Lower value = brighter.", { gamma: ["Gamma", 0.1, 1, 0.05, 0.5] }],
    ["fix_bright", "Fix a too bright image", "Higher value = darker.", { gamma: ["Gamma", 1, 4, 0.1, 1.8] }],
    ["sharpen", "Sharpen", "Makes details crisper.", { ...d0(30), amount: ["Strength", 0.1, 3, 0.1, 1] }],
  ],
  "Clean & smooth": [
    ["denoise_sp", "Remove noise: black & white dots", "For salt & pepper noise.", size(3)],
    ["denoise_avg", "Remove noise: fine grain", "Softens random grain.", size(3)],
    ["blur_box", "Blur (simple)", "Bigger size = more blur.", size(5)],
    ["blur_gauss", "Blur (soft and natural)", "Smaller D0 = more blur.", d0(40)],
    ["blur_butter", "Blur (keeps a bit more detail)", "Smaller D0 = more blur.", d0(40)],
  ],
  "Edges": [
    ["edges_sobel", "Detect edges (main outlines)", "Strong, clear borders."],
    ["edges_lap", "Detect edges (fine details)", "Also shows small details."],
  ],
  "Frequency filters": [
    ["ideal_lp", "Ideal low pass", "Keeps low frequencies (may show ringing).", d0(40)],
    ["ideal_hp", "Ideal high pass", "Keeps high frequencies.", d0(30)],
    ["gauss_lp", "Gaussian low pass", "Smooth cut, no ringing.", d0(40)],
    ["gauss_hp", "Gaussian high pass", "Smooth cut, shows edges.", d0(30)],
  ],
  "Separate objects": [
    ["seg_edges", "Cut out objects (by edges)", "Works best on a plain background.", { t: ["Edge threshold", 10, 300, 5, 80] }],
    ["seg_knn", "Group by color (you pick the colors)", "K nearest neighbours on color.", { k: ["K (neighbours)", 1, 15, 2, 3] }],
  ],
};
const COLORS = ["#ff5c5c", "#4cd964", "#4aa8ff", "#ffd23f"];

// Small line icons for the tool list (SVG paths).
const ICONS = {
  "Basics": "M12 3v18M12 3a9 9 0 1 0 0 18 9 9 0 1 0 0-18",
  "Enhance": "M12 3l2 6 6 2-6 2-2 6-2-6-6-2 6-2z",
  "Clean & smooth": "M12 3s6 6.500 6 11a6 6 0 0 1-12 0c0-4.500 6-11 6-11z",
  "Edges": "M4 4h16v16H4z M9 9h6v6H9z",
  "Frequency filters": "M2 12c2-8 4-8 6 0s4 8 6 0 4-8 8 0",
  "Separate objects": "M4 8V4h4M16 4h4v4M20 16v4h-4M8 20H4v-4M9 12a3 3 0 1 0 6 0 3 3 0 1 0-6 0",
};

const $ = (id) => document.getElementById(id);
const OPS = {};
let uploaded = null;   // the file the user chose
let current = null;    // the image we process (may contain added noise)
let chain = [];        // steps kept by the user
let samples = [];      // KNN points: [x, y, class]
let activeClass = 0;
let busy = false;
let version = 0;       // changes whenever the input image changes
let selected = "grayscale";
let view = "split";

for (const [group, ops] of Object.entries(GROUPS)) {
  const title = document.createElement("h3");
  title.textContent = group;
  $("tools").append(title);
  for (const [id, label, hint, sliders = {}] of ops) {
    OPS[id] = { label, hint, sliders };
    const button = document.createElement("button");
    button.className = "tool";
    button.dataset.op = id;
    button.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${ICONS[group]}"/></svg>${label}`;
    button.onclick = () => { selected = id; showOperation(); };
    $("tools").append(button);
  }
}

function showOperation() {
  const id = selected;
  document.querySelectorAll(".tool").forEach((b) => {
    b.classList.toggle("on", b.dataset.op === id);
    b.setAttribute("aria-pressed", b.dataset.op === id);
  });
  $("toolName").textContent = OPS[id].label;
  $("hint").textContent = OPS[id].hint;
  $("sliders").innerHTML = "";
  for (const [name, [label, min, max, step, value]] of Object.entries(OPS[id].sliders)) {
    const box = document.createElement("label");
    box.className = "slider";
    box.innerHTML = `<span>${label}<output>${value}</output></span>
      <input type="range" name="${name}" min="${min}" max="${max}" step="${step}" value="${value}">`;
    box.querySelector("input").oninput = (e) => box.querySelector("output").value = e.target.value;
    $("sliders").append(box);
  }
  const knn = id === "seg_knn";
  $("knnTools").hidden = !knn;
  $("original").parentElement.classList.toggle("picking", knn);
  $("points").hidden = !knn;
  if (knn) setView("split");       // points are picked on the original
}

function setView(name) {
  view = name;
  $("viewSplit").classList.toggle("on", name === "split");
  $("viewCompare").classList.toggle("on", name === "compare");
  $("split").hidden = !current || name !== "split";
  $("compare").hidden = !current || name !== "compare";
}

function currentStep() {
  const params = {};
  for (const input of $("sliders").querySelectorAll("input")) params[input.name] = Number(input.value);
  if (selected === "seg_knn") params.samples = [...samples];
  return { op: selected, params };
}

function drawChain() {
  $("chain").innerHTML = "";
  $("chainBox").hidden = chain.length === 0;
  chain.forEach((step, i) => {
    const item = document.createElement("li");
    item.textContent = OPS[step.op].label;
    const remove = document.createElement("button");
    remove.textContent = "✕";
    remove.title = "Remove this step";
    remove.onclick = () => { chain.splice(i, 1); drawChain(); clearResult(); };
    item.append(remove);
    $("chain").append(item);
  });
}

function drawPoints() {
  $("points").innerHTML = "";
  for (const [x, y, c] of samples) {
    const dot = document.createElement("span");
    dot.className = "dot";
    Object.assign(dot.style, { left: x * 100 + "%", top: y * 100 + "%", background: COLORS[c] });
    $("points").append(dot);
  }
}

COLORS.forEach((color, i) => {
  const button = document.createElement("button");
  button.className = "classBtn" + (i === 0 ? " active" : "");
  button.innerHTML = `<i style="background:${color}"></i>Class ${i + 1}`;
  button.onclick = () => {
    activeClass = i;
    document.querySelectorAll(".classBtn").forEach((b, j) => b.classList.toggle("active", i === j));
  };
  $("classButtons").append(button);
});

function clearResult() {
  version++;
  $("result").hidden = true;
  $("download").classList.add("disabled");
  $("download").removeAttribute("href");
  $("resultInfo").textContent = "";
  $("status").textContent = "";
  $("viewCompare").disabled = true;
  setView("split");
}

function setBusy(value) {
  busy = value;
  $("spinner").hidden = !value;
  for (const id of ["apply", "addStep", "noiseSp", "noiseGauss"]) $(id).disabled = value || !current;
}

function showError(message) {
  $("error").textContent = message || "";
  $("error").hidden = !message;
}

async function send(url, fields) {
  const form = new FormData();
  form.append("image", current, "image.png");
  for (const [key, value] of Object.entries(fields)) form.append(key, value);
  const response = await fetch(url, { method: "POST", body: form });
  if (response.status === 413) throw new Error("The image is larger than 20 MB.");
  const data = await response.json().catch(() => ({ error: "Server error, check the terminal." }));
  if (!response.ok) throw new Error(data.error);
  return data;
}

async function run(action) {
  if (busy) return;
  showError("");
  setBusy(true);
  try { await action(); }
  catch (error) { showError(error.message); }
  setBusy(false);
}

function setOriginal(blob) {
  current = blob;
  samples = [];
  drawPoints();
  clearResult();
  URL.revokeObjectURL($("original").src);
  $("original").src = URL.createObjectURL(blob);
  $("cmpOriginal").src = $("original").src;
  $("drop").hidden = true;
  setView("split");
  setBusy(false);
}

function loadFile(file) {
  if (!file || busy) return;
  if (!["image/jpeg", "image/png"].includes(file.type)) return showError("Only JPG and PNG images are supported.");
  showError("");
  uploaded = file;
  $("fileName").textContent = file.name;
  $("restore").hidden = true;
  setOriginal(file);
}

$("file").onchange = (e) => { loadFile(e.target.files[0]); e.target.value = ""; };
$("open").onclick = $("drop").onclick = () => $("file").click();
for (const type of ["dragover", "dragleave", "drop"]) {
  $("canvas").addEventListener(type, (e) => {
    e.preventDefault();
    $("canvas").classList.toggle("over", type === "dragover");
    if (type === "drop") loadFile(e.dataTransfer.files[0]);
  });
}
$("original").onload = (e) => $("originalInfo").textContent = `${e.target.naturalWidth} × ${e.target.naturalHeight}`;
$("viewSplit").onclick = () => setView("split");
$("viewCompare").onclick = () => setView("compare");
$("position").oninput = (e) => {
  $("cmpOriginal").style.clipPath = `inset(0 ${100 - e.target.value}% 0 0)`;
  $("divider").style.left = e.target.value + "%";
};

$("original").onclick = (e) => {
  if (selected !== "seg_knn") return;
  const box = e.target.getBoundingClientRect();
  samples.push([(e.clientX - box.left) / box.width, (e.clientY - box.top) / box.height, activeClass]);
  drawPoints();
};
$("clearPoints").onclick = () => { samples = []; drawPoints(); };

$("addStep").onclick = () => { chain.push(currentStep()); drawChain(); };

$("apply").onclick = () => run(async () => {
  const started = version;
  const steps = [...chain, currentStep()];
  const clock = performance.now();
  const data = await send("/process", { steps: JSON.stringify(steps) });
  if (started !== version) return;
  $("result").src = data.image;
  $("cmpResult").src = data.image;
  $("result").hidden = false;
  $("resultInfo").textContent = `${data.width} × ${data.height}, ${data.mode}`;
  $("status").textContent = `Done in ${((performance.now() - clock) / 1000).toFixed(1)} s`;
  $("viewCompare").disabled = false;
  $("download").href = data.image;
  $("download").classList.remove("disabled");
});

function addNoise(type) {
  run(async () => {
    const data = await send("/noise", { type });
    setOriginal(await (await fetch(data.image)).blob());
    $("restore").hidden = false;
  });
}
$("noiseSp").onclick = () => addNoise("salt_pepper");
$("noiseGauss").onclick = () => addNoise("gaussian");
$("restore").onclick = () => { $("restore").hidden = true; setOriginal(uploaded); };

showOperation();
