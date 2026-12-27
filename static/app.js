const $ = (id) => document.getElementById(id);
const store = {
  get: (k, d) => { try { return JSON.parse(localStorage.getItem("po." + k)) ?? d; } catch { return d; } },
  set: (k, v) => { try { localStorage.setItem("po." + k, JSON.stringify(v)); } catch {} },
};
let config = null;
let pendingQuestions = [];
let lastPrompt = "";
let lastRoute = null;
const DEFAULTS = {
  google: { model: "gemini-3.5-flash-lite", stronger: "gemini-4-helium | best quality, about 20 requests a day" },
  groq: { model: "openai/gpt-oss-120b", stronger: "" },
};

function fill(select, items, groupKey) {
  select.innerHTML = "";
  const groups = {};
  for (const it of items) {
    const opt = new Option(it.label, it.id);
    if (groupKey && it[groupKey]) {
      groups[it[groupKey]] ??= select.appendChild(Object.assign(document.createElement("optgroup"), { label: it[groupKey] }));
      groups[it[groupKey]].appendChild(opt);
    } else select.appendChild(opt);
  }
}

function engine() {
  const provider = $("provider").value;
  const stronger = $("stronger").value.split("\n").map((l) => {
    const [model, ...note] = l.split("|");
    return { model: model.trim(), note: note.join("|").trim() };
  }).filter((m) => m.model).slice(0, 4);
  return { provider, model: $("engineModel").value.trim(), base_url: $("baseUrl").value.trim() || null, stronger };
}
function keyFor(provider) { return store.get("key." + provider, ""); }
function headers() {
  const h = { "Content-Type": "application/json" };
  const k = keyFor($("provider").value);
  if (k) h["X-Engine-Key"] = k;
  return h;
}
function engineReady() {
  const p = config.providers.find((x) => x.id === $("provider").value);
  const hasKey = !!keyFor(p.id) || p.server_key || p.id === "custom";
  return hasKey && !!$("engineModel").value.trim() && (p.id !== "custom" || !!$("baseUrl").value.trim());
}
function syncSettings() {
  const p = config.providers.find((x) => x.id === $("provider").value);
  $("baseWrap").hidden = p.id !== "custom";
  $("serverKeyNote").hidden = !p.server_key;
  $("engineStatus").classList.toggle("ok", engineReady());
}
function loadProviderFields() {
  const id = $("provider").value;
  $("apiKey").value = keyFor(id);
  $("engineModel").value = store.get("model." + id, DEFAULTS[id]?.model ?? "");
  $("stronger").value = store.get("stronger." + id, DEFAULTS[id]?.stronger ?? "");
  $("baseUrl").value = store.get("base", "");
  $("modelList").innerHTML = "";
  $("settingsMsg").textContent = "";
  syncSettings();
}

async function post(path, body) {
  const res = await fetch(path, { method: "POST", headers: headers(), body: JSON.stringify(body) });
  let data = {};
  try { data = await res.json(); } catch {}
  if (!res.ok) {
    const d = data.detail;
    throw new Error(data.error || (Array.isArray(d) ? d.map((x) => x.msg).join("; ") : d) || `Request failed (${res.status})`);
  }
  return data;
}

function showError(msg) { $("error").textContent = msg || ""; $("error").hidden = !msg; }
function busy(on, label) {
  for (const id of ["go", "answerQ", "skipQ", "refine"]) $(id).disabled = on;
  $("go").textContent = on ? (label || "Working…") : "Optimise";
}

async function run(extra = {}) {
  showError("");
  const raw = $("raw").value.trim();
  if (!raw) return showError("Write a prompt first.");
  if (!engineReady()) { $("settings").showModal(); return showError("Set up the engine first: provider, key and model."); }
  busy(true);
  try {
    const data = await post("/api/optimise", {
      prompt: raw, target: $("target").value, use_case: $("useCase").value,
      allow_questions: $("allowQ").checked, engine: engine(), ...extra,
    });
    lastRoute = data.route;
    data.type === "questions" ? renderQuestions(data.questions) : renderResult(data);
  } catch (e) { showError(e.message); }
  finally { busy(false); }
}

function routeText(r, verb) {
  if (!r) return "";
  if (r.note) return r.note;
  if (r.handed_off) return `${verb} by ${r.model}. Handed off because: ${r.reason}`;
  return `${verb} by ${r.model}.` + (r.rating ? ` Rated ${r.rating}: ${r.reason}` : "");
}
// Follow-ups go back to the stronger model that took the job.
function followUp() { return lastRoute?.handed_off ? { route: lastRoute.model } : {}; }

function renderQuestions(questions) {
  pendingQuestions = questions;
  $("qRoute").textContent = lastRoute?.handed_off ? routeText(lastRoute, "Asked") : "";
  $("result").hidden = true;
  const list = $("qList");
  list.innerHTML = "";
  questions.forEach((q, i) => {
    const div = document.createElement("div");
    div.className = "q";
    const p = document.createElement("p"); p.textContent = q.text; div.appendChild(p);
    if (q.why) { const s = document.createElement("small"); s.textContent = q.why; div.appendChild(s); }
    const input = Object.assign(document.createElement("input"), { type: "text", placeholder: "Your answer (optional)" });
    input.dataset.q = i; input.setAttribute("aria-label", q.text);
    if (q.options.length) {
      const chips = document.createElement("div"); chips.className = "chips";
      for (const o of q.options) {
        const b = Object.assign(document.createElement("button"), { type: "button", className: "chip", textContent: o });
        b.setAttribute("aria-pressed", "false");
        b.onclick = () => {
          chips.querySelectorAll(".chip").forEach((c) => c.setAttribute("aria-pressed", "false"));
          b.setAttribute("aria-pressed", "true"); input.value = o;
        };
        chips.appendChild(b);
      }
      div.appendChild(chips);
    }
    div.appendChild(input);
    list.appendChild(div);
  });
  $("questions").hidden = false;
  $("questions").scrollIntoView({ behavior: "smooth", block: "start" });
}

function list(ul, items) { ul.innerHTML = ""; for (const t of items) ul.appendChild(Object.assign(document.createElement("li"), { textContent: t })); }

function renderResult(r) {
  lastPrompt = (r.system_prompt ? `SYSTEM PROMPT:\n${r.system_prompt}\n\nUSER MESSAGE:\n` : "") + r.prompt;
  $("questions").hidden = true;
  $("forModel").textContent = "for " + $("target").selectedOptions[0].textContent;
  $("sysWrap").hidden = !r.system_prompt;
  $("singleCopy").hidden = !!r.system_prompt;
  $("sysOut").textContent = r.system_prompt || "";
  $("out").textContent = r.prompt;
  $("route").textContent = r.unchanged
    ? "Already clear, so it is returned as you wrote it. " + (r.unchanged_reason || "") + " Use the box below if you still want it changed."
    : routeText(r.route, "Written");
  $("assumeWrap").hidden = !r.assumptions.length; list($("assume"), r.assumptions);
  $("changesWrap").hidden = !r.changes.length; list($("changes"), r.changes);
  $("feedback").value = "";
  $("result").hidden = false;
  $("result").scrollIntoView({ behavior: "smooth", block: "start" });
}

function answers(skip) {
  return pendingQuestions.map((q, i) => ({
    question: q.text,
    answer: skip ? "" : document.querySelector(`#qList input[data-q="${i}"]`).value,
  }));
}

async function init() {
  config = await (await fetch("/api/config")).json();
  fill($("target"), config.targets, "group");
  fill($("useCase"), config.use_cases);
  fill($("provider"), config.providers);
  $("target").value = store.get("target", config.targets[0].id) ;
  if (!$("target").value) $("target").selectedIndex = 0;
  $("useCase").value = store.get("useCase", "chat");
  const firstServer = config.providers.find((p) => p.server_key);
  $("provider").value = store.get("provider", firstServer ? firstServer.id : "google");
  $("raw").value = store.get("raw", "");
  loadProviderFields();

  $("target").onchange = () => store.set("target", $("target").value);
  $("useCase").onchange = () => store.set("useCase", $("useCase").value);
  $("raw").oninput = () => store.set("raw", $("raw").value);
  $("provider").onchange = () => { store.set("provider", $("provider").value); loadProviderFields(); };
  $("apiKey").oninput = () => { store.set("key." + $("provider").value, $("apiKey").value.trim()); syncSettings(); };
  $("engineModel").oninput = () => { store.set("model." + $("provider").value, $("engineModel").value.trim()); syncSettings(); };
  $("stronger").oninput = () => store.set("stronger." + $("provider").value, $("stronger").value);
  $("baseUrl").oninput = () => { store.set("base", $("baseUrl").value.trim()); syncSettings(); };
  $("settingsBtn").onclick = () => $("settings").showModal();
  $("loadModels").onclick = async () => {
    const p = config.providers.find((x) => x.id === $("provider").value);
    if (!p.server_key && p.id !== "custom" && !$("apiKey").value.trim()) { $("settingsMsg").textContent = "Paste your key above first."; return; }
    $("settingsMsg").textContent = "Loading…";
    try {
      const { models } = await post("/api/models", engine());
      $("modelList").innerHTML = "";
      for (const m of models) $("modelList").appendChild(new Option(m, m));
      $("settingsMsg").textContent = models.length ? `${models.length} models found. Pick one in the box above.` : "No models returned.";
    } catch (e) { $("settingsMsg").textContent = e.message; }
  };
  $("go").onclick = () => run();
  $("raw").onkeydown = (e) => { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") run(); };
  $("answerQ").onclick = () => run({ answers: answers(false), ...followUp() });
  $("skipQ").onclick = () => run({ answers: answers(true), ...followUp() });
  $("refine").onclick = () => {
    const fb = $("feedback").value.trim();
    if (!fb) return $("feedback").focus();
    run({ previous: lastPrompt, feedback: fb, ...followUp() });
  };
  $("feedback").onkeydown = (e) => { if (e.key === "Enter") $("refine").click(); };
  document.querySelectorAll(".copy").forEach((b) => b.onclick = async () => {
    await navigator.clipboard.writeText($(b.dataset.for).textContent);
    b.textContent = "Copied"; setTimeout(() => (b.textContent = "Copy"), 1200);
  });
}
init();
