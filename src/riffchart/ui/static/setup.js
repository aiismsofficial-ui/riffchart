"use strict";
// First-run setup / Settings: Clone Hero's settings file, the songs (export) folder, protected folders and
// Clone Hero's song video / background / highway options.
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const norm = (p) => String(p || "").replace(/[\\/]+$/, "").replace(/\//g, "\\").toLowerCase();
let S = null, prot = [];                // prot: [{path, on}]

let toastTimer;
function toast(msg, bad = false) {
  const t = $("#toast");
  t.textContent = msg; t.classList.toggle("bad", bad); t.classList.add("show");
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove("show"), bad ? 7000 : 4000);
}
async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  let body = null;
  try { body = await r.json(); } catch { /* not json */ }
  if (!r.ok) throw Object.assign(new Error((body && body.detail) || r.statusText), { status: r.status });
  return body;
}

function render() {
  const ch = S.clone_hero, first = !S.done;
  $("#about").innerHTML = `RiffChart ${esc(S.version || "")}` + (S.issues_url
    ? ` · <a href="${esc(S.issues_url)}" target="_blank" rel="noopener" title="Open a GitHub issue: describe what went wrong (include this version number)">Report a problem</a> (include this version number)` : "");
  $("#intro").hidden = !first;
  $("#heading").textContent = first ? "Set up RiffChart" : "Settings";
  $("#back").hidden = first;
  $("#save").textContent = first ? "Save and start" : "Save";
  $("#chstate").innerHTML = ch.found
    ? "✓ Found." + (ch.running ? ` <b class="warnc">Clone Hero is running: close it before saving to change its settings.</b>` : "")
    : "✗ Not found here. Install and start Clone Hero once, or paste where its settings.ini is. Without it RiffChart still charts and exports.";
  $("#exestate").textContent = ch.exe
    ? "✓ Found, so songs can open straight in Clone Hero."
    : "Not found: paste the folder Clone Hero is in (where Clone Hero.exe is) to open songs straight in it. Everything else works without it.";
  $("#msstate").textContent = S.moonscraper
    ? "✓ Found: Song details can open a chart in it."
    : "Not found (optional). Paste the folder Moonscraper Chart Editor is in to open charts in it from Song details.";
  showReg();
  // protected folders: what's protected now, plus Clone Hero's other song folders (ticked on first run)
  if (!prot.length) {
    const seen = new Set();
    for (const p of S.protected) { prot.push({ path: p, on: true }); seen.add(norm(p)); }
    for (const p of ch.folders) if (!seen.has(norm(p)) && norm(p) !== norm(S.export_dir)) { prot.push({ path: p, on: first, ch: true }); seen.add(norm(p)); }
  }
  renderProt();
  $("#lyrics").value = ["online", "local", "off"].includes(S.lyrics) ? S.lyrics : "online";
  $("#lyrstate").textContent = S.can_transcribe ? "" :
    "Writing lyrics down from the singing needs the optional 'transcribe' part of RiffChart (see the README); without it only online lyrics are added.";
  $("#bgq").value = S.background_quality || "screen";
  $("#basschart").checked = S.bass_chart !== false;
  $("#keyschart").checked = S.keys_chart === true;
  $("#vidwebm").checked = S.video_webm !== false;
  $("#updcheck").checked = S.update_check !== false;
  const box = $("#opts");
  box.innerHTML = "";
  for (const [k, label] of Object.entries(ch.labels)) {
    const v = ch.options[k], on = v === null || v === undefined ? true : !!v;
    box.insertAdjacentHTML("beforeend", `<label class="su-check"><input type="checkbox" data-opt="${k}" ${on || first ? "checked" : ""} ${ch.found ? "" : "disabled"}>
      ${esc(label)} <span class="muted">${v === 0 ? "(off now)" : v === 1 ? "(on now)" : "(Clone Hero's default: on)"}</span></label>`);
  }
}
function showReg() {
  const ch = S.clone_hero, ex = norm($("#export").value);
  const already = ch.folders.some((p) => norm(p) === ex);
  $("#regrow").hidden = already || !ch.found;
  $("#regstate").textContent = already ? "✓ Clone Hero already plays songs from this folder." : !ch.found ? "" : "";
}
function renderProt() {
  const box = $("#protlist");
  box.innerHTML = prot.length ? "" : `<p class="muted">None. Add your chart collections so they're never changed.</p>`;
  prot.forEach((p, i) => {
    box.insertAdjacentHTML("beforeend", `<label class="su-check"><input type="checkbox" data-i="${i}" ${p.on ? "checked" : ""}>
      <code>${esc(p.path)}</code>${p.ch ? ` <span class="muted">(one of Clone Hero's song folders)</span>` : ""}</label>`);
  });
  box.querySelectorAll("input").forEach((el) => el.addEventListener("change", () => { prot[+el.dataset.i].on = el.checked; }));
}

$("#export").addEventListener("input", showReg);
$("#addprot").addEventListener("submit", (e) => {
  e.preventDefault();
  const v = $("#protin").value.trim().replace(/^"|"$/g, "");
  if (!v) return;
  if (!prot.some((p) => norm(p.path) === norm(v))) prot.push({ path: v, on: true });
  $("#protin").value = ""; renderProt();
});
$("#save").addEventListener("click", async () => {
  const options = {};
  document.querySelectorAll("[data-opt]").forEach((el) => { options[el.dataset.opt] = el.checked; });
  const body = { export_dir: $("#export").value.trim().replace(/^"|"$/g, ""),
    clone_hero_settings: $("#settings").value.trim().replace(/^"|"$/g, "") || null,
    clone_hero_exe: $("#exe").value.trim().replace(/^"|"$/g, "") || null,
    moonscraper_exe: $("#msexe").value.trim().replace(/^"|"$/g, "") || null,
    protected: prot.filter((p) => p.on).map((p) => p.path),
    register: !$("#regrow").hidden && $("#register").checked, options,
    lyrics: $("#lyrics").value, background_quality: $("#bgq").value, bass_chart: $("#basschart").checked, keys_chart: $("#keyschart").checked,
    video_webm: $("#vidwebm").checked, update_check: $("#updcheck").checked };
  if (!body.export_dir) { toast("Choose a folder for your finished songs", true); $("#export").focus(); return; }
  if (prot.some((p) => p.on && norm(body.export_dir).startsWith(norm(p.path) + "\\"))) {
    toast("The songs folder can't be inside a folder RiffChart never changes", true); return;
  }
  const first = !S.done;
  $("#save").disabled = true; $("#savestate").textContent = "Saving…";
  try {
    const r = await api("/api/setup", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const bits = ["Saved"];
    if (r.registered) bits.push("the songs folder is now in Clone Hero");
    if (r.options_changed) bits.push("Clone Hero's song options are set");
    toast(bits.join(", ") + ".");
    S = r; prot = []; render(); $("#exe").value = S.clone_hero.exe || ""; $("#msexe").value = S.moonscraper || "";
    if (first) setTimeout(() => { location.href = "./"; }, 900);
  } catch (e) {
    toast(e.status === 409 ? "Close Clone Hero first, then Save again (it overwrites its settings when it exits)." : e.message, true);
  } finally { $("#save").disabled = false; $("#savestate").textContent = ""; }
});

(async () => {
  try {
    S = await api("/api/setup");
    $("#settings").value = S.clone_hero.settings;
    $("#exe").value = S.clone_hero.exe || "";
    $("#msexe").value = S.moonscraper || "";
    $("#export").value = S.done ? S.export_dir : S.default_export;
    render();
  } catch (e) { toast(e.message, true); }
})();

// section menu: mark the section in view
(() => {
  const links = [...document.querySelectorAll(".su-nav a")];
  const mark = () => {
    let cur = links[0];
    for (const a of links) { const el = document.querySelector(a.getAttribute("href")); if (el && el.getBoundingClientRect().top < 160) cur = a; }
    links.forEach((a) => a.classList.toggle("on", a === cur));
  };
  window.addEventListener("scroll", mark, { passive: true }); mark();
})();

// tooltips for every control (new users: what each one does)
(() => {
  const tips = {
    settings: "Clone Hero's settings.ini (usually Documents\Clone Hero\settings.ini). RiffChart reads your song folders from it and can switch the options below",
    exe: "Where Clone Hero is installed, so ▶ Clone Hero and Test in Clone Hero can open a song straight in the game",
    msexe: "Optional: where Moonscraper Chart Editor is, for Open in Moonscraper in Song details",
    export: "Finished songs are copied here. Point it at a folder Clone Hero plays songs from (it can add it for you)",
    register: "Add this folder to Clone Hero's song folders, so new songs show up after Scan Songs",
    protin: "A folder RiffChart must never change, e.g. your other chart collections",
    lyrics: "Where lyrics for new charts come from: online (lrclib.net) or written down from the singing on this PC",
    basschart: "Also chart a bass part on all four difficulties (about doubles the charting time)",
    keyschart: "Also chart a keys part where the song has piano or synth (experimental, rough)",
    vidwebm: "Convert music videos to webm, the video format Clone Hero plays on every platform",
    bgq: "How sharp animated backgrounds are made: sharper looks better but makes bigger files",
    updcheck: "Show a note in the library when a newer RiffChart is out (checks GitHub once a day)",
    save: "Save these settings (Clone Hero must be closed for its own options to change)",
  };
  const apply = () => {
  for (const [id, t] of Object.entries(tips)) { const el = document.getElementById(id); if (el && !el.title) el.title = t; }
  const add = document.querySelector("#addprot button"); if (add && !add.title) add.title = "Protect this folder";
  document.querySelectorAll(".su-nav a").forEach((a) => { if (!a.title) a.title = `Go to ${a.textContent}`; });
  document.querySelectorAll("#opts input, #protlist input").forEach((el) => {
    const lab = el.closest("label");
    if (lab && !lab.title) lab.title = el.closest("#protlist") ? "Ticked: RiffChart never writes inside this folder" : "Clone Hero's own option: switched in its settings when you Save (with Clone Hero closed)";
  });
  };
  apply();
  new MutationObserver(apply).observe(document.body, { childList: true, subtree: true });
})();
