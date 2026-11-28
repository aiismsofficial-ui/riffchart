"use strict";
const $ = (s) => document.querySelector(s);
const AUDIO = [".mp3", ".m4a", ".aac", ".ogg", ".opus", ".webm", ".flac", ".wav", ".mp4", ".mkv", ".mka", ".wma"];
const DIFFS = ["expert", "hard", "medium", "easy"];
let songs = [], jobs = [], status = null, lastSongsKey = "";

function esc(s) { return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }

let toastTimer;
function toast(msg, bad = false) {
  const t = $("#toast");
  t.textContent = msg; t.classList.toggle("bad", bad); t.classList.remove("interactive"); t.classList.add("show");
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove("show"), bad ? 6000 : 3500);
}

async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  let body = null;
  try { body = await r.json(); } catch { /* empty */ }
  if (!r.ok) throw Object.assign(new Error((body && body.detail) || r.statusText), { status: r.status });
  return body;
}
const post = (path, data) => api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data ?? {}) });

// ---------- options
function options() {
  return {
    difficulties: [...document.querySelectorAll("input[name=diff]:checked")].map((x) => x.value),
    density: parseFloat($("#density").value), chords: $("#chords").value, follow: $("#follow").value,
    stems: $("#stems").checked, overwrite: $("#overwrite").checked, bass: $("#bass").checked,
  };
}
// "Chart the bass too" starts from the Settings switch (not remembered here: Settings is where the default lives)
let bassTouched = false;
$("#bass").addEventListener("change", () => { bassTouched = true; });
function densLabel(v) {   // matches post/density.py: -1 keeps 50% of notes, +1 adds up to 60% below Expert
  v = parseFloat(v);
  if (Math.abs(v) < 0.05) return "normal";
  if (v < 0) return `sparser: keeps about ${Math.round((1 + 0.5 * v) * 100)}% of the notes`;
  return `denser: up to +${Math.round(60 * v)}% notes on Hard–Easy, a little more on Expert`;
}
const OPT_KEY = "riffchart.options", OLD_OPT_KEY = "autochart.options";   // old name: read once
function saveOptions() { try { localStorage.setItem(OPT_KEY, JSON.stringify(options())); } catch { /* private mode */ } }
function loadOptions() {
  let o; try { o = JSON.parse(localStorage.getItem(OPT_KEY) || localStorage.getItem(OLD_OPT_KEY) || "null"); } catch { o = null; }
  if (!o) return;
  document.querySelectorAll("input[name=diff]").forEach((x) => (x.checked = (o.difficulties || DIFFS).includes(x.value)));
  $("#density").value = o.density ?? 0; $("#chords").value = o.chords ?? "auto"; $("#follow").value = o.follow ?? "auto";
  $("#stems").checked = o.stems ?? true; // overwrite is deliberately not remembered
}
$("#density").addEventListener("input", (e) => { $("#densout").textContent = densLabel(e.target.value); updateSetSum(); });
document.querySelector(".opts").addEventListener("change", () => { saveOptions(); updateSetSum(); });
function updateSetSum() {
  const o = options(), all = o.difficulties.length === 4;
  const chords = { auto: "chords follow the song", low: "fewer chords", mid: "some chords", high: "more chords" }[o.chords];
  $("#setsum").textContent = [all ? "all difficulties" : o.difficulties.map((d) => d[0].toUpperCase() + d.slice(1)).join(", ") || "no difficulty!",
    densLabel(o.density) === "normal" ? "normal density" : densLabel(o.density).split(":")[0], chords,
    { auto: "guitar + other instruments where it's quiet", guitar: "guitar only", all: "whole song" }[o.follow],
    o.bass ? "guitar + bass" : "guitar only (no bass)",
    o.stems ? "separate guitar track" : "one audio track"].concat(o.overwrite ? ["re-chart existing"] : []).join(" · ");
}

function checkOptions() {
  if (!options().difficulties.length) { toast("Pick at least one difficulty", true); return false; }
  return true;
}

// ---------- adding songs
async function uploadFiles(list) {
  // skip a Clone Hero folder's background video (video.mp4 / video.webm); a single dropped file always counts
  const isBgVideo = (n) => list.length > 1 && /^(video|background|bg)\.[^.]+$/i.test(n);
  const files = list.filter((f) => AUDIO.some((e) => f.file.name.toLowerCase().endsWith(e)) && !isBgVideo(f.file.name));
  const ignored = list.length - files.length;
  if (!files.length) { toast(ignored ? "No supported audio files there (mp3, m4a, ogg, opus, webm, flac, wav, mp4)" : "Nothing to add", true); return; }
  if (!checkOptions()) return;
  let added = 0;
  toast(`Uploading ${files.length} file${files.length > 1 ? "s" : ""}…`);
  for (let i = 0; i < files.length; i += 8) {            // a few at a time keeps memory low for big folders
    const fd = new FormData();
    for (const f of files.slice(i, i + 8)) fd.append("files", f.file, f.path || f.file.name);
    fd.append("options", JSON.stringify(options()));
    try {
      const r = await api("/api/jobs/upload", { method: "POST", body: fd });
      added += r.added.length;
      refreshJobs();
    } catch (e) { toast("Upload failed: " + e.message, true); return; }
  }
  toast(`Added ${added} song${added === 1 ? "" : "s"} to the queue` + (ignored ? ` (${ignored} non-audio file${ignored > 1 ? "s" : ""} ignored)` : ""));
}

function readEntry(entry, prefix = "") {
  return new Promise((resolve) => {
    if (entry.isFile) {
      entry.file((file) => resolve([{ file, path: prefix + file.name }]), () => resolve([]));
    } else if (entry.isDirectory) {
      const reader = entry.createReader(), all = [];
      const next = () => reader.readEntries(async (batch) => {
        if (!batch.length) {
          const nested = await Promise.all(all.map((e) => readEntry(e, prefix + entry.name + "/")));
          resolve(nested.flat());
        } else { all.push(...batch); next(); }
      }, () => resolve([]));
      next();
    } else resolve([]);
  });
}

const drop = $("#drop");
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, () => drop.classList.remove("over")));
drop.addEventListener("drop", async (e) => {
  e.preventDefault();
  const items = [...(e.dataTransfer.items || [])].map((i) => i.webkitGetAsEntry && i.webkitGetAsEntry()).filter(Boolean);
  const list = items.length ? (await Promise.all(items.map((x) => readEntry(x)))).flat()
    : [...e.dataTransfer.files].map((file) => ({ file, path: file.name }));
  uploadFiles(list);
});
drop.addEventListener("click", (e) => { if (e.target.tagName !== "INPUT" && e.target.tagName !== "LABEL") $("#pick").click(); });
drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("#pick").click(); } });
window.addEventListener("dragover", (e) => e.preventDefault());           // a missed drop must not open the file
window.addEventListener("drop", (e) => e.preventDefault());
$("#pick").addEventListener("change", (e) => { uploadFiles([...e.target.files].map((file) => ({ file, path: file.name }))); e.target.value = ""; });

$("#pathform").addEventListener("submit", async (e) => {
  e.preventDefault();
  const raw = $("#pathin").value.trim();
  if (!raw || !checkOptions()) return;
  try {
    const r = await post("/api/jobs/paths", { paths: raw.split(/\r?\n|;/), options: options() });
    if (r.added.length) { toast(`Added ${r.added.length} song${r.added.length > 1 ? "s" : ""} to the queue`); $("#pathin").value = ""; }
    if (r.skipped.length) toast(r.skipped.slice(0, 3).join(" · ") + (r.skipped.length > 3 ? ` (+${r.skipped.length - 3} more)` : ""), true);
    else if (!r.added.length) toast("No audio files found there", true);
    refreshJobs();
  } catch (err) { toast(err.message, true); }
});

// ---------- queue
function fmtDur(s) { s = Math.max(0, Math.round(s)); return s >= 60 ? `${Math.floor(s / 60)} min ${s % 60} s` : `${s} s`; }

function editorUrl(id) { return `editor.html?song=${encodeURIComponent(id)}`; }
const seenDone = new Set();
let firstJobsLoaded = false;

function renderJobs() {
  $("#queuecard").hidden = !jobs.length;
  const n = (st) => jobs.filter((j) => j.status === st).length;
  const queued = n("queued"), running = n("running");
  // ~30-40 s per song on this PC, +15 s model loading on the first song
  const eta = (queued + running * 0.5) * 35 + (status && status.model !== "ready" && (queued || running) ? 15 : 0);
  $("#queuesum").textContent = (queued || running)
    ? `${running ? "1 charting, " : ""}${queued} waiting · about ${fmtDur(eta)} left` : `${n("done")} done`;
  $("#jobs").innerHTML = jobs.map((j) => {
    const pct = Math.round(j.progress * 100);
    let msg = j.status === "running" ? (j.stage_label || j.message || "starting") + ` · ${pct}%`
      : j.status === "queued" ? (j.message === "restarted" ? "waiting (restarted)" : "waiting") : j.message;
    if (j.status === "running" && j.message && j.stage_label === "") msg = j.message;
    const ready = j.song && (j.status === "done" || j.status === "skipped");
    const acts = j.status === "queued" ? `<button class="ghost small" data-cancel="${j.id}">Cancel</button>`
      : j.status === "running" ? ""
      : (j.status === "failed" ? `<button class="ghost small" data-retry="${j.id}">Retry</button>` : "") +
        (ready ? `<a class="btn ghost small" href="${editorUrl(j.song)}" title="Open the new chart in the editor">Open in editor</a>` : "") +
        `<button class="ghost small icon" data-cancel="${j.id}" title="Remove from this list" aria-label="Remove from this list">✕</button>`;
    const label = j.target ? `Re-charting ${j.name}` : j.name;
    return `<li class="job ${j.status}"><div class="name">${esc(label)}<span class="tag ${j.status}">${j.status}</span></div>
      <div class="acts">${acts}</div><div class="bar"><i style="width:${j.status === "queued" ? 0 : pct}%"></i></div>
      <div class="msg">${esc(msg)}</div></li>`;
  }).join("");
  // a song just finished while the page is open: say so, with a way straight into the editor
  for (const j of jobs) {
    if (j.status !== "done" || seenDone.has(j.id)) continue;
    seenDone.add(j.id);
    if (firstJobsLoaded) {
      toastHtml(`<b>${esc(j.name)}</b> is ready · <a href="${editorUrl(j.song)}">Open in editor</a>`);
      maybeTipNote();
    }
  }
  firstJobsLoaded = true;
}

// once ever, a little while after a song finishes: RiffChart is free, a tip is welcome (never shown again)
const TIP_SHOWN = "riffchart.tipNoteShown";
function maybeTipNote() {
  const url = status && status.tip_url;
  if (!url) return;
  try { if (localStorage.getItem(TIP_SHOWN)) return; localStorage.setItem(TIP_SHOWN, "1"); } catch { return; }
  setTimeout(() => {
    toastHtml(`Your chart is ready! RiffChart is free and made by one person. If it saves you time, you can ` +
      `<a href="${esc(url)}" target="_blank" rel="noopener">tip the dev &#9829;</a>`);
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => $("#toast").classList.remove("show", "interactive"), 15000);
  }, 9500);
}

function toastHtml(html) {
  const t = $("#toast");
  t.innerHTML = html; t.classList.remove("bad"); t.classList.add("show", "interactive");
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove("show", "interactive"), 9000);
}

$("#jobs").addEventListener("click", async (e) => {
  const b = e.target.closest("button"); if (!b) return;
  try {
    if (b.dataset.cancel) await api(`/api/jobs/${b.dataset.cancel}`, { method: "DELETE" });
    if (b.dataset.retry) await post(`/api/jobs/${b.dataset.retry}/retry`);
  } catch (err) { toast(err.message, true); }
  refreshJobs();
});
$("#clearjobs").addEventListener("click", async () => { await post("/api/jobs/clear"); refreshJobs(); });

// ---------- songs
function when(ts) {
  const d = new Date(ts * 1000), now = new Date();
  const sameDay = d.toDateString() === now.toDateString();
  return sameDay ? d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) : d.toLocaleDateString();
}
function fmtLen(s) { if (!s) return "–"; s = Math.round(s); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; }
const DLABEL = { expert: "Expert", hard: "Hard", medium: "Medium", easy: "Easy" };

function renderSongs() {
  if (document.querySelector(".menulist:not([hidden])")) return;       // don't yank an open menu away
  const q = $("#filter").value.trim().toLowerCase(), sort = $("#sort").value;
  const key = (s) => sort === "artist" ? `${s.artist} ${s.title}` : s.title;
  const list = songs.filter((s) => !q || `${s.title} ${s.artist}`.toLowerCase().includes(q));
  if (sort !== "new") list.sort((a, b) => key(a).localeCompare(key(b), undefined, { sensitivity: "base" }));
  $("#songcount").textContent = songs.length ? `${songs.length}` : "";
  const old = songs.filter((x) => x.updates && x.updates.length).length;
  $("#upall").hidden = !old;
  $("#upall").textContent = `Bring ${old} song${old === 1 ? "" : "s"} up to date…`;
  $("#nosongs").hidden = songs.length > 0;
  const spots = songs.reduce((n, x) => n + (x.reports || 0), 0);
  $("#feedback").hidden = !spots;
  $("#feedback").textContent = `Feedback file (${spots} spot${spots === 1 ? "" : "s"})`;
  const chExe = status && status.clone_hero && status.clone_hero.exe;
  const busy = new Map(jobs.filter((j) => (j.target || j.kind === "update") && (j.status === "running" || j.status === "queued"))
    .map((j) => [j.kind === "update" ? j.source.split(/[\\/]/).pop() : j.target, j]));
  const cards = [];
  $("#songs").innerHTML = list.map((s) => {
    const notes = DIFFS.map((d) => `<span title="${DLABEL[d]}">${s.notes[d] ?? "–"}</span>`).join(" / ");
    const exp = s.exported ? `<span class="badge ${s.export_stale ? "stale" : ""}" title="${s.export_stale ? "Changed since the last export: export again to update Clone Hero" : "In your Clone Hero folder"}">${s.export_stale ? "● changed since export" : "✓ in Clone Hero"}</span>` : "";
    const j = busy.get(s.id);
    const verb = j && j.kind === "update" ? "updating" : "re-charting";
    const state = j ? `<span class="tag running">${j.status === "running" ? `${verb} ${Math.round(j.progress * 100)}%` : j.kind === "update" ? "update queued" : "re-chart queued"}</span>` : "";
    const id = esc(s.id);
    const art = s.art ? `/api/songs/${encodeURIComponent(s.id)}/file/${s.art}` : "";
    const testBtn = (cls, label) => `<button class="${cls}" data-test="${id}" data-diff="expert" ${chExe ? 'title="Open in Clone Hero on Expert (the bot plays it)"' : 'disabled title="Clone Hero.exe not found (configs/preview.yaml)"'}${label ? "" : ` aria-label="Play ${esc(s.title)} in Clone Hero"`}>${label || PLAY_SVG}</button>`;
    const menu = (cls) => `<div class="menu"><button class="${cls}" data-menu="${id}" aria-label="More actions for ${esc(s.title)}" aria-haspopup="true" title="More: export, re-chart, song details and cover, test a difficulty in Clone Hero, open the folder, remove">⋯</button>
          <div class="menulist" hidden>
            ${cls.includes("card") ? `<button data-export="${id}" data-again="${s.exported ? 1 : ""}" title="Copy this song into your Clone Hero songs folder (replaces the copy there); then Scan Songs in Clone Hero">${s.exported ? "Export again" : "Export to Clone Hero"}</button>` : ""}
            <button data-rechart="${id}" ${j ? "disabled" : ""} title="Let the AI chart the whole song again, e.g. sparser or with fewer chords. The current chart is kept in its History">Re-chart with other settings…</button>
            <button data-details="${id}" title="Title, artist, album, cover, background, highway, lyrics and parts">Song details &amp; cover…</button>
            ${DIFFS.slice(1).map((d) => `<button data-test="${id}" data-diff="${d}" ${chExe ? "" : "disabled"} title="Open this song in Clone Hero on ${DLABEL[d]}: the bot plays it so you can watch">Test in Clone Hero on ${DLABEL[d]}</button>`).join("")}
            <button data-reveal="${id}" title="Show the song's files (chart, audio, pictures) in File Explorer">Open song folder</button>
            <button data-remove="${id}" class="danger" ${j ? "disabled" : ""} title="Delete this song from RiffChart (asks first). A copy already in Clone Hero stays there">Remove from library…</button>
          </div></div>`;
    cards.push(`<article class="scard${picked.has(s.id) ? " picked" : ""}" data-id="${id}">
      <a class="scover" href="${editorUrl(s.id)}" title="Open in the editor">${art ? `<img src="${art}" alt="" loading="lazy">` : `<span class="noart" aria-hidden="true">${esc((s.title || "?").slice(0, 1).toUpperCase())}</span>`}</a>
      <label class="pick" title="Select for a batch action"><input type="checkbox" data-pick="${id}" aria-label="Select ${esc(s.title)}" ${picked.has(s.id) ? "checked" : ""}></label>
      ${s.diff_guitar != null && s.diff_guitar !== "" ? `<span class="sdiff" title="Estimated guitar difficulty (0-6)">Diff ${esc(s.diff_guitar)}</span>` : ""}
      <div class="sinfo"><a class="st" href="${editorUrl(s.id)}" title="Open in the editor">${esc(s.title)}</a><span class="sa">${esc(s.artist)}</span>
        <span class="sm">${fmtLen(s.length_s)} · Expert ${s.notes.expert ?? "–"} notes · ${when(s.charted)}</span>${exp}${state}${s.error ? `<div class="err">${esc(s.error)}</div>` : ""}</div>
      <div class="sacts"><a class="btn small" href="${editorUrl(s.id)}" title="Open in the editor: play it, fix notes, see it like the game">Edit</a>${testBtn("ghost small icon card", "")}${menu("quiet small icon card")}</div>
    </article>`);
    return `<tr data-id="${id}" class="${picked.has(s.id) ? "picked" : ""}">
      <td><div class="songcell"><label class="pick" title="Select for a batch action"><input type="checkbox" data-pick="${id}" ${picked.has(s.id) ? "checked" : ""}></label><div><a class="songlink" href="${editorUrl(s.id)}" title="Open in the editor">${s.art ? `<img class="thumb" src="/api/songs/${encodeURIComponent(s.id)}/file/${s.art}" alt="">` : `<span class="thumb none"></span>`}<span class="t">${esc(s.title)}</span><span class="a">${esc(s.artist)}</span></a>${exp}${state}${s.error ? `<div class="err">${esc(s.error)}</div>` : ""}</div></div></td>
      <td class="num">${notes}</td><td class="num">${fmtLen(s.length_s)}</td><td class="num">${esc(s.diff_guitar ?? "")}</td>
      <td class="when">${when(s.charted)}</td>
      <td><div class="acts">
        <a class="btn small" href="${editorUrl(s.id)}" title="Open in the editor: play it, fix notes, see it like the game">Edit</a>
        ${testBtn("ghost small", "▶ Clone Hero")}
        <button class="ghost small" data-export="${id}" data-again="${s.exported ? 1 : ""}" title="Copy to your Clone Hero songs folder">${s.exported ? "Export again" : "Export"}</button>
        ${menu("ghost small icon")}
      </div></td></tr>`;
  }).join("");
  $("#grid").innerHTML = cards.join("");
  showBatch(list);
}
const PLAY_SVG = '<svg width="12" height="12" viewBox="0 0 24 24" aria-hidden="true"><path d="M7 4l13 8-13 8z" fill="currentColor"/></svg>';
$("#filter").addEventListener("input", renderSongs);
// covers or list, and the sort order: remembered per browser
const VIEW_KEY = "riffchart.libview";
function setView(v) {
  v = v === "list" ? "list" : "grid";
  $("#songsbox").className = "view-" + v;
  document.querySelectorAll("[data-view]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.view === v)));
  try { localStorage.setItem(VIEW_KEY, JSON.stringify({ view: v, sort: $("#sort").value })); } catch { /* ignore */ }
}
document.querySelectorAll("[data-view]").forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));
$("#sort").addEventListener("change", () => { setView($("#songsbox").className.slice(5)); renderSongs(); });
try { const v = JSON.parse(localStorage.getItem(VIEW_KEY) || "null"); if (v && v.sort) $("#sort").value = v.sort; setView(v && v.view); } catch { setView("grid"); }

function closeMenus() {
  const open = document.querySelector(".menulist:not([hidden])");
  document.querySelectorAll(".menulist").forEach((m) => (m.hidden = true));
  if (open) renderSongs();                                              // catch up on skipped refreshes
}
document.addEventListener("click", (e) => { if (!e.target.closest(".menu")) closeMenus(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeMenus(); });
window.addEventListener("scroll", closeMenus, { passive: true });
window.addEventListener("resize", closeMenus);

$("#songsbox").addEventListener("click", async (e) => {
  const b = e.target.closest("button"); if (!b || b.disabled) return;
  if (b.dataset.menu) {
    const m = b.nextElementSibling, open = m.hidden;
    closeMenus();
    if (open) {                      // fixed position: the table's scroll box would clip it
      m.hidden = false;
      const r = b.getBoundingClientRect(), h = m.offsetHeight, w = m.offsetWidth;
      m.style.left = Math.max(8, r.right - w) + "px";
      m.style.top = (r.bottom + 4 + h > window.innerHeight ? Math.max(8, r.top - 4 - h) : r.bottom + 4) + "px";
    }
    return;
  }
  closeMenus();
  const song = (id) => songs.find((s) => s.id === id);
  const enc = (id) => encodeURIComponent(id);
  try {
    if (b.dataset.export) {
      if (b.dataset.again && !confirm("Replace the copy in your Clone Hero folder with this version?")) return;
      const r = await post(`/api/songs/${enc(b.dataset.export)}/export`, { overwrite: !!b.dataset.again });
      toast(`Exported to ${r.folder}. In Clone Hero, rescan songs to see it.`);
      refreshSongs(true);
    } else if (b.dataset.test) {
      await post(`/api/songs/${enc(b.dataset.test)}/test`, { difficulty: b.dataset.diff });
      toast(`Starting Clone Hero on ${DLABEL[b.dataset.diff]}… (the bot plays it; press Esc in Clone Hero to quit)`);
    } else if (b.dataset.reveal) {
      await post(`/api/songs/${enc(b.dataset.reveal)}/reveal`);
    } else if (b.dataset.rechart) {
      openRechart(song(b.dataset.rechart));
    } else if (b.dataset.details) {
      openDetails(b.dataset.details, { onSaved: () => refreshSongs(true) });
    } else if (b.dataset.remove) {
      const s = song(b.dataset.remove);
      if (!confirm(`Remove "${s.title}" from your library?\n\nIt is moved to data/ui/trash (not deleted). A copy you exported to Clone Hero stays there.`)) return;
      await api(`/api/songs/${enc(s.id)}`, { method: "DELETE" });
      toast(`Removed "${s.title}" (moved to data/ui/trash)`); refreshSongs(true);
    }
  } catch (err) { toast(err.message, true); }
});

// ---------- re-chart dialog
let rechartId = null;
function openRechart(s) {
  rechartId = s.id; batchRechart = null;
  $("#rc-title").textContent = `Re-chart “${s.title}”`;
  const o = options();
  document.querySelectorAll("input[name=rcdiff]").forEach((x) => (x.checked = o.difficulties.includes(x.value)));
  $("#rc-density").value = o.density; $("#rc-densout").textContent = densLabel(o.density);
  $("#rc-chords").value = o.chords; $("#rc-follow").value = o.follow;
  $("#rechart").showModal();
}
$("#rc-density").addEventListener("input", (e) => { $("#rc-densout").textContent = densLabel(e.target.value); });
$("#rc-cancel").addEventListener("click", () => $("#rechart").close());
$("#rc-go").addEventListener("click", async () => {
  const difficulties = [...document.querySelectorAll("input[name=rcdiff]:checked")].map((x) => x.value);
  if (!difficulties.length) { toast("Pick at least one difficulty", true); return; }
  const opts = { difficulties, density: parseFloat($("#rc-density").value), chords: $("#rc-chords").value,
    follow: $("#rc-follow").value, stems: true };
  if (batchRechart) {
    $("#rechart").close();
    batchRechart = null;
    runBatch("rechart", { options: opts }, `Queued to re-chart (each one's current chart is kept in its history)`);
    return;
  }
  try {
    await post(`/api/songs/${encodeURIComponent(rechartId)}/rechart`, { options: opts });
    $("#rechart").close();
    toast("Re-charting… about 30 seconds. Your current chart is kept in the song's history.");
    refreshJobs(); refreshSongs(true);
  } catch (err) { toast(err.message, true); }
});

// ---------- tidy names left by downloads ("song-128-ytshorts.savetube.me", "Title - ArtistVEVO")
let tidyList = [];
async function refreshTidy() {
  try { tidyList = await api("/api/tidy"); } catch { return; }
  const b = $("#tidy");
  b.hidden = !tidyList.length;
  b.textContent = `Tidy names (${tidyList.length})…`;
}
function tidyName(m) {
  return `${esc(m.artist)} — ${esc(m.title)}${m.album ? ` <span class="art">· ${esc(m.album)}</span>` : ""}`;
}
$("#tidy").addEventListener("click", async () => {
  await refreshTidy();
  if (!tidyList.length) { toast("All song names look fine"); return; }
  $("#tidylist").innerHTML = tidyList.map((c, i) => `<label><input type="checkbox" data-i="${i}" checked>
    <span><div class="old">${tidyName(c.old)}</div><div class="new">${tidyName(c.new)}</div></span></label>`).join("");
  $("#tidyexport").parentElement.hidden = !tidyList.some((c) => c.exported);
  $("#tidydlg").showModal();
});
$("#tidy-cancel").addEventListener("click", () => $("#tidydlg").close());
$("#tidy-go").addEventListener("click", async () => {
  const ids = [...document.querySelectorAll("#tidylist input:checked")].map((x) => tidyList[+x.dataset.i].id);
  if (!ids.length) { $("#tidydlg").close(); return; }
  try {
    const r = await post("/api/tidy", { ids, export: $("#tidyexport").checked });
    $("#tidydlg").close();
    toast(`Renamed ${r.renamed.length} song${r.renamed.length === 1 ? "" : "s"}` +
      (r.exported.length ? `, updated ${r.exported.length} in Clone Hero (rescan songs there)` : "") +
      (r.failed.length ? `. ${r.failed.length} failed: ${r.failed[0].error}` : ""), r.failed.length > 0);
    refreshSongs(true); refreshTidy();
  } catch (err) { toast(err.message, true); }
});

// ---------- status + export folder
function renderStatus() {
  if (!status) return;
  const brand = document.querySelector(".top .brand");
  if (brand && status.version) brand.title = `RiffChart ${status.version}`;
  const tip = $("#tiplink");
  if (tip) { tip.hidden = !status.tip_url; if (status.tip_url) tip.href = status.tip_url; }
  const m = status.model, ch = status.clone_hero;
  const mLabel = { ready: "model ready", loading: "loading model…", "not loaded": "model loads on first song", failed: "model failed to load" }[m] || m;
  const mCls = { ready: "ok", loading: "busy", failed: "bad" }[m] || "";
  $("#status").innerHTML = `<span class="pill ${mCls}">${mLabel}</span>` +
    `<span class="pill ${ch.exe ? "ok" : "bad"}">${ch.exe ? "Clone Hero found" : "Clone Hero not found"}</span>`;
  const reg = ch.export_registered;
  $("#exportbar").innerHTML = `Export folder <code>${esc(status.export_dir)}</code>` +
    (reg ? `<span class="badge">✓ added to Clone Hero</span>`
      : `<button class="ghost small" id="register">Add it to Clone Hero's song folders</button>`);
  const btn = $("#register");
  if (btn) btn.addEventListener("click", async () => {
    try {
      await post("/api/clonehero/register");
      toast("Added. Next time you open Clone Hero, scan songs once to pick it up.");
      refreshStatus();
    } catch (err) { toast(err.message, true); }
  });
}

// ---------- polling
async function refreshStatus() {
  try {
    const had = status && status.clone_hero.exe;
    status = await api("/api/status");
    if (status.setup_done === false) { location.href = "setup.html"; return; }   // first run
    if (!bassTouched && typeof status.bass_chart === "boolean" && $("#bass").checked !== status.bass_chart) {
      $("#bass").checked = status.bass_chart; updateSetSum();
    }
    renderStatus();
    if (!!had !== !!status.clone_hero.exe) renderSongs();
  } catch { /* server restarting */ }
}
async function refreshJobs() {
  try {
    const prevDone = jobs.filter((j) => j.status === "done").length;
    jobs = await api("/api/jobs"); renderJobs();
    if (jobs.filter((j) => j.status === "done").length !== prevDone) refreshSongs(true);
  } catch { /* server restarting */ }
}
async function refreshSongs(force = false) {
  try {
    const s = await api("/api/songs");
    const key = JSON.stringify(s);
    if (force || key !== lastSongsKey) { songs = s; lastSongsKey = key; renderSongs(); refreshTidy(); }
  } catch { /* server restarting */ }
}

loadOptions();
$("#densout").textContent = densLabel($("#density").value);
updateSetSum();
refreshStatus(); refreshJobs(); refreshSongs();
let tick = 0;
setInterval(() => {
  tick++;
  const busy = jobs.some((j) => j.status === "running" || j.status === "queued");
  if (busy || tick % 5 === 0) refreshJobs();
  if (tick % 5 === 0) refreshStatus();
  if (tick % 10 === 0) refreshSongs();
}, 1000);

// ---------- bring library songs up to date (no re-charting): own instrument tracks, lyrics, sharp backgrounds
const UPDATE_WORDS = { instruments: "own tracks for bass, drums, vocals and keys", bass: "a bass chart", keys: "a keys chart", lyrics: "lyrics", background: "sharper backgrounds" };
$("#upall").addEventListener("click", async () => {
  const old = songs.filter((x) => x.updates && x.updates.length);
  if (!old.length) { toast("Every song is up to date"); return; }
  const what = [...new Set(old.flatMap((x) => x.updates))].map((k) => UPDATE_WORDS[k] || k).join(", ");
  if (!confirm(`Bring ${old.length} song${old.length === 1 ? "" : "s"} up to date?\n\nAdds what's missing (${what}) without re-charting: notes and your edits stay as they are. ` +
      `About a minute a song, in the queue. Songs already in Clone Hero show "update in Clone Hero" afterwards.`)) return;
  try {
    const r = await post("/api/library/update");
    toast(`Queued ${r.queued} song${r.queued === 1 ? "" : "s"} to bring up to date`);
    refreshJobs(); refreshSongs(true);
  } catch (err) { toast(err.message, true); }
});

// ---------- batch actions on the selected songs
const picked = new Set();
let shownIds = [], batchOpts = null;
async function batchOptions() {          // highway designs and animated backgrounds, fetched once
  if (batchOpts) return batchOpts;
  const [hw, bg] = await Promise.all([api("/api/highways").catch(() => ({ designs: [] })), api("/api/backgrounds").catch(() => ({ presets: [] }))]);
  return (batchOpts = { designs: hw.designs || [], presets: bg.presets || [] });
}
function showBatch(list) {
  shownIds = list.map((s) => s.id);
  for (const id of [...picked]) if (!songs.some((s) => s.id === id)) picked.delete(id);
  const all = $("#pickall");
  all.checked = shownIds.length > 0 && shownIds.every((id) => picked.has(id));
  all.indeterminate = !all.checked && shownIds.some((id) => picked.has(id));
  const bar = $("#batchbar");
  if (!picked.size) { bar.hidden = true; bar.innerHTML = ""; return; }
  if (!bar.hidden && bar.dataset.n === String(picked.size)) return;   // keep open selects as they are
  bar.dataset.n = String(picked.size);
  bar.hidden = false;
  const o = batchOpts || { designs: [], presets: [] };
  bar.innerHTML = `<b>${picked.size} selected</b>
    <button class="small" data-batch="export" title="Copy to your Clone Hero songs folder (replaces copies already there)">Export</button>
    <button class="ghost small" data-batch="update" title="Own instrument tracks, lyrics, sharper backgrounds; no re-charting">Bring up to date</button>
    <button class="ghost small" data-batch="rechart" title="Chart them again with the settings you pick (each one's current chart is kept in its history)">Re-chart…</button>
    <select data-batch="highway" title="The still highway Clone Hero shows on these songs when Song Highways is on"><option value="">Highway…</option>
      <option value="riffchart">RiffChart</option><option value="cover">From the cover</option>
      ${o.designs.map((d) => `<option value="design:${esc(d.id)}">${esc(d.name)}</option>`).join("")}
      <option value="none">None (the player's own)</option></select>
    <select data-batch="anim" title="An animated background on each song (songs with a music video are skipped)"><option value="">Animated background…</option>
      ${o.presets.map((p) => `<option value="${esc(p.id)}">${esc(p.name)}</option>`).join("")}
      <option value="-">None (remove)</option></select>
    <button class="ghost small" data-batch="clear">Clear selection</button>`;
  if (!batchOpts) batchOptions().then(() => { bar.dataset.n = ""; showBatch(songs.filter((s) => shownIds.includes(s.id))); });
}
$("#songsbox").addEventListener("change", (e) => {
  const c = e.target.closest("input[data-pick]"); if (!c) return;
  if (c.checked) picked.add(c.dataset.pick); else picked.delete(c.dataset.pick);
  document.querySelectorAll(`[data-id="${CSS.escape(c.dataset.pick)}"]`).forEach((el) => el.classList.toggle("picked", c.checked));
  document.querySelectorAll(`input[data-pick="${CSS.escape(c.dataset.pick)}"]`).forEach((el) => { el.checked = c.checked; });
  showBatch(songs.filter((s) => shownIds.includes(s.id)));
});
$("#pickall").addEventListener("change", (e) => {
  for (const id of shownIds) { if (e.target.checked) picked.add(id); else picked.delete(id); }
  renderSongs();
});
async function runBatch(action, extra = {}, label = action) {
  const ids = [...picked];
  try {
    const r = await post("/api/batch", { ids, action, ...extra });
    const bad = r.failed.length ? ` ${r.failed.length} couldn't: ${r.failed.slice(0, 2).map((f) => `${(songs.find((s) => s.id === f.id) || { title: f.id }).title} (${f.error})`).join("; ")}${r.failed.length > 2 ? "…" : ""}` : "";
    toast(`${label}: ${r.done.length} song${r.done.length === 1 ? "" : "s"}.${bad}`, !!r.failed.length);
    refreshJobs(); refreshSongs(true);
  } catch (err) { toast(err.message, true); }
}
$("#batchbar").addEventListener("click", (e) => {
  const b = e.target.closest("button[data-batch]"); if (!b) return;
  const n = picked.size, a = b.dataset.batch;
  if (a === "clear") { picked.clear(); renderSongs(); return; }
  if (a === "export") {
    if (confirm(`Export ${n} song${n === 1 ? "" : "s"} to your Clone Hero folder? Copies already there are replaced.`)) runBatch("export", {}, "Exported");
  } else if (a === "update") {
    if (confirm(`Bring ${n} song${n === 1 ? "" : "s"} up to date? Notes and edits stay as they are; about a minute a song, in the queue.`)) runBatch("update", {}, "Queued to bring up to date");
  } else if (a === "rechart") {
    rechartId = null; batchRechart = [...picked];
    $("#rc-title").textContent = `Re-chart ${n} song${n === 1 ? "" : "s"}`;
    const o = options();
    document.querySelectorAll("input[name=rcdiff]").forEach((x) => (x.checked = o.difficulties.includes(x.value)));
    $("#rc-density").value = o.density; $("#rc-densout").textContent = densLabel(o.density);
    $("#rc-chords").value = o.chords; $("#rc-follow").value = o.follow;
    $("#rechart").showModal();
  }
});
$("#batchbar").addEventListener("change", (e) => {
  const s = e.target.closest("select[data-batch]"); if (!s || !s.value) return;
  const v = s.value, n = picked.size;
  if (s.dataset.batch === "highway") {
    const name = s.selectedOptions[0].textContent;
    if (confirm(`Use the "${name}" highway on ${n} song${n === 1 ? "" : "s"}?`))
      runBatch("highway", v.startsWith("design:") ? { mode: "design", design: v.slice(7) } : { mode: v }, `Highway "${name}"`);
  } else {
    const name = v === "-" ? "no animated background" : s.selectedOptions[0].textContent;
    if (confirm(v === "-" ? `Remove the animated background from ${n} song${n === 1 ? "" : "s"}?` :
        `Make the "${name}" animated background for ${n} song${n === 1 ? "" : "s"}? About 15 s each, one after another; songs with a music video are skipped.`))
      runBatch("anim", { preset: v === "-" ? "" : v }, v === "-" ? "Animated background removed" : `Making "${name}"`);
  }
  s.value = "";
});
let batchRechart = null;

// ---------- a newer RiffChart is out (GitHub releases; Settings can turn the check off)
async function checkNewVersion() {
  let r;
  try { r = await fetch("/api/update-check").then((x) => x.json()); } catch { return; }
  if (!r || !r.newer) return;
  let gone = "";
  try { gone = localStorage.getItem("riffchart.newver.dismissed") || ""; } catch { /* ignore */ }
  if (gone === r.latest) return;
  const el = $("#newver");
  el.innerHTML = `RiffChart ${esc(r.latest)} is out (you have ${esc(r.current)}). ` +
    `<a href="${esc(r.url)}" target="_blank" rel="noopener">What's new and how to update</a> ` +
    `<button type="button" class="ghost small icon" title="Hide until the next version" aria-label="Hide">✕</button>`;
  el.hidden = false;
  el.querySelector("button").addEventListener("click", () => {
    el.hidden = true;
    try { localStorage.setItem("riffchart.newver.dismissed", r.latest); } catch { /* ignore */ }
  });
}
checkNewVersion();
