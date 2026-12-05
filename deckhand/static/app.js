import {byId, button, clamp, clock, cover, element, empty, energyLevel, icon, keyLabel,
  makeWave, number, progress, setClock, setText, stats, textLabels, word} from "./visuals.js";
import {createCollections} from "./collections.js";

const demo = new URLSearchParams(location.search).get("demo") === "1"
  ? await import("./demo.js").then(module => module.createDemo()) : null;
const views = {booth: "Live", library: "Library", history: "Crate"};
const micLabels = {starting: "Starting input", connected: "Audio input", unavailable: "Input unavailable",
  replay: "File input", disconnected: "Disconnected"};

let state = {}, connected = false, activeView = "booth", lastTrack, lastCue, timingFrame;
let revision = 0, pendingReads = 0, receivedAt = 0, feedbackTimer;
let audioDevices = [], audioInputsPending = false, nextAudioInputRead = 0;
let liveAnalysis, liveAnalysisKey, picks = "library";
let settingsTrigger, previewTrack, previewAudio;
let comparison, comparisonContext, comparisonStatus = "";
const busy = new Set();
const expandedGroups = new Set();
const cache = new Map();
const directionLabels = {lower: "Lower energy", hold: "Hold energy", raise: "Raise energy"};
const directionIcons = {lower: "arrow-down", hold: "arrow-right", raise: "arrow-up"};
const liveWave = makeWave(byId("live-wave"));
const beatGrids = [byId("beat-grid"), byId("phone-beat-grid")];
const collections = createCollections({
  getState: () => state, isConnected: () => connected, busy, demo: Boolean(demo),
  request, action, notify, rateTrack, ratingButton, previewButton, renderInto, refresh, stopDiscoveryPreview
});

if (demo) document.body.classList.add("demo-mode");
byId("energy-steps").replaceChildren(...Array.from({length: 10}, () => element("i")));

function notify(message, persistent = false) {
  clearTimeout(feedbackTimer);
  setText("feedback", message, true);
  if (!persistent) feedbackTimer = setTimeout(() => { byId("feedback").hidden = true; }, 6500);
}

function activateView() {
  const hash = location.hash.slice(1);
  const nextView = {live: "booth", crate: "history"}[hash] || (Object.hasOwn(views, hash) ? hash : "booth");
  const changed = nextView !== activeView;
  if (changed && activeView === "library") collections.stopAudition();
  activeView = nextView;
  document.body.dataset.view = activeView;
  for (const view of Object.keys(views)) {
    byId(view).hidden = view !== activeView;
    const link = document.querySelector('nav a[href="#' + view + '"]');
    if (view === activeView) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  document.title = "Deckhand | " + views[activeView];
  if (changed) window.scrollTo(0, 0);
  render();
}

function trackNames(track) {
  return textLabels(track?.genre, track?.genres, track?.styles).slice(0, 1)
    .concat(textLabels(track?.moods, track?.mood).slice(0, 2));
}

function renderInto(id, values, build) {
  const signature = JSON.stringify(values);
  if (cache.get(id) === signature) return;
  cache.set(id, signature);
  const container = byId(id);
  const focused = container.contains(document.activeElement) ? document.activeElement.dataset.focus : null;
  const animate = id === "energy-groups" && !matchMedia("(prefers-reduced-motion: reduce)").matches;
  const positions = animate
    ? new Map([...container.querySelectorAll("[data-rank]")].map(row => [row.dataset.rank, row.getBoundingClientRect().top]))
    : null;
  const list = build();
  container.replaceChildren(...(Array.isArray(list) ? list : [list]));
  if (positions?.size) {
    for (const row of container.querySelectorAll("[data-rank]")) {
      if (!row.offsetHeight) continue;
      const old = positions.get(row.dataset.rank);
      const delta = old === undefined ? 8 : old - row.getBoundingClientRect().top;
      if (delta) row.animate([{transform: "translateY(" + delta + "px)", opacity: .5},
        {transform: "translateY(0)", opacity: 1}], {duration: 240, easing: "ease-out"});
    }
  }
  if (focused) {
    const target = Array.from(container.querySelectorAll("[data-focus]")).find(node => node.dataset.focus === focused);
    (target || container.querySelector("button, a, select"))?.focus({preventScroll: true});
  }
}
function ageSince(at, timestamp) {
  if (number(at) === null || number(timestamp) === null) return "";
  const elapsed = Math.max(0, Math.floor(timestamp - at));
  if (elapsed < 60) return elapsed + "s";
  if (elapsed < 3600) return Math.floor(elapsed / 60) + "m";
  return Math.floor(elapsed / 3600) + "h";
}

function recognitionDisplay(rec, timestamp, mode, libraryCount) {
  const phase = mode === "local" && rec.phase !== "waiting_input" ? "local_only" : rec.phase;
  const seconds = number(rec.window_seconds) ?? 0;
  const required = number(rec.required_seconds) ?? 12;
  const requiredAudible = number(rec.required_audible_seconds) ?? 8;
  const audible = number(mode === "auto" ? rec.audible_seconds : rec.manual_audible_seconds) ?? 0;
  const manualAudible = number(rec.manual_audible_seconds) ?? 0;
  const retry = Math.max(0, Math.ceil(number(rec.retry_in) ?? 0));
  const autoRetry = Math.max(0, Math.ceil(number(rec.auto_retry_in) ?? 0));
  const libraryTitle = libraryCount === 0 ? "Add music to your library" : "Listening for a library track";
  const noMatch = mode === "auto" && autoRetry > 0
    ? `No Shazam match for this passage. Next automatic check in ${autoRetry}s.`
    : "Shazam found no match for this passage.";
  const status = {
    waiting_input: ["Waiting for audio input", "Waiting for the selected audio input."],
    collecting: ["Collecting audio", `Collected ${Math.floor(seconds)} of ${required} seconds for a Shazam lookup.`],
    quiet: ["Waiting for music", "The input hears little change. Play a clear passage."],
    waiting_for_passage: ["Waiting for a clear passage", `Heard ${Math.floor(audible)} of ${requiredAudible} seconds needed for a Shazam lookup.`],
    local_only: [libraryTitle, "Identifies tracks from your local library."],
    local_match: ["Library track identified", mode === "auto" ? "Matched from your library. Automatic Shazam lookups are paused for this track." : "Matched from your local library."],
    manual: [libraryCount === 0 ? "Ready for a Shazam lookup" : libraryTitle, "Choose Identify with Shazam to look up this passage online."],
    ready: ["Ready to identify", mode === "auto" && autoRetry > 0 ? `Next automatic Shazam lookup in ${autoRetry}s.` : "Audio is ready for the next Shazam lookup."],
    querying: ["Identifying the track", "Checking this passage with Shazam…"],
    no_match: ["No track identified yet", noMatch],
    candidate: ["Confirming the track", "Checking the next passage to confirm the title."],
    locked: ["Track identified", "Shazam confirmed this track."],
    cooldown: ["Shazam paused lookups", retry ? `Shazam limited requests. Next online lookup available in ${retry}s.` : "Waiting for Shazam to accept another lookup."],
    error: ["Shazam is unavailable", retry ? `Next Shazam attempt in ${retry}s.` : "Shazam could not complete the lookup."]
  }[phase] ?? ["Waiting for audio", "Waiting for recognition status."];
  const outcomes = {
    matched: "Match found", unconfirmed: "Match unconfirmed", no_match: "No match", rate_limited: "Rate limited",
    timeout: "Timed out", error: "Lookup failed", stale: "Passage expired"
  };
  const history = [];
  const sent = ageSince(rec.last_attempt_at, timestamp);
  const returned = ageSince(rec.last_result_at, timestamp);
  const outcome = outcomes[rec.last_outcome];
  if (phase === "querying" && sent) history.push("Sent " + sent + " ago");
  if (outcome && returned) history.push(outcome + " " + returned + " ago");
  if (rec.attempts > 0) history.push(rec.attempts + (rec.attempts === 1 ? " Shazam lookup" : " Shazam lookups"));
  else if (rec.last_outcome !== "rate_limited") history.push("No Shazam lookup sent yet");
  if (retry > 0 && !["cooldown", "error", "querying"].includes(phase)) history.push("Next online lookup in " + retry + "s");
  const recentlySent = number(rec.last_attempt_at) !== null && number(timestamp) !== null
    && timestamp - rec.last_attempt_at < 5;
  const available = (["manual", "quiet", "ready", "no_match", "candidate", "locked", "error", "local_match"].includes(phase)
    || (phase === "waiting_for_passage" && manualAudible >= requiredAudible))
    && seconds >= required && retry === 0 && !recentlySent;
  return {title: status[0], detail: status[1], history: mode === "local" ? "" : history.join(" · "), available};
}

function renderAudioInput(input, source) {
  byId("audio-input-control").hidden = !input;
  setText("capture-source", source ? "Source · " + source : "", true);
  if (!input) return;
  const select = byId("audio-input");
  const switching = busy.has("audio-input");
  const selected = switching ? select.value : input.device;
  const options = audioDevices.some(device => device.id === input.device)
    ? audioDevices : [{id: input.device, label: input.name || input.device}, ...audioDevices];
  const signature = JSON.stringify(options);
  if (select.dataset.choices !== signature) {
    select.replaceChildren(...options.map(device => new Option(device.label, device.id)));
    select.dataset.choices = signature;
  }
  if (select.value !== selected) select.value = selected;
  select.disabled = switching || options.length < 2;
}

function renderMonitor() {
  const status = connected ? state.status : "disconnected";
  const track = connected && state.track?.title ? state.track : null;
  if (state.last_track?.title) lastTrack = state.last_track;
  if (track && status === "locked") lastTrack = track;
  const displayed = track || lastTrack;
  const features = connected ? state.features || {} : {};
  const mic = connected ? state.mic : "disconnected";
  const rec = connected ? state.recognition : null;
  const mode = connected ? state.recognition_mode : null;
  const audioInput = connected ? state.audio_input : null;
  const libraryCount = connected ? number(state.recognition_library_count) : null;
  const lookup = rec ? recognitionDisplay(rec, state.timestamp, mode, libraryCount) : null;
  const inputActive = ["connected", "replay"].includes(mic);
  const db = number(rec?.input_dbfs);
  const fallbackDb = state.level > 0 ? 20 * Math.log10(state.level / 4) : null;
  const level = db ?? fallbackDb;
  const source = connected ? audioInput?.name || state.input_name : "";
  const inputLabel = demo ? "Mixer master"
    : source?.startsWith("alsa_input.usb-") ? "USB microphone" : source || micLabels[mic];
  setText("mic-status", inputActive && inputLabel ? "Input · " + inputLabel : micLabels[mic] || "Audio input");
  byId("mic-status").title = connected ? state.input_name || "" : "";
  setText("mic-reading", inputActive && level !== null ? Math.round(level) + (demo ? " dB" : " dBFS") : "");
  const meterFill = inputActive && level !== null ? clamp((level + 58) / 50) : 0;
  byId("input-meter").style.setProperty("--level", meterFill * 100 + "%");
  for (const prefix of ["", "phone-"]) {
    byId(prefix + "live-state").classList.toggle("is-live", inputActive);
    const label = inputActive ? "Live" : connected ? micLabels[mic] || "Standby" : "Offline";
    setText(prefix + "live-label", demo && !prefix ? "Live" : label);
  }
  byId("recognition-controls").hidden = !lookup && !mode && !audioInput;
  renderAudioInput(audioInput, inputActive ? inputLabel : "");
  byId("capture-source").title = source || "";
  byId("mode-control").hidden = !mode;
  const modeControl = byId("recognition-mode");
  if (mode && !busy.has("recognition-mode") && modeControl.value !== mode) modeControl.value = mode;
  modeControl.disabled = !mode || busy.has("recognition-mode") || busy.has("recognize");
  byId("library-mode").setAttribute("aria-pressed", String(mode === "local" || mode === "manual"));
  byId("shazam-mode").setAttribute("aria-pressed", String(mode === "auto"));
  byId("library-mode").disabled = !mode || busy.has("recognition-mode");
  byId("shazam-mode").disabled = !mode || busy.has("recognition-mode");
  byId("recognition-library").hidden = libraryCount === null;
  setText("recognition-library-count", libraryCount === 0 ? "Import tracks to identify them offline."
    : libraryCount === null ? "" : libraryCount + (libraryCount === 1 ? " track ready offline" : " tracks ready offline"));
  byId("recognition-library-link").hidden = libraryCount !== 0;
  const silent = inputActive && db !== null && db < -90
    && (number(rec?.window_seconds) ?? 0) >= (number(rec?.required_seconds) ?? 12)
    && (number(rec?.manual_audible_seconds ?? rec?.audible_seconds) ?? 0) < 1
    && !["error", "cooldown", "querying"].includes(rec?.phase);
  setText("lookup-status", silent ? "No audible signal from this input." : lookup?.detail, true);
  const direct = audioDevices.some(device => /serato|rekordbox|blackhole|loopback|line[ -]?in/i.test(device.label));
  const help = mode !== "local" && ["no_match", "waiting_for_passage", "quiet"].includes(rec?.phase);
  setText("lookup-help", silent ? "Start playback on this source or choose a different audio input." : help
    ? direct ? "Play a clear passage or select your direct DJ feed under Audio input." : "Play a clear passage through speakers near the microphone." : "", true);
  setText("lookup-history", lookup?.history, true);
  byId("identify-now").hidden = mode === "local";
  byId("identify-now").disabled = !inputActive || silent || !lookup?.available
    || busy.has("recognize") || busy.has("recognition-mode") || busy.has("audio-input");
  setText("model", typeof state.model_status === "string" ? state.model_status : word(state.model_status?.status), true);

  const locked = status === "locked" && track;
  const standby = connected ? lookup?.title || "Listening for music" : "Booth disconnected";
  const match = !track ? "" : locked ? track.source === "crate"
    ? "Library match" + (number(track.confidence) === null ? "" : " · " + Math.round(clamp(track.confidence) * 100) + "%")
    : "Identified by Shazam" : "Confirming match";
  setText("track-status", locked ? "Now playing" + (demo ? " · Deck A" : "") : track ? "Track recognition"
    : displayed ? "Last identified" : "Track recognition");
  setText("track-match", match, true);
  setText("phone-match", match, true);
  setText("track-title", displayed?.title || standby);
  setText("track-artist", [displayed?.artist, displayed?.version].filter(Boolean).join(" · "), true);
  byId("now-cover").hidden = !displayed;
  renderInto("now-cover", [displayed?.id, displayed?.title, displayed?.artwork, mode], () => displayed
    ? cover(displayed, {lookup: !demo && displayed.source === "crate", eager: true}) : []);
  const tags = track ? trackNames({...features, ...track}) : [];
  setText("phone-artist", [displayed?.artist, ...tags.slice(0, 2)].filter(Boolean).join(" · "), true);
  byId("track-tags").hidden = !tags.length;
  renderInto("track-tags", tags, () => tags.map(tag => element("span", "tag", tag)));
  const detail = !connected ? "Reconnecting to Deckhand…" : !track ? lookup?.detail || state.detail : "";
  setText("track-detail", detail, true);
  byId("mini-player").hidden = !displayed || activeView === "booth";
  setText("mini-title", displayed?.title);
  setText("mini-stats", stats(displayed));
  const musicalKey = track?.key || features.key;
  setText("key", keyLabel(musicalKey));
  setText("key-detail", musicalKey && keyLabel(musicalKey) !== musicalKey ? musicalKey : "");
  const energy = energyLevel(track?.energy ?? features.energy);
  const energyReadout = byId("energy");
  if (energyReadout.dataset.level !== String(energy)) {
    energyReadout.dataset.level = energy;
    energyReadout.replaceChildren(energy === null ? "-" : String(energy));
    if (energy !== null) energyReadout.append(element("small", "", "/10"));
    Array.from(byId("energy-steps").children).forEach((node, index) => node.classList.toggle("lit", index < (energy ?? 0)));
  }
  if (activeView === "booth") loadLiveWave(locked && track.source === "crate" ? track : null);
  for (const control of document.querySelectorAll("[data-direction]")) {
    control.setAttribute("aria-pressed", String(control.dataset.direction === (state.direction || "hold")));
    control.disabled = !connected || busy.has("direction");
  }
  byId("choose-files").disabled = !connected || busy.has("import");
  if (!timingFrame) animateTiming(performance.now());
}

async function loadLiveWave(track) {
  const key = track ? [track.id, state.library?.find(item => item.id === track.id)?.cue_count].join(":") : "";
  if (key === liveAnalysisKey) return;
  liveAnalysisKey = key;
  liveAnalysis = null;
  liveWave.set(null, track?.duration);
  if (!track) return;
  try {
    const base = "library/" + encodeURIComponent(track.id);
    const [analysis, cues] = await Promise.all([request(base + "/analysis"), request(base + "/cues")]);
    if (liveAnalysisKey !== key) return;
    liveAnalysis = {...analysis, cues};
    liveWave.set(liveAnalysis, track.duration);
    renderTiming(performance.now());
  } catch {
    if (liveAnalysisKey === key) {
      setTimeout(() => { if (liveAnalysisKey === key) liveAnalysisKey = undefined; }, 5000);
    }
  }
}

function renderTiming(now) {
  const elapsed = demo ? 0 : Math.max(0, (now - receivedAt) / 1000);
  const setSeconds = connected && number(state.started_at) !== null && number(state.server_time) !== null
    ? state.server_time - state.started_at + elapsed : null;
  setText("set-time", setSeconds === null ? "" : "Set " + setClock(setSeconds));
  setText("phone-set-time", setSeconds === null ? "" : setClock(setSeconds));

  const track = connected && state.status === "locked" ? state.track : null;
  const cue = track && elapsed < 2.75 ? state.cue : null;
  const remaining = number(cue?.seconds);
  const cueTime = remaining === null ? "" : clock(Math.ceil(remaining - elapsed));
  const following = cue && state.following_cue;
  const nextTime = following ? clock(Math.ceil(following.seconds - elapsed)) : "";
  const duration = number(track?.duration);
  const position = number(track?.position);
  const current = position !== null && elapsed < 2.75 ? position + elapsed * (track.rate || 1) : null;
  const activeSection = liveAnalysis?.sections.find(part => current >= part.start && current < part.end && current !== null);
  const section = activeSection?.label || (current !== null ? track?.section : "");
  if (activeView === "booth") liveWave.update(current, cue);
  setText("play-time", current !== null && duration !== null ? clock(current) + " / −" + clock(duration - current) : "");
  setText("current-section", section || "-");

  setText("cue-label", cue?.label || (track ? "No confirmed cue" : "Waiting for a track"));
  setText("cue-time", cueTime || "-");
  setText("following-cue", following ? "then " + following.label + " in " + nextTime : "");
  setText("phone-following-cue", following ? following.label + " in " + nextTime : "");
  const cueIndex = liveWave.cueIndex(cue);
  setText("cue-heading", "Next cue" + (cueIndex >= 0 ? " · " + String.fromCharCode(65 + cueIndex) : ""));
  byId("cue-heading").dataset.section = section ? "In " + section + " · " : "";

  if (remaining !== null) {
    const cueId = track.id + ":" + cue.time;
    if (lastCue?.id !== cueId) lastCue = {id: cueId, start: remaining};
    const previous = liveAnalysis?.cues.filter(item => item.time < cue.time).at(-1);
    const span = previous ? (cue.time - previous.time) / (track.rate || 1) : lastCue.start;
    progress(byId("cue-progress").parentElement, demo ? .5 : span > 0 ? 1 - (remaining - elapsed) / span : 0);
  } else {
    lastCue = null;
    progress(byId("cue-progress").parentElement, null);
  }
  byId("mini-cue").hidden = !cueTime;
  setText("mini-cue-label", cue ? cue.label + " in" : "");
  setText("mini-cue-time", cueTime);

  const beat = connected ? state.beat : null;
  const period = number(beat?.period);
  const phase = number(beat?.phase);
  const steady = period > 0 && phase !== null && phase >= 0 && phase < 1
    && elapsed < clamp(number(beat?.valid_for) ?? 2.5, 0, 8);
  const bpm = connected ? number((steady ? beat.bpm : null) ?? state.features?.bpm ?? track?.bpm) : null;
  setText("bpm", bpm === null ? "-" : bpm.toFixed(1));
  const trackBpm = number(track?.bpm);
  const delta = bpm !== null && trackBpm !== null ? bpm - trackBpm : null;
  setText("bpm-detail", delta === null ? (bpm === null ? "" : steady ? "Live estimate" : "Measured tempo")
    : Math.abs(delta) < .05 ? "Steady · ±0.0" : (delta > 0 ? "+" : "") + delta.toFixed(1) + " from file");

  const hasBar = steady && Number.isInteger(beat.beat_in_bar) && beat.beat_in_bar >= 1 && beat.beat_in_bar <= 4;
  const beatProgress = steady ? phase + elapsed / period : 0;
  const beatOffset = hasBar ? beat.beat_in_bar - 1 + Math.floor(beatProgress) : 0;
  const activePad = hasBar ? beatOffset % 4 : steady ? 0 : -1;
  const bar = hasBar && number(beat.bar) !== null ? beat.bar + Math.floor(beatOffset / 4) : null;
  const barBeat = activePad < 0 ? "-" : bar === null ? String(activePad + 1) : bar + "." + (activePad + 1);
  for (const grid of beatGrids) {
    grid.dataset.meter = hasBar ? "bar" : steady ? "pulse" : "waiting";
    grid.style.setProperty("--beat-opacity", demo ? "1" : String(1 - (beatProgress % 1) * .65));
    Array.from(grid.children).forEach((pad, index) => {
      pad.classList.toggle("active", index === activePad);
      pad.classList.toggle("past", hasBar && index < activePad);
    });
  }
  const phrase = bar === null ? null : Math.floor((bar - 1) / 16) + 1;
  const barsLeft = bar === null ? null : 16 - (bar - 1) % 16 - 1;
  setText("bar-beat", barBeat);
  setText("phone-bar-beat", barBeat);
  setText("beat-detail", phrase !== null ? "Phrase " + phrase + " · " + barsLeft + " bars left in this 16"
    : hasBar ? "Beat " + (activePad + 1) + " of 4" : steady ? "Live pulse · Downbeat uncertain" : "Waiting for a steady pulse");

  const bars = hasBar && remaining !== null ? Math.ceil(Math.max(0, remaining - elapsed) / (4 * period)) : null;
  const beats = steady && remaining !== null ? Math.ceil(Math.max(0, remaining - elapsed) / period) : null;
  const cueDetail = bars === null ? (beats ? beats + (beats === 1 ? " beat" : " beats") : "") : bars + (bars === 1 ? " bar" : " bars");
  setText("cue-detail", cueDetail, true);
  byId("cue-detail").dataset.beats = bars !== null && beats !== null ? " · " + beats + " beats" : "";
  setText("section-detail", activeSection && hasBar ? "Bar " + (Math.floor((current - activeSection.start) / ((track.rate || 1) * period * 4)) + 1) + " of "
    + Math.max(1, Math.round((activeSection.end - activeSection.start) / ((track.rate || 1) * period * 4))) : "");
  const countdown = byId("cue-time");
  if (!demo && bars !== null && bars <= 4 && activePad === 0 && countdown.dataset.bar !== String(bar)) {
    countdown.dataset.bar = bar;
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches) {
      countdown.animate([{transform: "scale(1)"}, {transform: "scale(1.04)"}, {transform: "scale(1)"}], {duration: 250});
    }
  }
  return connected && (track || steady || setSeconds !== null);
}

function animateTiming(now) {
  timingFrame = null;
  if (renderTiming(now) && activeView === "booth" && !demo) timingFrame = requestAnimationFrame(animateTiming);
}

function renderPlayedBefore() {
  const tracks = (state.history || []).filter(track => track.confirmed !== false && track.id !== state.track?.id).slice(0, 2);
  byId("played-before").hidden = !tracks.length;
  renderInto("played-before", tracks, () => {
    const chips = tracks.map(track => {
      const chip = element("span", "played-chip", track.title);
      const meta = [number(track.bpm) === null ? "" : Math.round(track.bpm), track.key ? keyLabel(track.key) : ""].filter(Boolean).join(" · ");
      if (meta) chip.append(" ", element("span", "mono dim", meta));
      return chip;
    });
    const link = element("a", "text-button", "Full history");
    link.href = "#history";
    link.append(icon("arrow-right"));
    return [element("span", "eyebrow", "Played before"), ...chips, link];
  });
}

function trackTitle(track) {
  const title = element("div", "row-main");
  title.append(element("p", "row-title", track.title || "Untitled track"));
  return title;
}

function ratingButton(track, value, outlined = false) {
  const action = value === 1 ? "Like" : "Dislike";
  const node = button("", "icon-button rating" + (outlined ? " outlined" : ""), value === 1 ? "thumbs-up" : "thumbs-down");
  const selected = track.feedback === value;
  node.setAttribute("aria-pressed", String(selected));
  node.setAttribute("aria-label", (selected ? "Remove " + action.toLowerCase() + " for " : action + " ") + track.title);
  node.title = selected ? "Clear rating" : action;
  node.dataset.focus = "rating-" + value + "-" + track.id;
  node.disabled = !connected || busy.has("rating-" + track.id);
  node.addEventListener("click", () => rateTrack(track, selected ? 0 : value));
  return node;
}

function bestPick(track) {
  const card = element("article", "best-pick");
  const head = element("div", "split pick-head");
  head.append(element("h3", "eyebrow signal", "Best next"));
  if (number(track.score) !== null) head.append(element("span", "mono soft", track.score + " match"));
  const row = element("div", "pick-main");
  const title = trackTitle(track);
  const artist = element("p", "row-artist", track.artist || "");
  const phoneStats = element("span", "mono phone-pick-stats", stats(track));
  if (phoneStats.textContent) artist.append(" ", phoneStats);
  title.append(artist);
  const ratings = element("div", "row-actions");
  ratings.append(ratingButton(track, 1, true), ratingButton(track, -1, true));
  row.append(cover(track, {lookup: !demo}), title, ratings);
  const chips = element("div", "stat-chips");
  const trackBpm = number(track.bpm);
  const sourceBpm = number(state.track?.bpm ?? state.recommendation_anchor?.bpm);
  const tempoDelta = trackBpm !== null && sourceBpm !== null ? Math.round(trackBpm - sourceBpm) : null;
  const trackEnergy = energyLevel(track.energy);
  const energyDirection = track.reason?.includes("Higher energy") ? "raise" : track.reason?.includes("Lower energy") ? "lower"
    : track.reason?.includes("Similar energy") ? "hold" : "";
  const values = [
    [trackBpm === null ? "" : Math.round(trackBpm), tempoDelta === null ? "" : tempoDelta === 0 ? "±0" : (tempoDelta > 0 ? "+" : "") + tempoDelta],
    [track.key ? keyLabel(track.key) : "", track.key && keyLabel(track.key) === keyLabel(state.track?.key) ? "same key" : ""],
    [trackEnergy === null ? "" : "E" + trackEnergy, energyDirection]
  ];
  for (const [value, meta] of values) {
    if (value === "") continue;
    const chip = element("span", "stat-chip mono", value);
    if (meta !== "") chip.append(" ", element("span", "dim", meta));
    chips.append(chip);
  }
  card.append(head, row);
  if (chips.childElementCount) card.append(chips);
  if (track.tip) {
    card.append(element("p", "soft desktop-tip", track.tip), element("p", "soft phone-tip", track.phone_tip || track.tip));
  } else if (track.reason) card.append(element("p", "soft", track.reason));
  return card;
}

function pickRow(track) {
  const row = element("li", "suggestion-row");
  row.dataset.rank = track.id;
  const title = trackTitle(track);
  const meta = stats(track);
  const subtitle = element("p", "row-artist", track.artist || "");
  if (meta) subtitle.append(track.artist ? " · " : "", element("span", "mono", meta));
  title.append(subtitle);
  row.append(cover(track, {lookup: !demo}), title);
  if (number(track.score) !== null) row.append(element("span", "mono soft", track.score));
  row.append(ratingButton(track, 1));
  return row;
}

function safeCatalogUrl(value) {
  if (!value) return "";
  try {
    const url = new URL(value);
    return url.protocol === "https:" ? url.href : "";
  } catch {
    return "";
  }
}

function stopDiscoveryPreview() {
  if (!previewAudio) return;
  previewAudio.pause();
  previewAudio = null;
  previewTrack = null;
}

function previewButton(track, preview = safeCatalogUrl(track.preview)) {
  const playing = previewTrack === track.id;
  const node = button("", "preview-button", playing ? "pause" : "play");
  const title = track.title || "track";
  const catalog = safeCatalogUrl(track.catalog);
  if (track.artwork || !demo) node.prepend(cover(track, {lookup: !demo}));
  const label = playing ? "Stop preview of " + title : preview || demo ? "Preview " + title
    : catalog ? "Open " + title + " in Shazam" : "No preview available for " + title;
  node.setAttribute("aria-label", label);
  node.title = label;
  node.dataset.focus = "preview-" + track.id;
  node.disabled = !preview && !catalog && !demo;
  node.addEventListener("click", async () => {
    if (!preview) {
      if (catalog) window.open(catalog, "_blank", "noopener,noreferrer");
      else notify("This sample track has no audio preview.");
      return;
    }
    const stop = previewTrack === track.id;
    stopDiscoveryPreview();
    if (!stop) {
      const audio = new Audio(preview);
      previewTrack = track.id;
      previewAudio = audio;
      const clear = () => {
        if (previewAudio !== audio) return;
        previewTrack = null;
        previewAudio = null;
        render();
      };
      audio.addEventListener("ended", clear, {once: true});
      try { await audio.play(); }
      catch {
        if (previewAudio === audio) {
          clear();
          notify("This preview could not play.");
        }
      }
    }
    render();
  });
  return node;
}

function discoveryRow(track) {
  const saved = (state.saved || []).some(item => item.id === track.id);
  const row = element("li", "suggestion-row discovery-row");
  const title = trackTitle(track);
  const line = element("p", "row-artist", track.artist || "");
  const metadata = stats(track);
  if (metadata) line.append(track.artist ? " · " : "", element("span", "mono", metadata));
  title.append(line);
  const save = button(saved ? "Saved" : "Save", "row-button save-button", "bookmark");
  save.dataset.focus = "save-" + track.id;
  save.setAttribute("aria-pressed", String(saved));
  save.setAttribute("aria-label", saved ? "Remove " + track.title + " from saved discoveries" : "Save " + track.title);
  save.disabled = busy.has("saved-" + track.id);
  save.addEventListener("click", () => action("saved-" + track.id, async () => {
    await request(saved ? "unsave" : "save", saved ? {id: track.id} : {id: track.id, title: track.title, artist: track.artist || ""});
    notify(saved ? "Removed from saved discoveries." : "Saved to your Crate.");
  }));
  row.append(previewButton(track), title, save);
  return row;
}

function energyGroup(direction, tracks, selected, message) {
  const group = element("section", "energy-group");
  group.id = "group-" + direction;
  group.dataset.energy = direction;
  group.classList.toggle("selected", selected);
  const header = element("div", "split energy-group-head");
  const title = element("h3", "", directionLabels[direction]);
  title.id = group.id + "-heading";
  title.prepend(icon(directionIcons[direction]));
  const count = tracks.length + (tracks.length === 1 ? " track" : " tracks");
  header.append(title, element("span", "mono dim", count));
  group.setAttribute("aria-labelledby", title.id);
  group.append(header);
  if (!tracks.length) {
    group.append(empty(message, selected && connected && !state.library?.length));
    return group;
  }

  const limit = 3;
  const expanded = expandedGroups.has(direction);
  const offset = selected ? 1 : 0;
  if (selected) group.append(bestPick(tracks[0]));
  const list = element("ul", "track-list energy-track-list");
  list.id = group.id + "-tracks";
  list.append(...tracks.slice(offset, expanded ? undefined : limit).map(pickRow));
  if (list.childElementCount) group.append(list);
  if (tracks.length > limit) {
    const toggle = button(expanded ? "Show fewer" : "Show all " + tracks.length, "text-button energy-expand");
    toggle.dataset.focus = group.id + "-expand";
    toggle.setAttribute("aria-label", toggle.textContent + " · " + directionLabels[direction]);
    toggle.setAttribute("aria-expanded", String(expanded));
    toggle.setAttribute("aria-controls", list.id);
    toggle.addEventListener("click", () => {
      if (expanded) expandedGroups.delete(direction);
      else expandedGroups.add(direction);
      renderRecommendations();
    });
    group.append(toggle);
  }
  return group;
}

function clearComparison(message = "") {
  if (comparison?.pair?.tracks.some(track => track.id === previewTrack)) stopDiscoveryPreview();
  comparison = undefined;
  comparisonStatus = message;
}

function renderComparison() {
  const root = byId("transition-learning");
  root.hidden = Boolean(demo) || activeView !== "booth" || picks !== "library" || !state.transition_learning;
  const anchor = state.recommendation_anchor;
  const context = root.hidden || !connected ? "" : JSON.stringify([
    anchor?.id, anchor?.title, anchor?.artist, state.direction, state.recommendation_filters
  ]);
  if (context !== comparisonContext) {
    const message = context && comparison ? "The set changed. Compare tracks again." : "";
    clearComparison(message);
    comparisonContext = context;
  }
  if (root.hidden) return;

  const compare = byId("transition-compare");
  compare.setAttribute("aria-expanded", String(Boolean(comparison)));
  compare.disabled = !connected;
  setText("transition-compare", comparison ? "Close comparison" : "Compare tracks");
  byId("transition-panel").hidden = !comparison;
  const pair = comparison?.pair;
  setText("transition-context", pair ? [
    pair.anchor?.title ? "After " + pair.anchor.title : "Current track",
    directionLabels[pair.direction]
  ].filter(Boolean).join(" · ") : "", true);
  setText("transition-status", comparisonStatus);
  renderInto("transition-options", [pair, comparison?.saving, previewTrack], () => (pair?.tracks ?? []).map(track => {
    const row = element("li", "transition-option");
    const title = trackTitle(track);
    const info = [track.artist, stats(track)].filter(Boolean).join(" · ");
    if (info) title.append(element("p", "row-artist", info));
    if (track.reason) title.append(element("p", "row-artist", track.reason));
    const choose = button("Choose", "row-button");
    choose.dataset.focus = "choose-" + track.id;
    choose.setAttribute("aria-label", "Choose " + track.title);
    choose.setAttribute("aria-disabled", String(Boolean(comparison.saving)));
    choose.addEventListener("click", () => chooseTransition(track.id));
    const audio = "/api/library/" + encodeURIComponent(track.id) + "/audio";
    if (track.preview === audio) row.append(previewButton(track, audio + "?convert=true"));
    row.append(title, choose);
    return row;
  }));
}

async function toggleComparison() {
  if (comparison) {
    clearComparison();
    renderComparison();
    return;
  }
  const attempt = {};
  comparison = attempt;
  comparisonStatus = "Finding two tracks…";
  renderComparison();
  try {
    const pair = await request("transition-pair");
    if (comparison !== attempt) return;
    if (!pair.token || pair.tracks?.length !== 2) throw new Error("Two tracks are needed for a comparison.");
    attempt.pair = pair;
    comparisonStatus = "";
  } catch (error) {
    if (comparison !== attempt) return;
    clearComparison(error.message || "The comparison could not load. Try again.");
  }
  renderComparison();
}

async function chooseTransition(chosenId) {
  const attempt = comparison;
  if (!attempt?.pair || attempt.saving) return;
  attempt.saving = true;
  comparisonStatus = "Saving choice…";
  renderComparison();
  try {
    await request("transition-choice", {token: attempt.pair.token, chosen_id: chosenId});
    if (comparison === attempt) {
      if (byId("transition-panel").contains(document.activeElement)) byId("transition-compare").focus();
      clearComparison("Choice saved.");
    }
    await refresh();
  } catch (error) {
    if (comparison !== attempt) return;
    attempt.saving = false;
    comparisonStatus = error.message || "The choice could not be saved. Try again.";
  }
  renderComparison();
}

function renderRecommendations() {
  renderComparison();
  const selected = state.recommendation_filters;
  const choices = state.recommendation_options;
  const filterBusy = busy.has("recommendation-filters");
  const filters = Object.fromEntries(["genre", "mood"].map(field => {
    const value = selected?.[field];
    return [field, Array.isArray(value) ? value : value ? [value] : []];
  }));
  byId("recommendation-filters").hidden = !choices || picks === "discover";
  const activeFilters = filters.genre.length || filters.mood.length;
  renderInto("recommendation-filters", [filters, choices, filterBusy], () => {
    if (!choices) return [];
    return ["genre", "mood"].flatMap(field => {
      const options = textLabels(choices[field + "s"], filters[field]);
      if (!options.length) return [];
      const row = element("div", "filter-row");
      const group = element("div", "filter-chips");
      group.setAttribute("role", "group");
      group.setAttribute("aria-label", word(field));
      for (const option of options) {
        const active = filters[field].includes(option);
        const chip = button(option, "filter-chip");
        chip.dataset.focus = field + "-" + option;
        chip.setAttribute("aria-pressed", String(active));
        chip.disabled = filterBusy;
        chip.addEventListener("click", () => action("recommendation-filters", () => request("recommendation-filters", {
          ...filters, [field]: active ? filters[field].filter(label => label !== option) : [...filters[field], option]
        })));
        group.append(chip);
      }
      row.append(element("span", "dim", word(field)), group);
      return [row];
    });
  });
  const groups = connected ? state.energy_groups || {} : {};
  const direction = state.direction || "hold";
  const displayOrder = [direction, ...Object.keys(directionLabels).filter(item => item !== direction)];
  const discovery = connected ? state.discovery || [] : [];
  const showLibrary = picks === "library";
  const awaitConnection = "Waiting for Deckhand to connect.";
  const groupEmpty = current => {
    if (!connected) return current ? awaitConnection : "Waiting for Deckhand.";
    if (!state.library?.length) return current ? "Import tracks to get recommendations." : "No tracks in your library.";
    if (!state.recommendation_anchor) return current ? "Play a track to set the energy reference." : "Waiting for an energy reference.";
    return activeFilters ? "No tracks match these filters." : "No tracks in this energy range.";
  };
  const libraryCount = Object.values(groups).reduce((sum, list) => sum + list.length, 0);
  setText("pick-count", connected ? libraryCount : "");
  setText("discover-count", connected ? discovery.length : "");
  byId("energy-groups").hidden = !showLibrary;
  document.querySelector(".up-next").classList.toggle("discover-selected", !showLibrary);
  renderInto("energy-groups", [groups, direction, groupEmpty(true), state.track?.id, state.recognition_mode, [...expandedGroups], [...busy]], () =>
    displayOrder.map(group => energyGroup(group, groups[group] || [], group === direction, groupEmpty(group === direction))));
  const shownDiscovery = showLibrary ? discovery.slice(0, 2) : discovery;
  renderInto("discovery", [shownDiscovery, state.saved, previewTrack, state.chart_detail, picks, connected, [...busy]], () => {
    if (!shownDiscovery.length) return empty(connected ? state.chart_detail || "Discovery suggestions will appear when the catalog is available." : awaitConnection);
    const list = element("ul", "track-list");
    list.append(...shownDiscovery.map(discoveryRow));
    return list;
  });
  setText("see-discovery", showLibrary && discovery.length > 2 ? "See all " + discovery.length : "", true);
  setText("chart-note", discovery.length ? state.chart_detail : "", true);
  for (const control of document.querySelectorAll("[data-picks]")) {
    control.setAttribute("aria-pressed", String(control.dataset.picks === picks));
  }
}

function render() {
  renderMonitor();
  if (activeView === "booth") {
    renderPlayedBefore();
    renderRecommendations();
  }
  else {
    renderComparison();
    collections.render(activeView, previewTrack);
  }
}

async function request(path, payload, timeout = 8000) {
  if (demo) return demo.request(path, payload);
  const upload = payload instanceof FormData;
  const result = await fetch("/api/" + path, payload === undefined
    ? {cache: "no-store", signal: AbortSignal.timeout(timeout)}
    : {method: "POST", headers: upload ? {} : {"Content-Type": "application/json"},
      body: upload ? payload : JSON.stringify(payload), signal: upload ? undefined : AbortSignal.timeout(12000)});
  const data = await result.json().catch(() => ({}));
  if (!result.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Request failed (" + result.status + ").");
  return data;
}

async function refresh() {
  const stamp = ++revision;
  pendingReads++;
  try {
    const latest = await request("state");
    if (stamp !== revision) return;
    state = latest;
    receivedAt = performance.now();
    connected = true;
  } catch {
    if (stamp !== revision) return;
    connected = false;
  } finally {
    pendingReads--;
  }
  render();
  if (connected && state.audio_input) loadAudioInputs();
}

async function loadAudioInputs() {
  if (audioInputsPending || performance.now() < nextAudioInputRead) return;
  audioInputsPending = true;
  try {
    const data = await request("audio-inputs");
    audioDevices = Array.isArray(data.devices) ? data.devices.filter(device =>
      typeof device?.id === "string" && typeof device?.label === "string") : [];
    nextAudioInputRead = performance.now() + 30000;
  } catch {
    nextAudioInputRead = performance.now() + 5000;
  } finally {
    audioInputsPending = false;
  }
  renderAudioInput(connected ? state.audio_input : null);
}

async function action(key, task) {
  if (busy.has(key)) return;
  busy.add(key);
  render();
  try {
    await task();
    await refresh();
  } catch (error) {
    notify(error.message || "Connection failed. Try again.");
  } finally {
    busy.delete(key);
    render();
  }
}

function rateTrack(track, value) {
  return action("rating-" + track.id, async () => {
    await request("feedback", {id: track.id, title: track.title, artist: track.artist || "", value});
    notify(value === 1 ? "Track liked." : value === -1 ? "Track disliked." : "Rating cleared.");
  });
}

function syncFullscreen() {
  const active = Boolean(document.fullscreenElement || document.webkitFullscreenElement);
  byId("fullscreen").hidden = !(document.fullscreenEnabled || document.webkitFullscreenEnabled);
  byId("fullscreen").setAttribute("aria-pressed", String(active));
  setText("fullscreen-label", active ? "Exit full screen" : "Full screen");
}

document.querySelectorAll(".settings-trigger").forEach(node => node.addEventListener("click", () => {
  settingsTrigger = node;
  byId("settings").showModal();
}));
byId("settings").addEventListener("close", () => settingsTrigger?.focus({preventScroll: true}));
byId("recognition-library-link").addEventListener("click", () => byId("settings").close());
document.addEventListener("fullscreenchange", syncFullscreen);
document.addEventListener("webkitfullscreenchange", syncFullscreen);
byId("fullscreen").addEventListener("click", async () => {
  try {
    if (document.fullscreenElement || document.webkitFullscreenElement) {
      const exit = document.exitFullscreen || document.webkitExitFullscreen;
      await exit.call(document);
    } else {
      const root = document.documentElement;
      const enter = root.requestFullscreen || root.webkitRequestFullscreen;
      await enter.call(root);
    }
  } catch {
    notify("This browser could not open full screen.");
  }
});

function setMode(mode) {
  return action("recognition-mode", () => request("recognition-mode", {mode}));
}
byId("library-mode").addEventListener("click", () => setMode("local"));
byId("shazam-mode").addEventListener("click", () => setMode("auto"));
byId("recognition-mode").addEventListener("change", event => setMode(event.target.value));
byId("audio-input").addEventListener("change", event => {
  const device = event.target.value;
  action("audio-input", () => request("audio-input", {device}));
});
byId("identify-now").addEventListener("click", () => action("recognize", async () => {
  const result = await request("recognize", {});
  notify(result.reason || (result.accepted ? "Lookup queued." : "Lookup unavailable."));
}));
document.querySelectorAll("[data-direction]").forEach(control => control.addEventListener("click", () => {
  action("direction", () => request("direction", {direction: control.dataset.direction}));
}));
document.querySelectorAll("[data-picks]").forEach(control => control.addEventListener("click", () => {
  picks = control.dataset.picks;
  renderRecommendations();
}));
byId("transition-compare").addEventListener("click", toggleComparison);
byId("transition-learning").addEventListener("keydown", event => {
  if (event.key !== "Escape" || !comparison) return;
  event.preventDefault();
  clearComparison();
  renderComparison();
  byId("transition-compare").focus();
});
byId("see-discovery").addEventListener("click", () => {
  picks = "discover";
  renderRecommendations();
  document.querySelector('[data-picks="discover"]').focus({preventScroll: true});
});
window.addEventListener("hashchange", () => {
  activateView();
  byId(location.hash === "#next-tracks" ? "next-tracks" : "main").focus({preventScroll: true});
});

activateView();
syncFullscreen();
refresh();
if (!demo) setInterval(() => { if (!pendingReads) refresh(); }, 1000);
