import {byId, button, clamp, clock, cover, cueLetter, element, empty, energyLevel, icon, preciseClock,
  keyLabel, makeWave, number, plot, progress, setText, stats, textLabels, timeLabel, word} from "./visuals.js";

export function createCollections({getState, isConnected, busy, demo, request, action, notify,
  rateTrack, ratingButton, previewButton, renderInto, refresh, stopDiscoveryPreview}) {
  let state = {}, connected = false, selected = "", analysisKey, previewAt = 0, importTarget;
  let imported = [], uploaded = 0, trackAnalysis, chartValues = [], historyRows = [];
  let range = "set", showHistory = false;
  let showLiked = false;
  let auditionTrack, auditionAttempt = 0, auditionActive = false, auditionLoading = false, auditionFrame;
  const filters = {genre: "", key: "", bpm: "", energy: "", mood: "", liked: false};
  const wave = makeWave(byId("library-wave"), {preview: true, seek: setCueTime});
  const art = plot(byId("energy-graph"), drawEnergy);
  const audio = byId("library-audio");
  const playControl = byId("library-play");

  if (demo) Object.assign(filters, {bpm: "124–128"});

  function tags(track, name) {
    return name === "genre" ? textLabels(track.genre, track.genres, track.styles) : textLabels(track.moods, track.mood);
  }

  function matches(track, query) {
    const bpm = number(track.bpm);
    const haystack = [track.title, track.artist, track.key, keyLabel(track.key), bpm, bpm === null ? "" : Math.round(bpm)]
      .filter(value => value != null).join(" ").toLocaleLowerCase();
    const bounds = filters.bpm ? filters.bpm.split("–").map(Number) : null;
    return query.split(/\s+/).every(term => haystack.includes(term))
      && (!filters.genre || tags(track, "genre").includes(filters.genre))
      && (!filters.mood || tags(track, "mood").includes(filters.mood))
      && (!filters.key || filters.key === keyLabel(track.key))
      && (!bounds || bpm !== null && bpm >= bounds[0] && bpm <= bounds[1])
      && (!filters.energy || String(energyLevel(track.energy)) === filters.energy)
      && (!filters.liked || track.feedback === 1);
  }

  function libraryFilters(items) {
    const byName = (a, b) => String(a).localeCompare(String(b), undefined, {numeric: true});
    const options = [
      ["genre", "Genre", textLabels(items.flatMap(track => tags(track, "genre"))).sort(byName)],
      ["key", "Key: any", textLabels(items.filter(track => track.key).map(track => keyLabel(track.key))).sort(byName)],
      ["bpm", "BPM", ["100–119", "120–123", "124–128", "129–135", "136–200"]],
      ["energy", "Energy", [...new Set(items.map(track => energyLevel(track.energy)).filter(level => level !== null))].sort((a, b) => a - b).map(String)],
      ["mood", "Mood", textLabels(items.flatMap(track => tags(track, "mood"))).sort(byName)]
    ];
    renderInto("library-filters", [filters, options], () => {
      const controls = options.map(([name, label, values]) => {
        const current = filters[name];
        const display = value => name === "bpm" ? "BPM " + value : name === "energy" ? "E" + value : value;
        if (current) {
          const clear = button(display(current), "filter-chip library-chip", "");
          clear.append(icon("x"));
          clear.setAttribute("aria-label", "Clear " + name + " filter");
          clear.setAttribute("aria-pressed", "true");
          clear.dataset.focus = name;
          clear.addEventListener("click", () => { filters[name] = ""; renderLibrary(); });
          return clear;
        }
        const wrapper = element("label", "filter-select");
        const control = element("select", "filter-chip library-chip");
        control.setAttribute("aria-label", name === "bpm" ? "BPM filter" : word(name) + " filter");
        control.dataset.focus = name;
        control.append(new Option(label, ""), ...values.map(value => new Option(display(value), value)));
        control.addEventListener("change", () => { filters[name] = control.value; renderLibrary(); });
        wrapper.append(control, icon("chevron-down"));
        return wrapper;
      });
      const liked = button("Liked only", "filter-chip library-chip");
      liked.dataset.focus = "liked";
      liked.setAttribute("aria-pressed", String(filters.liked));
      liked.addEventListener("click", () => { filters.liked = !filters.liked; renderLibrary(); });
      return [...controls, liked];
    });
  }

  function libraryTable(rows) {
    if (!rows.length) return empty(!connected ? "Waiting for Deckhand to connect."
      : state.library?.length ? "No tracks match your search and filters." : "Import audio files to build your library.");
    const table = element("table");
    const head = table.createTHead().insertRow();
    ["Track", "BPM", "Key", "Energy", "Genre", "Mood", "Time", "Cues"].forEach(label => {
      const cell = element("th", "eyebrow", label);
      cell.scope = "col";
      head.append(cell);
    });
    const body = table.createTBody();
    rows.forEach(track => {
      const row = body.insertRow();
      row.classList.toggle("selected", selected === track.id);
      const first = row.insertCell();
      const title = button(track.title || "Untitled track", "track-select");
      title.dataset.focus = "select-" + track.id;
      title.setAttribute("aria-pressed", String(selected === track.id));
      const subtitle = element("span", "row-artist", track.artist || "");
      if (state.status === "locked" && state.track?.id === track.id) {
        subtitle.append(track.artist ? " · " : "", element("span", "signal", "playing"));
      } else if (track.error) subtitle.append(track.artist ? " · " : "", track.error);
      title.append(subtitle);
      first.append(title);
      const tempo = number(track.bpm);
      const level = energyLevel(track.energy);
      const status = track.status !== "ready" && track.status ? word(track.status) : track.cue_count ?? "-";
      const values = [tempo === null ? "-" : Math.round(tempo), keyLabel(track.key), level ?? "-",
        tags(track, "genre")[0] || "-", tags(track, "mood")[0] || "-",
        number(track.duration) === null ? "-" : clock(track.duration), status];
      for (const [index, value] of values.entries()) {
        const cell = row.insertCell();
        if (index < 3 || index === 5 || typeof value === "number") cell.classList.add("mono");
        if (index > 4) cell.classList.add("dim");
        if (value === "Analyzing") cell.classList.add("signal");
        cell.textContent = value;
      }
      function selectTrack() {
        if (selected !== track.id) {
          selected = track.id;
          renderLibrary();
        }
      }
      row.addEventListener("click", selectTrack);
      title.addEventListener("click", selectTrack);
    });
    return table;
  }

  function renderTrackHeader(track) {
    const head = element("div", "detail-title");
    const info = element("div", "row-main");
    info.append(element("h2", "", track.title));
    const added = track.added ? "added " + new Date(track.added * 1000).toLocaleDateString([], {month: "short", day: "numeric"}) : "";
    info.append(element("p", "row-artist", [track.artist, added].filter(Boolean).join(" · ")));
    head.append(cover(track, {lookup: !demo, eager: true}), info, ratingButton(track, 1, true));
    const labels = element("div", "stat-chips");
    const tempo = number(track.bpm);
    const level = energyLevel(track.energy);
    const key = keyLabel(track.key);
    const values = [[tempo === null ? "" : tempo.toFixed(1), "BPM"], [track.key ? key : "", track.key !== key ? track.key?.replace("minor", "min").replace("major", "maj") : ""],
      [level === null ? "" : "E" + level], [number(track.duration) === null ? "" : clock(track.duration)]];
    for (const [value, meta] of values) {
      if (!value) continue;
      const chip = element("span", "stat-chip mono", value);
      if (meta) chip.append(" ", element("span", "dim", meta));
      labels.append(chip);
    }
    return [head, labels];
  }

  function syncAudition() {
    const available = Boolean(auditionTrack && number(auditionTrack.duration) > 0 && (!demo || auditionTrack.audio));
    const label = auditionLoading ? "Cancel" : auditionActive ? "Pause" : "Play from " + preciseClock(previewAt);
    const glyph = auditionActive ? "pause" : "play";
    if (playControl.dataset.glyph !== glyph) {
      playControl.dataset.glyph = glyph;
      playControl.replaceChildren(icon(glyph), element("span"));
    }
    if (playControl.lastChild.textContent !== label) playControl.lastChild.textContent = label;
    playControl.disabled = !available;
    playControl.title = available ? "" : "Playback requires an imported audio file";
    setText("library-audition-time", auditionActive && !auditionLoading
      ? clock(audio.currentTime) + " / " + clock(auditionTrack.duration) : "Cue " + preciseClock(previewAt));
  }

  function drawAudition() {
    auditionFrame = undefined;
    if (!auditionActive || auditionLoading || audio.paused) return;
    wave.audition(audio.currentTime);
    syncAudition();
    auditionFrame = requestAnimationFrame(drawAudition);
  }

  function stopAudition(release = true) {
    auditionAttempt++;
    auditionActive = auditionLoading = false;
    audio.pause();
    if (release && audio.hasAttribute("src")) {
      audio.removeAttribute("src");
      audio.load();
    }
    if (auditionFrame !== undefined) cancelAnimationFrame(auditionFrame);
    auditionFrame = undefined;
    wave.audition(null);
    setText("library-audition-status", "", true);
    syncAudition();
  }

  async function playFromCue() {
    if (!auditionTrack) return;
    stopDiscoveryPreview();
    const attempt = ++auditionAttempt;
    const original = auditionTrack.audio || "/api/library/" + encodeURIComponent(auditionTrack.id) + "/audio";
    const converted = original + "?convert=true";
    let source = audio.getAttribute("src") === converted ? converted : original;
    auditionActive = auditionLoading = true;
    setText("library-audition-status", "Loading audio…", true);
    syncAudition();
    while (attempt === auditionAttempt) {
      try {
        if (audio.getAttribute("src") !== source) audio.src = source;
        audio.currentTime = previewAt;
        await audio.play();
        if (attempt !== auditionAttempt) return;
        auditionLoading = false;
        setText("library-audition-status", "", true);
        syncAudition();
        drawAudition();
        return;
      } catch (error) {
        if (attempt !== auditionAttempt) return;
        const decodeError = error.name === "NotSupportedError" || [3, 4].includes(audio.error?.code);
        if (!demo && source === original && decodeError) {
          source = converted;
          continue;
        }
        stopAudition();
        setText("library-audition-status", "This file could not play. Try again or reimport the audio.", true);
        return;
      }
    }
  }

  playControl.addEventListener("click", () => {
    if (auditionActive) stopAudition(auditionLoading);
    else playFromCue();
  });
  audio.addEventListener("ended", () => stopAudition(false));
  audio.addEventListener("pause", () => {
    if (auditionActive && !auditionLoading) stopAudition(false);
  });
  audio.addEventListener("error", () => {
    if (!auditionActive || auditionLoading) return;
    stopAudition();
    setText("library-audition-status", "Playback stopped. Try again from the cue.", true);
  });

  function setCueTime(value, seekAudio = true, syncInput = true) {
    const time = byId("cue-input-time");
    const maximum = number(time.max) ?? 1799.99;
    previewAt = clamp(value, 0, maximum);
    if (syncInput) time.value = String(previewAt);
    if (seekAudio && auditionActive) audio.currentTime = previewAt;
    setText("cue-add-time", preciseClock(previewAt));
    wave.update(previewAt);
    syncAudition();
  }

  async function fetchAnalysis(track, key) {
    try {
      const base = "library/" + encodeURIComponent(track.id);
      const [analysis, cues] = await Promise.all([request(base + "/analysis?bands=true", undefined, 25000), request(base + "/cues")]);
      if (analysisKey !== key) return;
      trackAnalysis = {...analysis, cues: [...cues].sort((a, b) => a.time - b.time)};
      wave.set(trackAnalysis, track.duration);
      if (demo && previewAt === 0 && track.id === "low-tide") previewAt = 200.4;
      setCueTime(previewAt, false);
      renderCues();
    } catch {
      if (analysisKey !== key) return;
      byId("cue-list").replaceChildren(empty("Could not load track analysis."));
      const retry = button("Retry", "row-button");
      retry.addEventListener("click", () => fetchAnalysis(track, key));
      byId("cue-list").append(retry);
    }
  }

  function renderCues() {
    const cues = trackAnalysis?.cues || [];
    if (!cues.length) {
      byId("cue-list").replaceChildren(empty("No cues yet. Choose a time to add one."));
      return;
    }
    const list = element("ul", "track-list cues");
    cues.forEach((cue, index) => {
      const custom = cue.source === "dj";
      const row = element("li", custom ? "custom-cue" : "");
      const choose = button("", "cue-row");
      choose.append(element("span", "cue-letter mono", cueLetter(index)),
        element("span", "cue-name-text", cue.label),
        element("span", "cue-source", custom ? "Custom" : "Auto"),
        element("span", "mono soft", clock(cue.time)));
      choose.addEventListener("click", () => setCueTime(cue.time));
      row.append(choose);
      list.append(row);
    });
    byId("cue-list").replaceChildren(list);
  }

  function renderDetail(track) {
    byId("track-panel").hidden = !track;
    if (auditionTrack?.id !== track?.id) {
      auditionTrack = track;
      stopAudition();
    } else auditionTrack = track;
    syncAudition();
    if (!track) {
      analysisKey = undefined;
      return;
    }
    renderInto("track-header", [track, connected, busy.has("rating-" + track.id)], () => renderTrackHeader(track));
    byId("cue-form").hidden = !(number(track.duration) > 0);
    const key = [track.id, track.status, track.cue_count].join(":");
    if (key === analysisKey) return;
    if (analysisKey?.split(":")[0] !== String(track.id)) {
      previewAt = 0;
      byId("cue-form").reset();
      setText("cue-message", "", true);
    }
    analysisKey = key;
    trackAnalysis = null;
    byId("cue-input-time").max = String(Math.max(0, Math.min(1799.99, (number(track.duration) ?? 0) - .01)));
    wave.set(null, track.duration);
    setCueTime(previewAt, false);
    byId("cue-list").replaceChildren(empty("Loading cues…"));
    fetchAnalysis(track, key);
  }

  function renderImport(items) {
    const batch = items.filter(track => imported.includes(track.id));
    const waiting = items.filter(track => ["queued", "analyzing"].includes(track.status));
    const summary = demo ? state.import_summary : null;
    const showBatch = !summary && (uploaded > 0 || waiting.length > 0);
    byId("import-banner").hidden = !summary && !showBatch;
    if (!summary && !showBatch) return;
    const current = batch.length ? batch : waiting;
    const total = summary?.total ?? current.length;
    const done = summary?.done ?? current.filter(track => track.status === "ready").length;
    const pending = summary ? done < total : waiting.length > 0;
    const failed = current.filter(track => track.status === "error").length;
    setText("import-label", summary?.label || (busy.has("import") ? "Uploading audio files" : pending ? "Importing tracks" : "Import complete"));
    setText("import-status", total ? done + " of " + total + " analyzed" + (pending ? " · finding sections, key and cues" : failed ? " · " + failed + " failed" : "")
      : uploaded + (uploaded === 1 ? " file" : " files"));
    const percent = total ? done / total : null;
    progress(byId("import-progress"), percent);
    setText("import-percent", percent === null ? "" : Math.round(percent * 100) + "%");
    byId("import-banner").classList.toggle("importing", pending && percent !== null);
  }

  function renderLibrary() {
    const items = state.library || [];
    const ready = items.filter(track => track.status === "ready").length;
    const query = byId("search").value.trim().toLocaleLowerCase();
    const rows = items.filter(track => matches(track, query));
    if (rows.length && !rows.some(track => track.id === selected)) {
      selected = (rows.find(track => track.id === state.selected_track) || rows[0]).id;
    }
    setText("library-count", connected ? items.length.toLocaleString() + " tracks · " + ready.toLocaleString() + " analyzed" : "");
    libraryFilters(items);
    renderImport(items);
    renderInto("collection", [rows, selected, state.status, state.track?.id, connected, items.length], () => libraryTable(rows));
    renderDetail(rows.find(track => track.id === selected));
  }

  function drawEnergy(context, width, height) {
    const inset = 7;
    const roof = 12;
    const floor = height - 18;
    context.strokeStyle = "#222227";
    context.lineWidth = 1;
    for (let index = 0; index < 4; index++) {
      const y = roof + index / 3 * (floor - roof);
      context.beginPath();
      context.moveTo(0, y);
      context.lineTo(width, y);
      context.stroke();
    }
    const latest = chartValues.at(-1);
    if (latest === undefined) return;
    const min = Math.min(...chartValues);
    const max = Math.max(min + 3, ...chartValues);
    const points = chartValues.map((value, index) => [chartValues.length === 1 ? width - inset
      : inset + index / (chartValues.length - 1) * (width - inset * 2), floor - (value - min) / (max - min) * (floor - roof)]);
    context.beginPath();
    for (const [x, y] of points) context.lineTo(x, y);
    context.strokeStyle = "#e4e3de";
    context.lineWidth = 2.5;
    context.lineJoin = "round";
    context.stroke();
    context.lineTo(points.at(-1)[0], height);
    context.lineTo(points[0][0], height);
    context.closePath();
    context.fillStyle = "rgba(212, 255, 63, .065)";
    context.fill();
    context.beginPath();
    context.fillStyle = "#d4ff3f";
    context.arc(...points.at(-1), 4.5, 0, 2 * Math.PI);
    context.fill();
  }

  function takenInRange(at) {
    const since = range === "week" ? (state.server_time || Date.now() / 1000) - 7 * 86400 : state.started_at || 0;
    return range === "all" || number(at) !== null && at >= since;
  }

  function historyItem(track, now) {
    const row = element("li", "history-row");
    const at = element("span", "mono " + (now ? "signal" : "dim"), now ? "NOW" : timeLabel(track.at, false));
    const info = element("div", "row-main");
    info.append(element("p", "row-title", track.title || "Untitled track"));
    info.append(element("p", "row-artist", [track.artist, track.confirmed === false ? "Tentative match" : ""].filter(Boolean).join(" · ")));
    row.append(at, info, element("span", "mono soft", stats(track) || "-"));
    if (track.id != null) row.append(ratingButton(track, 1));
    return row;
  }

  function savedCard(track) {
    const details = state.saved_details?.[track.id] || {};
    const card = element("article", "discovery-card");
    const top = element("div", "saved-top");
    const info = element("div", "row-main");
    info.append(element("p", "row-title", track.title));
    info.append(element("p", "row-artist", [track.artist, details.at ? "saved " + timeLabel(details.at, false) : ""].filter(Boolean).join(" · ")));
    top.append(previewButton({...details, ...track}), info);
    const bottom = element("div", "split");
    bottom.append(element("span", "mono soft", stats(details)));
    if (details.owned) {
      const status = element("span", "in-library signal", "In library");
      status.append(icon("check"));
      bottom.append(status);
    } else {
      const add = button("Add to library", "secondary");
      add.disabled = busy.has("import") || !connected;
      add.dataset.focus = "add-" + track.id;
      add.addEventListener("click", () => chooseFiles(track));
      bottom.append(add);
    }
    const remove = button("Remove", "text-button saved-remove");
    remove.dataset.focus = "remove-" + track.id;
    remove.disabled = busy.has("saved-" + track.id) || !connected;
    remove.setAttribute("aria-label", "Remove " + track.title + " from saved discoveries");
    remove.addEventListener("click", () => action("saved-" + track.id, () => request("unsave", {id: track.id})));
    top.append(remove);
    card.append(top, bottom);
    return card;
  }

  function tastePanel() {
    const rated = state.feedback || [];
    const liked = rated.filter(track => track.feedback === 1);
    const disliked = rated.filter(track => track.feedback === -1);
    const counts = element("div", "taste-counts");
    for (const [label, total] of [["Liked", liked.length + (state.taste_baseline?.liked || 0)], ["Disliked", disliked.length + (state.taste_baseline?.disliked || 0)]]) {
      const tile = label === "Liked" && liked.length ? button("", "taste-count") : element("div", "taste-count");
      tile.append(element("strong", "mono" + (label === "Liked" ? " signal" : ""), total), element("span", "dim", label));
      if (tile.tagName === "BUTTON") {
        tile.setAttribute("aria-expanded", String(showLiked));
        tile.setAttribute("aria-label", (showLiked ? "Hide" : "Show") + " liked tracks");
        tile.dataset.focus = "liked-tracks";
        tile.addEventListener("click", () => {
          showLiked = !showLiked;
          renderCrate();
        });
      }
      counts.append(tile);
    }
    const library = state.library || [];
    const enriched = liked.map(track => library.find(item => item.id === track.id) ||
      (state.history || []).find(item => item.id === track.id) || state.saved_details?.[track.id] || track);
    const genres = new Map();
    for (const track of enriched) {
      const genre = tags(track, "genre")[0];
      if (genre) genres.set(genre, (genres.get(genre) || 0) + 1);
    }
    const ranked = state.taste_baseline?.bars || [...genres].sort((a, b) => b[1] - a[1]).slice(0, 4)
      .map(([name, count]) => [name, Math.round(count / liked.length * 100)]);
    const result = [counts];
    if (showLiked && liked.length) {
      const list = element("ul", "track-list liked-list");
      for (const track of liked) {
        const row = element("li", "split");
        row.append(element("span", "row-title", track.title), ratingButton(track, 1));
        list.append(row);
      }
      result.push(list);
    }
    result.push(element("h3", "eyebrow", "Leaning toward"));
    if (ranked.length) {
      const meters = element("ul", "track-list taste-meters");
      for (const [label, percent] of ranked) {
        const row = element("li", "taste-row");
        const bar = element("span", "progress");
        const fill = element("span");
        fill.style.width = percent + "%";
        bar.append(fill);
        row.append(element("span", "", label), bar, element("span", "mono dim", percent + "%"));
        meters.append(row);
      }
      result.push(meters);
      const moods = new Map();
      enriched.flatMap(track => textLabels(track.moods, track.mood)).forEach(mood => moods.set(mood, (moods.get(mood) || 0) + 1));
      const chips = [...moods].sort((a, b) => b[1] - a[1]).slice(0, 3).map(([mood]) => mood);
      const bpms = enriched.map(track => number(track.bpm)).filter(tempo => tempo !== null);
      if (bpms.length) {
        const first = Math.round(Math.min(...bpms));
        const last = Math.round(Math.max(...bpms));
        chips.push((first === last ? first : first + "–" + last) + " BPM");
      }
      const tagBox = element("div", "tags");
      tagBox.append(...chips.map(label => element("span", "tag", label)));
      if (state.taste_baseline?.tags) tagBox.replaceChildren(...state.taste_baseline.tags.map(label => element("span", "tag", label)));
      if (tagBox.childElementCount) result.push(tagBox);
    } else result.push(empty("Like tracks with analysis to see your preferences."));
    if (disliked.length) {
      const list = element("ul", "track-list disliked-list");
      for (const track of disliked) {
        const row = element("li", "split");
        const main = element("div", "row-main");
        const details = library.find(item => item.id === track.id) || track;
        const tempo = number(details?.bpm);
        main.append(element("p", "row-title", track.title), element("p", "row-artist",
          [track.artist, tempo === null ? "" : Math.round(tempo), details?.key ? keyLabel(details.key) : ""].filter(Boolean).join(" · ")));
        const undo = button("Undo", "row-button");
        undo.dataset.focus = "undo-" + track.id;
        undo.setAttribute("aria-label", "Undo dislike for " + track.title);
        undo.disabled = !connected || busy.has("rating-" + track.id);
        undo.addEventListener("click", () => rateTrack(track, 0));
        row.append(main, undo);
        list.append(row);
      }
      result.push(element("h3", "eyebrow", "Recently disliked"), list);
    }
    return result;
  }

  function renderCrate() {
    const track = state.status === "locked" ? state.track : null;
    historyRows = (state.history || []).filter(entry => takenInRange(entry.at));
    if (track && range === "set" && !historyRows.length) {
      historyRows = [{...track, at: state.server_time}];
    }
    const visible = showHistory ? historyRows : historyRows.slice(0, 5);
    const start = range === "set" && historyRows.length ? " · started " + timeLabel(state.started_at) : "";
    setText("history-count", historyRows.length ? historyRows.length + (historyRows.length === 1 ? " track" : " tracks") + start : "");
    chartValues = [...historyRows].reverse().filter(item => item.confirmed !== false)
      .map(track => energyLevel(track.energy)).filter(value => value !== null);
    byId("energy-chart").hidden = !chartValues.length;
    if (chartValues.length) {
      setText("energy-range", "E" + chartValues[0] + " → E" + chartValues.at(-1));
      byId("energy-graph").setAttribute("aria-label", "Set energy, " + chartValues.join(", "));
      art();
    }
    renderInto("recent", [visible, track?.id, connected, [...busy]], () => {
      if (!visible.length) return empty(connected ? "Tracks will appear here as you play." : "Waiting for Deckhand to connect.");
      const list = element("ul", "track-list");
      list.append(...visible.map((item, index) => historyItem(item, index === 0 && track?.id === item.id)));
      return list;
    });
    byId("history-actions").hidden = !historyRows.length;
    byId("show-history").hidden = historyRows.length <= 5;
    byId("show-history").setAttribute("aria-expanded", String(showHistory));
    byId("export-history").hidden = !showHistory && historyRows.length > 5;
    setText("show-history", showHistory ? "Show recent tracks" : "Show all " + historyRows.length + " · export tracklist");
    const saved = (state.saved || []).filter(item => {
      const at = state.saved_details?.[item.id]?.at;
      return number(at) === null || takenInRange(at);
    });
    setText("saved-count", saved.length ? saved.length + (range === "set" ? " this set" : " saved") : "");
    renderInto("saved-list", [saved, state.saved_details, connected, [...busy], byId("saved-list").dataset.preview], () =>
      saved.length ? saved.map(savedCard) : empty(connected ? "Save tracks from Discover to revisit them here." : "Waiting for Deckhand to connect."));
    renderInto("taste", [state.feedback, state.library, state.saved_details, connected, showLiked, [...busy]], tastePanel);
    for (const control of document.querySelectorAll("[data-range]")) {
      control.setAttribute("aria-pressed", String(control.dataset.range === range));
    }
  }

  function chooseFiles(target) {
    const files = byId("files");
    importTarget = target;
    files.multiple = !target;
    files.click();
  }

  byId("search").addEventListener("input", renderLibrary);
  byId("choose-files").addEventListener("click", () => chooseFiles());
  byId("files").addEventListener("change", () => {
    const files = [...byId("files").files];
    byId("files").value = "";
    if (!files.length) return;
    const target = importTarget;
    importTarget = undefined;
    uploaded = files.length;
    imported = [];
    if (target) location.hash = "library";
    action("import", async () => {
      const input = new FormData();
      files.forEach(file => input.append("files", file));
      if (target) input.append("saved_id", target.id);
      try {
        const result = await request("import", input);
        const rows = result.files || [];
        imported = rows.filter(row => row.status !== "error").map(row => row.id);
        if (imported.length) {
          selected = imported[0];
          Object.assign(filters, {genre: "", key: "", bpm: "", energy: "", mood: "", liked: false});
          byId("search").value = "";
        }
        const failures = rows.filter(row => row.status === "error");
        const duplicates = rows.filter(row => row.status === "already imported").length;
        const errors = byId("import-errors");
        errors.replaceChildren(...failures.map(row => element("p", "", row.filename + " · " + row.error)));
        errors.hidden = !failures.length;
        const summary = [result.imported + " queued"];
        if (duplicates) summary.push(duplicates + " already in your library");
        if (failures.length) summary.push(failures.length + " failed");
        notify(summary.join(" · "));
      } finally {
        if (!imported.length) uploaded = 0;
      }
    });
  });
  byId("cue-input-time").addEventListener("input", event => {
    const time = number(event.target.value);
    if (time !== null && event.target.validity.valid) {
      setCueTime(time, false, false);
    }
  });
  byId("cue-input-time").addEventListener("change", event => {
    if (event.target.validity.valid) setCueTime(Number(event.target.value));
  });
  byId("cue-form").addEventListener("submit", async event => {
    event.preventDefault();
    const track = (state.library || []).find(item => item.id === selected);
    const label = byId("cue-input-label").value.trim();
    if (!track || !label) {
      setText("cue-message", "Enter a cue name.", true);
      return;
    }
    const time = Number(byId("cue-input-time").value);
    byId("add-cue").disabled = true;
    try {
      const base = "library/" + encodeURIComponent(track.id);
      await request(base + "/cues", {time, label});
      const key = analysisKey;
      await refresh();
      if (selected !== track.id) return;
      byId("cue-input-label").value = "";
      setText("cue-message", "Cue saved.", true);
      if (key === analysisKey) fetchAnalysis(track, key);
    } catch (error) {
      if (selected === track.id) setText("cue-message", error.message, true);
    } finally {
      byId("add-cue").disabled = false;
    }
  });
  document.querySelectorAll("[data-range]").forEach(control => control.addEventListener("click", () => {
    range = control.dataset.range;
    showHistory = false;
    renderCrate();
  }));
  byId("show-history").addEventListener("click", () => { showHistory = !showHistory; renderCrate(); });
  byId("export-history").addEventListener("click", () => {
    const lines = historyRows.slice().reverse().map(track => [timeLabel(track.at), track.artist, track.title, stats(track)].filter(Boolean).join(" · "));
    const file = new Blob([lines.join("\n") + "\n"], {type: "text/plain;charset=utf-8"});
    const link = document.createElement("a");
    link.download = "deckhand-tracklist.txt";
    link.href = URL.createObjectURL(file);
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  });

  return {
    stopAudition,
    render(view, previewId) {
      state = getState();
      connected = isConnected();
      byId("saved-list").dataset.preview = previewId || "";
      if (view === "library") renderLibrary();
      else renderCrate();
    }
  };
}
