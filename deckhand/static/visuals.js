export const byId = id => document.getElementById(id);
export const clamp = (value, low = 0, high = 1) => Math.max(low, Math.min(high, value));

export function element(tag, className = "", value) {
  const node = document.createElement(tag);
  node.className = className;
  if (value !== undefined) node.textContent = value;
  return node;
}

export function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const use = document.createElementNS(svg.namespaceURI, "use");
  svg.setAttribute("aria-hidden", "true");
  use.setAttribute("href", "/static/icons.svg#" + name);
  svg.append(use);
  return svg;
}

export function button(label, className, glyph) {
  const node = element("button", className);
  node.type = "button";
  if (glyph) node.append(icon(glyph));
  if (label) node.append(label);
  return node;
}

export function setText(id, content, optional = false) {
  const node = byId(id);
  const value = String(content ?? "");
  if (node.textContent !== value) node.textContent = value;
  if (optional) node.hidden = !value;
}

export function number(value) {
  if (value === null || value === undefined || value === "") return null;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : null;
}

export function word(value) {
  const phrase = typeof value === "string" ? value.trim().replaceAll("_", " ") : "";
  return phrase ? phrase[0].toUpperCase() + phrase.slice(1) : "";
}

export function clock(seconds) {
  const whole = Math.max(0, Math.floor(seconds));
  return Math.floor(whole / 60) + ":" + String(whole % 60).padStart(2, "0");
}

export function preciseClock(seconds) {
  const tenths = Math.floor(Math.max(0, seconds) * 10 + .0001);
  return clock(tenths / 10) + "." + tenths % 10;
}

export function setClock(seconds) {
  const whole = Math.max(0, Math.floor(seconds));
  return Math.floor(whole / 3600) + ":" + clock(whole % 3600).padStart(5, "0");
}

export function timeLabel(at, withPeriod = true) {
  if (!at) return "";
  const format = new Intl.DateTimeFormat(undefined, {hour: "numeric", minute: "2-digit"});
  return format.formatToParts(new Date(at * 1000))
    .filter(part => withPeriod || part.type !== "dayPeriod")
    .map(part => part.value).join("").trim();
}

export function textLabels(...values) {
  return [...new Set(values.flat().filter(value => typeof value === "string" && value.trim()))];
}

const camelot = {
  min: [5, 12, 7, 2, 9, 4, 11, 6, 1, 8, 3, 10],
  maj: [8, 3, 10, 5, 12, 7, 2, 9, 4, 11, 6, 1]
};

export function keyLabel(key) {
  const match = /^([a-g])\s*(#|♯|b|♭|-flat|-sharp)?\s*(minor|min|major|maj|m)?$/i.exec(key || "");
  if (!match) return key || "-";
  const [, note, accidental, mode = ""] = match;
  const pitch = {c:0, d:2, e:4, f:5, g:7, a:9, b:11}[note.toLowerCase()];
  const shift = accidental ? (["#", "♯", "-sharp"].includes(accidental.toLowerCase()) ? 1 : -1) : 0;
  const minor = /^(m|min|minor)$/.test(mode.toLowerCase());
  return camelot[minor ? "min" : "maj"][(pitch + shift + 12) % 12] + (minor ? "A" : "B");
}

export function energyLevel(value) {
  const parsed = number(value);
  return parsed === null ? null : Math.round(clamp(parsed) * 10);
}

export function stats(track) {
  const tempo = number(track?.bpm);
  const level = energyLevel(track?.energy);
  return [tempo === null ? "" : Math.round(tempo), track?.key ? keyLabel(track.key) : "",
    level === null ? "" : "E" + level].filter(value => value !== "").join(" · ");
}

export function cover(track, {lookup = false, eager = false} = {}) {
  const initials = (track.title || "Track").trim().split(/\s+/).slice(0, 2).map(word => word[0]).join("").toUpperCase();
  const tones = ["moss", "blue", "amber", "plum"];
  const palette = track.tone || tones[Array.from(track.title || "").reduce((sum, letter) => sum + letter.codePointAt(0), 0) % tones.length];
  const node = element("span", "cover", initials);
  node.dataset.tone = palette;
  node.setAttribute("aria-hidden", "true");
  let source = "";
  if (typeof track.artwork === "string" && track.artwork) {
    try {
      const url = new URL(track.artwork, location.origin);
      if (url.origin === location.origin || (url.protocol === "https:" && !url.username && !url.password)) {
        source = url.href;
      }
    } catch {}
  }
  if (lookup && track.id && !source) source = "/api/artwork/" + encodeURIComponent(track.id);
  if (!source) return node;
  const image = element("img", "cover-image");
  image.alt = "";
  image.decoding = "async";
  image.loading = eager ? "eager" : "lazy";
  image.referrerPolicy = "no-referrer";
  image.addEventListener("load", () => node.classList.add("has-image"), {once: true});
  image.addEventListener("error", () => image.remove(), {once: true});
  image.src = source;
  node.append(image);
  return node;
}

export function empty(message, library = false) {
  const node = element("p", "empty", message);
  if (library) {
    const link = element("a", "", "Open library");
    link.href = "#library";
    node.append(" ", link);
  }
  return node;
}

export function cueLetter(index) {
  return index < 26 ? String.fromCharCode(65 + index) : String(index + 1);
}

export function progress(node, amount) {
  if (amount === null) {
    node.removeAttribute("aria-valuenow");
    node.firstElementChild.style.width = "";
  } else {
    const percent = Math.round(clamp(amount) * 100);
    node.setAttribute("aria-valuenow", percent);
    node.firstElementChild.style.width = percent + "%";
  }
}

export function plot(canvas, draw) {
  function repaint() {
    const {width, height} = canvas.getBoundingClientRect();
    if (!width || !height) return;
    const density = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * density);
    canvas.height = Math.round(height * density);
    const context = canvas.getContext("2d");
    context.scale(density, density);
    draw(context, width, height);
  }
  new ResizeObserver(repaint).observe(canvas);
  return repaint;
}

export function makeWave(container, {preview = false, seek} = {}) {
  const flags = element("div", "cue-flags");
  const surface = element("div", "waveform");
  const canvas = element("canvas");
  const played = element("div", "played-wave");
  const playhead = element("span", "playhead");
  const auditionHead = element("span", "audition-playhead");
  const ruler = element("div", "wave-ruler mono");
  const sectionsBar = element("div", "section-bar");
  auditionHead.hidden = true;
  ruler.hidden = true;
  canvas.setAttribute("role", "img");
  canvas.setAttribute("aria-label", preview ? "Track waveform, showing bass, mids and highs" : "Track waveform");
  surface.append(canvas, played, playhead);
  if (preview) surface.append(auditionHead);
  if (seek) {
    const slider = element("input", "wave-seek");
    slider.type = "range";
    slider.min = "0";
    slider.step = ".01";
    slider.setAttribute("aria-label", "Cue position");
    slider.addEventListener("input", () => seek(Number(slider.value), false));
    slider.addEventListener("change", () => seek(Number(slider.value), true));
    surface.append(slider);
  }
  container.replaceChildren(flags, surface, ruler, sectionsBar);
  let peaks = [], colored = [], duration = 0, sections = [], markers = [], matchKey = "", highlightKey = "";
  const repaint = plot(canvas, (context, width, height) => {
    const middle = height / 2;
    if (preview) {
      context.strokeStyle = "#26262b";
      context.beginPath();
      for (let index = 1; index < 4; index++) {
        const x = Math.round(index * width / 4) + .5;
        context.moveTo(x, 0);
        context.lineTo(x, height);
      }
      context.moveTo(0, middle + .5);
      context.lineTo(width, middle + .5);
      context.stroke();
    }
    if (preview && colored.length) {
      const palette = ["#f9756e", "#86d989", "#66b7fa"];
      const columns = Math.ceil(width);
      for (let index = 0; index < columns; index++) {
        const features = colored[Math.floor(index * colored.length / columns)];
        const [peak, ...spectrum] = features;
        const energy = spectrum.map(value => Math.sqrt(clamp(value)));
        const total = energy.reduce((sum, value) => sum + value, 0);
        const amplitude = Math.pow(clamp(peak), .85) * middle * .9;
        if (!total || amplitude < .25) continue;
        let edge = amplitude;
        for (const [band, value] of energy.entries()) {
          const depth = amplitude * value / total;
          if (!depth) continue;
          context.fillStyle = palette[band];
          context.fillRect(index, middle - edge, 1.05, depth + .25);
          context.fillRect(index, middle + edge - depth, 1.05, depth + .25);
          edge -= depth;
        }
      }
      return;
    }
    context.fillStyle = preview ? "#c9c9cf" : "#e4e3de";
    if (!peaks.length) {
      context.fillStyle = "#2c2c33";
      context.fillRect(0, middle, width, 1);
      return;
    }
    const sampleX = index => index * width / Math.max(1, peaks.length - 1);
    const magnitude = index => clamp(peaks[index]) * middle * .96;
    context.beginPath();
    peaks.forEach((_, index) => context.lineTo(sampleX(index), middle - magnitude(index)));
    for (let index = peaks.length - 1; index >= 0; index--) {
      context.lineTo(sampleX(index), middle + magnitude(index));
    }
    context.closePath();
    context.fill();
  });
  function drawMarkers(next) {
    const signature = next ? next.time + next.label : "";
    if (signature === matchKey) return;
    matchKey = signature;
    const selected = markers.findIndex(cue => Math.abs(cue.time - next?.time) < .08 && cue.label === next.label);
    flags.replaceChildren(...markers.map((cue, index) => {
      const active = index === selected;
      const label = cueLetter(index);
      const marker = element("span", "cue-flag", active && !preview ? label + " · " + cue.label : label);
      marker.classList.toggle("next", active && !preview);
      marker.classList.toggle("custom", preview && cue.source === "dj");
      marker.title = cue.label + " · " + clock(cue.time);
      marker.style.left = clamp(cue.time / duration, 0, active && !preview ? .76 : .95) * 100 + "%";
      return marker;
    }));
  }
  return {
    set(analysis, trackDuration) {
      duration = number(trackDuration) || 0;
      peaks = analysis?.waveform || [];
      colored = analysis?.waveform_bands || [];
      markers = duration ? (analysis?.cues || []).filter(cue => cue.time >= 0 && cue.time <= duration) : [];
      sections = duration ? (analysis?.sections || []).filter(part => part.end > part.start) : [];
      sectionsBar.replaceChildren(...sections.map(part => {
        const block = element("span", "section-block", part.label);
        block.style.flexGrow = part.end - part.start;
        block.dataset.kind = /drop/i.test(part.label) ? "drop" : /break/i.test(part.label) ? "break"
          : /build|groove/i.test(part.label) ? "build" : "rest";
        block.title = part.label;
        return block;
      }));
      const slider = surface.querySelector("input");
      if (slider) {
        slider.disabled = !duration;
        slider.max = String(Math.max(0, duration - .01));
      }
      if (preview) {
        sectionsBar.hidden = !sections.length;
        ruler.hidden = !duration;
        ruler.replaceChildren(...Array.from({length: 5}, (_, index) => element("span", "", clock(index * duration / 4))));
      }
      highlightKey = "";
      matchKey = null;
      drawMarkers(null);
      repaint();
    },
    update(at, next) {
      drawMarkers(next);
      const valid = duration > 0 && at !== null;
      const percent = valid ? clamp(at / duration) * 100 + "%" : "0%";
      playhead.hidden = !valid;
      surface.style.setProperty("--position", percent);
      const slider = surface.querySelector("input");
      if (slider && valid && Number(slider.value) !== at) slider.value = at;
      if (slider && valid) slider.setAttribute("aria-valuetext", preciseClock(at));
      const index = valid ? sections.findIndex(part => at >= part.start && at < part.end) : -1;
      if (index !== highlightKey) {
        highlightKey = index;
        Array.from(sectionsBar.children).forEach((node, section) => node.classList.toggle("current", section === index));
      }
    },
    audition(at) {
      auditionHead.hidden = !duration || at === null;
      if (!auditionHead.hidden) surface.style.setProperty("--audition-position", clamp(at / duration) * 100 + "%");
    },
    cueIndex(cue) {
      return cue ? markers.findIndex(marker => Math.abs(marker.time - cue.time) < .08 && marker.label === cue.label) : -1;
    }
  };
}
