export function createDemo() {
  const makeTrack = (id, title, artist, bpm, key, level, genre, mood, duration, cue_count, tone) => ({
    id, title, artist, bpm, key, energy: level / 10, genre, mood, duration, cue_count, tone, status: "ready", feedback: 0
  });
  const current = makeTrack("pressure-point", "Pressure Point", "Okto", 126, "A minor", 7, "Tech House", "Driving", 392, 6);
  Object.assign(current, {position: 258, rate: 1, confidence: .99, source: "crate", section: "Build", version: "Extended Mix",
    artwork: "/static/demo-art/pressure-point.jpg", moods: ["Driving", "Dark"]});
  const lowTide = makeTrack("low-tide", "Low Tide", "Marlo Reyes", 126, "A minor", 7, "Tech House", "Rolling", 365, 6, "moss");
  Object.assign(lowTide, {score: 96, reason: "Similar energy", moods: ["Rolling", "Driving", "Dark"],
    tip: "Bring it in at its intro when this hits the Outro, in 1:48.", phone_tip: "Mix in at its intro when this hits the Outro."});
  const glass = makeTrack("glass-floor", "Glass Floor", "June Harlow", 127, "E minor", 7, "Tech House", "Driving", 348, 6, "blue");
  Object.assign(glass, {score: 92, reason: "Similar energy", moods: ["Driving", "Dark"]});
  const night = makeTrack("night-bus", "Night Bus", "Kaia Vale", 126, "C major", 7, "House", "Uplifting", 380, 4, "amber");
  Object.assign(night, {score: 88, reason: "Similar energy", moods: ["Uplifting", "Driving"]});
  const hands = makeTrack("hands-up-slow", "Hands Up Slow", "Dax Monroe", 125, "D minor", 6, "Minimal", "Groovy", 422, 5, "plum");
  Object.assign(hands, {score: 85, reason: "Lower energy", moods: ["Groovy", "Dark"]});
  const aroundTheWorld = makeTrack("around-the-world", "Around the World", "Daft Punk", 121, "E minor", 6, "House", "Groovy", 429);
  Object.assign(aroundTheWorld, {
    score: 91, reason: "Lower energy · Similar sound",
    artwork: "https://is1-ssl.mzstatic.com/image/thumb/Features115/v4/34/8d/c7/348dc71c-d75e-9baf-671a-994e9e74b018/dj.pimdxdmf.jpg/400x400cc.jpg"
  });
  const oneMoreTime = makeTrack("one-more-time", "One More Time", "Daft Punk", 123, "D major", 7, "House", "Uplifting", 320);
  Object.assign(oneMoreTime, {
    score: 94, reason: "Similar energy · Similar sound",
    artwork: "https://is1-ssl.mzstatic.com/image/thumb/Music221/v4/fd/4a/77/fd4a77db-0ebc-d043-41a2-f32fa1bb0fb4/dj.qrikkdwj.jpg/400x400cc.jpg"
  });
  const strobe = makeTrack("strobe", "Strobe", "deadmau5", 128, "G sharp minor", 8, "Melodic", "Driving", 637);
  Object.assign(strobe, {
    score: 93, reason: "Higher energy · Similar sound",
    artwork: "https://is1-ssl.mzstatic.com/image/thumb/Music115/v4/71/03/57/7103575e-1ec3-6ff1-8bff-8eaf7b83deee/05099968792756.jpg/400x400cc.jpg"
  });
  const back = makeTrack("back-room", "Back Room", "Theo Marsh", 126, "A minor", 6, "Tech House", "Groovy", 339, 4);
  const tin = makeTrack("tin-roof", "Tin Roof", "Bruno Ferra", 128, "A minor", 8, "Tech House", "Peak", 386);
  tin.status = "analyzing";
  const beacon = makeTrack("beacon", "Beacon", "Ivo Grant", 128, "A minor", 8, "Tech House", "Dark", 389);
  Object.assign(beacon, {score: 93, reason: "Higher energy · Compatible keys", moods: ["Dark", "Driving"]});
  const tension = makeTrack("tension-map", "Tension Map", "Sela Moss", 130, "E minor", 9, "Tech House", "Driving", 401);
  Object.assign(tension, {score: 87, reason: "Higher energy · Similar sound"});
  const copper = makeTrack("copper-wire", "Copper Wire", "Sela Moss", 126, "A minor", 7, "Tech House", "Dark", 372);
  const underpass = makeTrack("underpass", "Underpass", "Remy Okafor", 127, "E minor", 7, "Tech House", "Driving", 363);
  const lantern = makeTrack("lantern-room", "Lantern Room", "Ivo Grant", 124, "G minor", 5, "House", "Groovy", 319);
  const slow = makeTrack("slow-burn", "Slow Burn Theory", "Mae Cortez", 123, "G minor", 4, "Minimal", "Dark", 354);
  const history = [current, back,
    makeTrack("static-bloom", "Static Bloom", "Nadia Pell", 125, "D minor", 6),
    makeTrack("warm-concrete", "Warm Concrete", "Lio Tanaka", 124, "D minor", 5),
    makeTrack("ferris", "Ferris", "June Harlow", 124, "D minor", 6),
    makeTrack("fold", "Fold", "Mae Cortez", 123, "G minor", 5),
    makeTrack("after-dark", "After Dark", "Sela Moss", 123, "G minor", 6),
    makeTrack("side-door", "Side Door", "Ivo Grant", 123, "G minor", 5),
    makeTrack("calling", "Calling", "Mina Rush", 122, "C minor", 5),
    makeTrack("below", "Below the Surface", "Theo Marsh", 122, "C minor", 4),
    makeTrack("opening", "Opening Hours", "Lio Tanaka", 122, "C minor", 4)
  ];
  const disliked = [makeTrack("big-room-signal", "Big Room Signal", "Ana Brisk", 130, "B minor", 9),
    makeTrack("sunday-choir", "Sunday Choir", "Remy Okafor", 122, "D-flat major", 5)];
  const all = [...new Map([current, lowTide, glass, night, hands, aroundTheWorld, oneMoreTime, strobe,
    back, tin, beacon, tension, copper, underpass,
    lantern, slow, ...history, ...disliked].map(track => [track.id, track])).values()];
  const minute = offsets => instant - offsets * 60;
  const date = new Date(2026, 10, 29, 0, 14, 40);
  const instant = date.getTime() / 1000;
  lowTide.added = new Date(2026, 10, 28, 14).getTime() / 1000;
  const liked = [lowTide, night, back, history[4]];
  liked.forEach(track => { track.feedback = 1; });
  disliked.forEach(track => { track.feedback = -1; });
  const library = [current, lowTide, glass, night, hands, back, tin,
    {...copper, id: "copper-local", status: "queued", feedback: 0}, aroundTheWorld, oneMoreTime, strobe, beacon, tension];
  const saved = [copper, underpass, lantern, slow];
  const savedAt = new Map(saved.map((track, index) => [track.id, minute([7, 19, 43, 62][index])]));
  const owned = new Set([lantern.id]);

  const parts = (labels, ticks) => labels.map((label, index) => ({label, start: ticks[index], end: ticks[index + 1]}));
  const points = (labels, ticks) => labels.map((label, index) => ({label, time: ticks[index], source: label === "Vocal in" ? "dj" : "model"}));
  function waveform(envelope, seed) {
    return Array.from({length: 151}, (_, index) => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return envelope.find(([end]) => index / 150 <= end)[1] * (.75 + seed / 2 ** 32 * .25);
    });
  }
  const analysis = {
    [current.id]: {
      sections: parts(["Intro", "Build", "Drop", "Break", "Build", "Drop 2", "Outro"], [0, 61, 122, 182, 243.2, 273, 334, 392]),
      cues: points(["Intro", "Build", "Drop", "Break", "Drop 2", "Outro"], [0, 61, 122, 182, 273, 304]),
      waveform: waveform([[.15, .29], [.30, .52], [.465, .84], [.62, .29], [.69, .54], [.85, .88], [.91, .33], [1, .20]], 44)
    },
    [lowTide.id]: {
      sections: parts(["Intro", "Groove", "Break", "Drop", "Outro"], [0, 61, 122, 167, 293, 365]),
      cues: points(["Intro", "Groove", "Break", "Drop", "Vocal in", "Outro"], [0, 61, 122, 167, 200.4, 293]),
      waveform: waveform([[.16, .31], [.334, .64], [.46, .33], [.804, .83], [.93, .30], [1, .16]], 109)
    }
  };
  const demoWave = analysis[lowTide.id];
  demoWave.waveform_bands = demoWave.waveform.map((peak, index) => {
    const position = index / demoWave.waveform.length;
    if (position < .16 || position > .80) return [peak, .16, .44, .40];
    if (position > .33 && position < .46) return [peak, .08, .29, .63];
    return [peak, .62 + .17 * Math.sin(index * 2), .29, .09];
  });
  let direction = "hold", mode = "manual", selections = {genre: ["Tech House"], mood: ["Driving", "Dark"]};
  let changedFilters = false;

  function read() {
    const fits = track => !changedFilters || ["genre", "mood"].every(field =>
      !selections[field].length || [track[field], ...(track[field + "s"] || [])].some(label => selections[field].includes(label)));
    const ranks = {lower: [aroundTheWorld, hands, back], hold: [oneMoreTime, lowTide, glass, night], raise: [strobe, beacon, tension]};
    const energyGroups = Object.fromEntries(Object.entries(ranks).map(([movement, tracks]) => [movement, tracks.filter(fits)]));
    const feedback = all.filter(track => track.feedback).map(track => ({...track}));
    return {
      status: "locked", mic: "connected", direction, recognition_mode: mode, started_at: instant - 4360, server_time: instant,
      track: {...current}, features: {bpm: 126, key: current.key, energy: .7},
      recognition: {input_dbfs: -8, phase: "local_match", window_seconds: 12, required_seconds: 12},
      recognition_library_count: library.filter(track => track.status === "ready").length,
      recommendation_options: {genres: ["Tech House", "House", "Minimal", "Melodic"], moods: ["Driving", "Dark", "Groovy", "Uplifting"]},
      recommendation_filters: selections, recommendation_anchor: current,
      beat: {bpm: 126, bar: 136, beat_in_bar: 3, period: 60 / 126, phase: .06, valid_for: 8},
      cue: {...analysis[current.id].cues[4], seconds: 15}, following_cue: {label: "Outro", seconds: 46},
      library: library.map(track => ({...track})), selected_track: lowTide.id,
      import_summary: {label: "Importing from Rekordbox", done: 18, total: 24},
      history: history.map((track, index) => ({...track, at: minute([0, 10, 16, 23, 30, 35, 41, 48, 55, 63, 69][index])})),
      energy_groups: energyGroups, discovery: [copper, underpass, slow].filter(fits), saved: [...saved],
      saved_details: Object.fromEntries(all.map(track => [track.id, {...track, at: savedAt.get(track.id), owned: owned.has(track.id)}])),
      feedback, taste_baseline: {liked: 138, disliked: 16, bars: [["Tech House", 46], ["House", 22], ["Minimal", 14], ["Melodic", 10]],
        tags: ["Rolling bass", "Minor keys", "124–128 BPM", "Dry vocals"]}
    };
  }

  return {
    request(path, payload) {
      if (path === "state") return structuredClone(read());
      if (path === "audio-inputs") return {devices: []};
      if (path === "direction") direction = payload.direction;
      if (path === "recognition-mode") mode = payload.mode;
      if (path === "recognize") return {accepted: false, reason: "Switch to the live booth to identify audio."};
      if (path === "recommendation-filters") {
        selections = payload;
        changedFilters = true;
      }
      if (path === "feedback") {
        const track = all.find(item => item.id === payload.id);
        if (track) track.feedback = payload.value;
      }
      if (path === "save" && !saved.some(item => item.id === payload.id)) {
        saved.unshift(all.find(track => track.id === payload.id));
        savedAt.set(payload.id, instant);
      }
      if (path === "unsave") {
        const index = saved.findIndex(item => item.id === payload.id);
        if (index >= 0) saved.splice(index, 1);
      }
      if (path === "import") throw new Error("Open the live booth to import audio files.");
      if (path.startsWith("library/")) {
        const [, id, view] = path.split("?")[0].split("/");
        const details = analysis[id] ||= {sections: [], waveform: [], cues: []};
        if (view === "analysis") return structuredClone(details);
        if (payload) {
          details.cues = [...details.cues.filter(cue => cue.time !== payload.time), {...payload, source: "dj"}];
          const track = all.find(item => item.id === id);
          if (track) track.cue_count = details.cues.length;
        } else return structuredClone(details.cues);
      }
      return {};
    }
  };
}
