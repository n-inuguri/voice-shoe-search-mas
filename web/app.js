/**
 * Push-to-talk, a results grid, and the assistant's voice.
 *
 * The browser does three things: capture raw audio, POST it as a WAV, and
 * render the server-sent events a turn produces. Those events are the same
 * ones the eval harness consumes, so what is on screen is what the numbers
 * are computed from.
 */

const SILENCE_RMS = 0.01; // Measured, not guessed. See speech/capture.py.
const MIN_SECONDS = 0.35;

const state = {
  sessionId: null,
  context: null,
  stream: null,
  node: null,
  source: null,
  chunks: [],
  recording: false,
  busy: false,
};

const el = (id) => document.getElementById(id);
const status = (text, kind = "") => {
  const node = el("status");
  node.textContent = text;
  node.className = `status ${kind}`;
};

async function newSession() {
  const response = await fetch("/api/session", { method: "POST" });
  state.sessionId = (await response.json()).session_id;
  el("turns").innerHTML = "";
  el("grid").innerHTML = "";
  el("meta").textContent = "";
  status(`session ${state.sessionId} — hold the button, or hold space`);
}

/** Lazily open the microphone: browsers only grant it on a user gesture. */
async function ensureMic() {
  if (state.context) return;
  state.stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
  });
  state.context = new AudioContext();
  await state.context.audioWorklet.addModule("/static/recorder-worklet.js");
  state.source = state.context.createMediaStreamSource(state.stream);
  state.node = new AudioWorkletNode(state.context, "recorder");
  state.node.port.onmessage = (event) => {
    if (state.recording) state.chunks.push(event.data);
  };
  state.source.connect(state.node);
  // Connected to the destination with zero gain: some browsers stop
  // delivering blocks to a node whose output goes nowhere, and we certainly
  // do not want the microphone echoing out of the speakers.
  const mute = state.context.createGain();
  mute.gain.value = 0;
  state.node.connect(mute).connect(state.context.destination);
}

function encodeWav(chunks, sampleRate) {
  let length = 0;
  for (const chunk of chunks) length += chunk.length;
  const samples = new Float32Array(length);
  let offset = 0;
  for (const chunk of chunks) {
    samples.set(chunk, offset);
    offset += chunk.length;
  }

  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const ascii = (at, text) => {
    for (let i = 0; i < text.length; i += 1) view.setUint8(at + i, text.charCodeAt(i));
  };
  ascii(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  ascii(8, "WAVEfmt ");
  view.setUint32(16, 16, true); // PCM header size
  view.setUint16(20, 1, true); // format: integer PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // byte rate
  view.setUint16(32, 2, true); // block align
  view.setUint16(34, 16, true); // bits per sample
  ascii(36, "data");
  view.setUint32(40, samples.length * 2, true);

  for (let i = 0; i < samples.length; i += 1) {
    const clamped = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, clamped * 0x7fff, true);
  }
  return { blob: new Blob([buffer], { type: "audio/wav" }), samples };
}

function rms(samples) {
  let total = 0;
  for (let i = 0; i < samples.length; i += 1) total += samples[i] * samples[i];
  return Math.sqrt(total / Math.max(1, samples.length));
}

async function startRecording() {
  if (state.recording || state.busy) return;
  try {
    await ensureMic();
  } catch (error) {
    status(`no microphone: ${error.message}`, "error");
    return;
  }
  if (state.context.state === "suspended") await state.context.resume();
  state.chunks = [];
  state.recording = true;
  el("talk").classList.add("live");
  status("listening…");
}

async function stopRecording() {
  if (!state.recording) return;
  state.recording = false;
  el("talk").classList.remove("live");

  const rate = state.context.sampleRate;
  const { blob, samples } = encodeWav(state.chunks, rate);
  const seconds = samples.length / rate;

  // The same two guards the recorder script learned to need: a key released
  // early, and a room mistaken for speech.
  if (seconds < MIN_SECONDS) {
    status(`only ${seconds.toFixed(2)}s — hold it a little longer`, "warn");
    return;
  }
  if (rms(samples) < SILENCE_RMS) {
    status("that was silence — is the right microphone selected?", "warn");
    return;
  }

  status(`thinking… (${seconds.toFixed(1)}s of audio)`);
  await sendTurn(blob);
}

async function sendTurn(blob) {
  state.busy = true;
  el("talk").disabled = true;
  try {
    const response = await fetch(`/api/turn/${state.sessionId}`, {
      method: "POST",
      headers: { "Content-Type": "audio/wav" },
      body: blob,
    });
    if (!response.ok) throw new Error(`server said ${response.status}`);
    await readEvents(response.body);
  } catch (error) {
    status(`turn failed: ${error.message}`, "error");
  } finally {
    state.busy = false;
    el("talk").disabled = false;
  }
}

/** Read `data: {...}` frames as they arrive, without waiting for the end. */
async function readEvents(body) {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.split("\n\n");
    buffer = frames.pop();
    for (const frame of frames) {
      const line = frame.split("\n").find((l) => l.startsWith("data: "));
      if (line) handleEvent(JSON.parse(line.slice(6)));
    }
  }
}

function handleEvent(event) {
  if (event.type === "transcript") {
    addTurn("you", event.text, `${event.ms} ms`);
    status("searching…");
  } else if (event.type === "speak") {
    addTurn("assistant", event.text);
    if (event.audio) new Audio(event.audio).play().catch(() => {});
  } else if (event.type === "results") {
    renderGrid(event.items, event.strategy);
  } else if (event.type === "done") {
    status(`done: ${event.reason}`, "done");
  } else if (event.type === "turn_end") {
    status(`turn ${event.turn} — hold to talk again`);
  } else if (event.type === "error") {
    status(event.message, "error");
  }
}

function addTurn(who, text, note = "") {
  const row = document.createElement("div");
  row.className = `turn ${who}`;
  row.innerHTML = `<span class="who">${who}</span><span class="said"></span><span class="note">${note}</span>`;
  row.querySelector(".said").textContent = text;
  el("turns").appendChild(row);
  row.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function renderGrid(items, strategy) {
  el("meta").textContent = `${items.length} results · ${strategy}`;
  const grid = el("grid");
  grid.innerHTML = "";
  for (const item of items) {
    const card = document.createElement("figure");
    card.className = "card";
    const facts = [item.brand, item.sub_category, item.material, item.closure, item.gender]
      .filter(Boolean)
      .join(" · ");
    card.innerHTML = `
      <img src="${item.image}" alt="" loading="lazy">
      <figcaption>
        <span class="rank">${item.rank}</span>
        <span class="facts"></span>
      </figcaption>`;
    card.querySelector(".facts").textContent = facts || item.id;
    grid.appendChild(card);
  }
}

el("talk").addEventListener("pointerdown", startRecording);
el("talk").addEventListener("pointerup", stopRecording);
el("talk").addEventListener("pointerleave", stopRecording);
el("reset").addEventListener("click", newSession);

// Space as push-to-talk, ignoring the auto-repeat a held key produces.
document.addEventListener("keydown", (event) => {
  if (event.code === "Space" && !event.repeat && event.target.tagName !== "BUTTON") {
    event.preventDefault();
    startRecording();
  }
});
document.addEventListener("keyup", (event) => {
  if (event.code === "Space") stopRecording();
});

fetch("/api/health")
  .then((r) => r.json())
  .then((health) => {
    el("health").textContent = `${health.architecture} · ${health.llm} · ${health.stt}`;
    if (!health.llm_available) {
      status("Ollama is not reachable — run `ollama serve`", "error");
    }
  })
  .catch(() => {});

newSession();
