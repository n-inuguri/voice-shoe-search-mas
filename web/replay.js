/* Replay two recorded arms side by side, turn by turn.
 *
 * Every number on screen comes from /api, which recomputes it from the run
 * file. Nothing is written down here: the viewer illustrates the gate table
 * and must not be able to disagree with it.
 */

const el = (id) => document.getElementById(id);
const state = { arms: [], targets: [], turn: 0, left: null, right: null };

/* The whole selection lives in the URL, so a demo opens on the turn that makes
 * the point instead of being clicked into position in front of an audience,
 * and a finding can be sent to someone as a link. */
const params = () => new URLSearchParams(location.hash.slice(1));

function remember() {
  const next = new URLSearchParams({
    left: el("left-arm").value,
    lv: el("left-variant").value,
    right: el("right-arm").value,
    rv: el("right-variant").value,
    target: el("target").value,
    turn: String(state.turn + 1),
  });
  history.replaceState(null, "", `#${next}`);
}

function option(value, label) {
  const o = document.createElement("option");
  o.value = value;
  o.textContent = label ?? value;
  return o;
}

function fill(select, values, labels) {
  const keep = select.value;
  select.replaceChildren(...values.map((v, i) => option(v, labels ? labels[i] : v)));
  if (values.includes(keep)) select.value = keep;
}

async function get(path) {
  const response = await fetch(path);
  if (!response.ok) return null;
  return response.json();
}

function constraintText(constraints) {
  return Object.entries(constraints)
    .map(([slot, values]) => `${slot}: ${values.join(" or ")}`)
    .join(" · ");
}

function tile(item) {
  const card = document.createElement("figure");
  card.className = "card" + (item.is_target ? " is-target" : "");

  const img = document.createElement("img");
  img.src = `/api/image/${item.id}.jpg`;
  img.alt = item.sub_category || item.id;
  img.loading = "lazy";
  card.append(img);

  const caption = document.createElement("figcaption");
  const rank = document.createElement("span");
  rank.className = "rank";
  rank.textContent = item.rank;

  const facts = document.createElement("span");
  facts.className = "facts";
  const bits = [item.gender.join("/"), item.material.join("/"), item.closure.join("/")];
  facts.textContent = bits.filter(Boolean).join(" · ") || item.id;

  caption.append(rank, facts);
  card.append(caption);

  // Glyph plus word, never colour alone: this is the judgement the page score
  // is made of, and it has to survive a colourblind reader and a projector.
  const mark = document.createElement("span");
  mark.className = "mark " + (item.satisfies ? "yes" : "no");
  mark.textContent = item.satisfies ? "✓ matches" : "✗ no";
  card.append(mark);

  if (item.is_target) {
    const flag = document.createElement("span");
    flag.className = "target-flag";
    flag.textContent = "the hidden target";
    card.append(flag);
  }
  return card;
}

function renderPane(node, view, turnIndex) {
  node.replaceChildren();
  if (!view) {
    node.append(Object.assign(document.createElement("p"), {
      className: "meta", textContent: "this arm did not run that target",
    }));
    return;
  }
  const turn = view.turns[Math.min(turnIndex, view.turns.length - 1)];

  const head = document.createElement("div");
  head.className = "pane-head";
  const title = document.createElement("h2");
  title.textContent = `${view.variant} · ${view.thinker}`;
  const score = document.createElement("span");
  score.className = "score";
  score.textContent = `best page ${view.best_page === null ? "n/a" : view.best_page.toFixed(3)}`;
  head.append(title, score);

  const meta = document.createElement("p");
  meta.className = "meta";
  meta.textContent =
    `${view.hosted ? "hosted" : "local"} · ${view.model_calls} model calls · ` +
    `${view.turns.length} turns · satisfied@5 ${view.satisfied_at["5"] ? "yes" : "no"}`;

  const said = document.createElement("blockquote");
  said.className = "said";
  said.textContent = turn.utterance || "(no utterance)";

  const reply = document.createElement("p");
  reply.className = "reply";
  reply.textContent = turn.spoken.join(" ") || "(said nothing)";

  const line = document.createElement("p");
  line.className = "meta";
  line.textContent =
    `turn ${turn.turn} · ${turn.strategy || "no search"} · ` +
    `page ${turn.precision === null ? "n/a" : turn.precision.toFixed(3)} · ${turn.ms} ms`;

  const grid = document.createElement("div");
  grid.className = "grid";
  grid.append(...turn.items.map(tile));
  if (!turn.items.length) {
    grid.append(Object.assign(document.createElement("p"), {
      className: "meta", textContent: "no results on this turn",
    }));
  }

  node.append(head, meta, said, reply, line, grid);
}

async function load() {
  const left = el("left-arm").value;
  const right = el("right-arm").value;
  const lv = el("left-variant").value;
  const rv = el("right-variant").value;
  const target = el("target").value;
  if (!left || !right || !target) return;

  const [a, b] = await Promise.all([
    get(`/api/session?arm=${encodeURIComponent(left)}&variant=${lv}&target=${target}`),
    get(`/api/session?arm=${encodeURIComponent(right)}&variant=${rv}&target=${target}`),
  ]);
  state.left = a;
  state.right = b;
  const longest = Math.max(a?.turns.length ?? 0, b?.turns.length ?? 0);
  state.turn = Math.min(state.turn, Math.max(longest - 1, 0));

  const constraints = a?.constraints || b?.constraints || {};
  el("brief").textContent =
    `${target} (${a?.band || b?.band}) wants: ${constraintText(constraints)}`;
  render();
}

function render() {
  renderPane(el("left-pane"), state.left, state.turn);
  renderPane(el("right-pane"), state.right, state.turn);
  const longest = Math.max(state.left?.turns.length ?? 0, state.right?.turns.length ?? 0);
  el("turn-label").textContent = `turn ${state.turn + 1} of ${longest}`;
  el("prev").disabled = state.turn === 0;
  el("next").disabled = state.turn >= longest - 1;
  remember();
}

/* The variant list belongs to the arm, not to the page. The ladder arms ran
 * the three parity architectures; the all-architectures arm ran six. A fixed
 * list would offer a variant the selected arm never ran, and the comparison
 * would come back empty with nothing on screen to say why. */
function variantsFor(label) {
  return state.arms.find((arm) => arm.label === label)?.variants ?? [];
}

function syncVariants(armId, variantId, fallback) {
  const options = variantsFor(el(armId).value);
  fill(el(variantId), options);
  if (!options.includes(el(variantId).value) && options.includes(fallback)) {
    el(variantId).value = fallback;
  }
}

async function loadTargets() {
  syncVariants("left-arm", "left-variant", "V3");
  syncVariants("right-arm", "right-variant", "V3");
  const left = el("left-arm").value;
  const right = el("right-arm").value;
  const data = await get(
    `/api/compare?left=${encodeURIComponent(left)}&right=${encodeURIComponent(right)}` +
    `&left_variant=${el("left-variant").value}&right_variant=${el("right-variant").value}`
  );
  state.targets = data?.targets ?? [];
  const wanted = params().get("target");
  // Already sorted by the server, widest gap first, so the default selection
  // is the clearest example rather than whichever target sorts lowest.
  fill(
    el("target"),
    state.targets.map((t) => t.target_id),
    state.targets.map((t) => `${t.target_id}  (${t.left.toFixed(2)} vs ${t.right.toFixed(2)})`)
  );
  if (wanted && state.targets.some((t) => t.target_id === wanted)) el("target").value = wanted;
  el("status").textContent = `${state.targets.length} targets both arms ran`;
  state.turn = Math.max(0, Number(params().get("turn") || 1) - 1);
  await load();
}

async function start() {
  const data = await get("/api/arms");
  state.arms = data?.arms ?? [];
  if (!state.arms.length) {
    el("status").textContent = "no run files on disk";
    return;
  }
  const labels = state.arms.map((a) => a.label);
  fill(el("left-arm"), labels);
  fill(el("right-arm"), labels);

  // The default is the comparison the report makes: the frontier arm's
  // specialist team against the same team on the laptop.
  const given = params();
  const pick = (id, value) => {
    if (value && [...el(id).options].some((o) => o.value === value)) el(id).value = value;
  };
  el("left-arm").value = labels.includes("sonnet-5-5") ? "sonnet-5-5" : labels[labels.length - 1];
  el("right-arm").value = labels[0];
  pick("left-arm", given.get("left"));
  pick("right-arm", given.get("right"));
  // The variant options depend on the arms just chosen, so they are filled
  // before the hash is read: a link naming V0 must find V0 on the menu.
  syncVariants("left-arm", "left-variant", "V3");
  syncVariants("right-arm", "right-variant", "V3");
  pick("left-variant", given.get("lv"));
  pick("right-variant", given.get("rv"));

  for (const id of ["left-arm", "right-arm", "left-variant", "right-variant"]) {
    el(id).addEventListener("change", loadTargets);
  }
  el("target").addEventListener("change", () => { state.turn = 0; load(); });
  el("prev").addEventListener("click", () => { state.turn = Math.max(0, state.turn - 1); render(); });
  el("next").addEventListener("click", () => { state.turn += 1; render(); });
  document.addEventListener("keydown", (e) => {
    if (e.key === "ArrowLeft") el("prev").click();
    if (e.key === "ArrowRight") el("next").click();
  });
  await loadTargets();
}

start();
