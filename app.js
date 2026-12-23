'use strict';

const TOP_N = 12;
const RUNTIME_ANY = 240;
const DAYS = ['Saturday', 'Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday'];
const STORAGE_KEY = 'cineai-preferences-2';
const NO_FILTERS = { genres: [], rating: 6, runtime: RUNTIME_ANY, family: false }; // no genres = any genre
const DEFAULTS = { ...NO_FILTERS, liked: [], pinned: [], sessions: 3 };
const MOODS = [
  ['Feel-good', { genres: ['Animation', 'Comedy', 'Music', 'Romance'] }],
  ['Edge of your seat', { genres: ['Crime', 'Mystery', 'Thriller'] }],
  ['Other worlds', { genres: ['Adventure', 'Fantasy', 'Science Fiction'] }],
  ['Scary', { genres: ['Horror'] }],
  ['Family night', { family: true }],
  ['Under 100 minutes', { runtime: 100 }],
];
const RARE_GENRES = ['Foreign', 'TV Movie']; // only a handful of films each
const HEART = '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 20.5S3.5 15.4 3.5 9.2A4.7 4.7 0 0 1 12 6.4a4.7 4.7 0 0 1 8.5 2.8c0 6.2-8.5 11.3-8.5 11.3z"/></svg>';

const $ = id => document.getElementById(id);
const escapeHtml = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);

let movies = [];
let byId = new Map();
let network = null;
let posters = {}; // film id -> image link, from fetch_posters.py
let features = null;
let prefs = { ...DEFAULTS };
let pool = [];      // current recommendations, best first
let plan = [];
let spotlight = 0;  // position in the pool
let toastTimer;

// ──── ALGORITHMS (same steps as recommender.py) ────

function minMax(values) {
  const min = values.reduce((a, b) => Math.min(a, b));
  const max = values.reduce((a, b) => Math.max(a, b));
  return values.map(v => (max > min ? (v - min) / (max - min) : 0));
}

function buildFeatureMatrix(list, genres) {
  const numeric = ['rating', 'runtime', 'popularity', 'year'].map(k => minMax(list.map(m => m[k])));
  return list.map((m, i) => [...genres.map(g => (g === m.genre ? 1 : 0)), ...numeric.map(col => col[i])]);
}

function cosineSimilarity(a, b) {
  let dot = 0, magA = 0, magB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    magA += a[i] * a[i];
    magB += b[i] * b[i];
  }
  return magA && magB ? dot / Math.sqrt(magA * magB) : 0;
}

function recommendCosine(likedIds, topN = TOP_N, keep = () => true) {
  const liked = features.filter((_, i) => likedIds.includes(movies[i].id));
  if (!liked.length) return [];
  const profile = liked[0].map((_, j) => liked.reduce((sum, f) => sum + f[j], 0) / liked.length);
  return movies
    .map((m, i) => ({ ...m, similarity: cosineSimilarity(profile, features[i]) }))
    .filter(m => !likedIds.includes(m.id) && keep(m))
    .sort((a, b) => b.similarity - a.similarity)
    .slice(0, topN);
}

function meetsLimits(m, p) {
  return m.votes >= network.min_votes && (!p.genres.length || p.genres.includes(m.genre)) && m.rating >= p.rating
    && (!p.family || m.family_friendly === 1) && (p.runtime >= RUNTIME_ANY || m.runtime <= p.runtime);
}

function recommendRuleBased(p, topN = TOP_N) {
  return movies
    .filter(m => meetsLimits(m, p))
    .sort((a, b) => b.rating - a.rating || b.votes - a.votes)
    .slice(0, topN);
}

// Forward pass through the network trained by generate_data.py
function predictLike(m, net) {
  const raw = { ...m, genre_encoded: network.genres.indexOf(m.genre) };
  let layer = net.features.map((name, i) => (raw[name] - net.min[i]) / net.range[i]);
  net.weights.forEach((w, l) => {
    const last = l === net.weights.length - 1;
    layer = net.biases[l].map((bias, j) => {
      const z = layer.reduce((sum, x, i) => sum + x * w[i][j], bias);
      return last ? 1 / (1 + Math.exp(-z)) : Math.max(0, z);
    });
  });
  return layer[0];
}

// ──── PREFERENCES ────

function loadPrefs() {
  try {
    const saved = { ...DEFAULTS, ...JSON.parse(localStorage.getItem(STORAGE_KEY)) };
    saved.liked = saved.liked.filter(id => byId.has(id));
    saved.pinned = saved.pinned.filter(id => byId.has(id));
    saved.genres = saved.genres.filter(g => network.genres.includes(g));
    return saved;
  } catch {
    return { ...DEFAULTS };
  }
}

// Every change goes through here: save it, then refresh the page
function update(change) {
  prefs = { ...prefs, ...change };
  if (!('pinned' in change)) spotlight = 0; // plan edits leave the top pick alone
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(prefs)); } catch { /* storage unavailable */ }
  render();
}

const filtersMatch = f => Object.entries({ ...NO_FILTERS, ...f }).every(([k, v]) => String(prefs[k]) === String(v));

function toggleLiked(id) {
  const adding = !prefs.liked.includes(id);
  update({ liked: adding ? [...prefs.liked, id] : prefs.liked.filter(x => x !== id) });
  toast(adding ? `Finding more like ${byId.get(id).title}` : `Removed ${byId.get(id).title}`);
}

function togglePinned(id) {
  const { title } = byId.get(id);
  if (plan.some(m => m.id === id)) {
    if (swapPlan(plan.findIndex(m => m.id === id))) toast(`Took ${title} out of your plan`);
    return;
  }
  if (prefs.pinned.length >= DAYS.length) return toast('Your plan is full. Swap a film out first.');
  const pinned = [...prefs.pinned, id];
  update({ pinned, sessions: Math.max(prefs.sessions, pinned.length) });
  toast(`Added ${title} to your plan`);
}

function toast(text) {
  $('toast').textContent = text;
  $('toast').classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $('toast').classList.remove('show'), 2600);
}

// ──── RENDERING ────

const hue = m => Math.round(network.genres.indexOf(m.genre) * 137.5) % 360;
const percent = v => `${(v * 100).toFixed(1)}%`;
const isLiked = m => prefs.liked.includes(m.id);
const hours = min => (min >= 60 ? `${Math.floor(min / 60)}h ${min % 60}m` : `${min}m`);

// The title stays underneath, so it shows if there is no image or it fails to load
const art = m => `<span class="art" style="--hue:${hue(m)}"><b>${escapeHtml(m.title)}</b>${posters[m.id]
  ? `<img src="${escapeHtml(posters[m.id])}" alt="" loading="lazy">` : ''}</span>`;

const meta = m =>
  `<p class="meta"><span class="star">★ ${m.rating.toFixed(1)}</span> ${m.year} · ${hours(m.runtime)} · ${escapeHtml(m.genre)}</p>`;

const likeButton = m => `<button type="button" class="like" data-like="${m.id}" aria-pressed="${isLiked(m)}"
  aria-label="Love ${escapeHtml(m.title)}" title="${isLiked(m) ? 'Remove from films you love' : 'Find more like this'}">${HEART}</button>`;

const card = m => `<li class="card">
  <button type="button" class="card-open" data-open="${m.id}">${art(m)}<span class="card-title">${escapeHtml(m.title)}</span></button>
  <p class="meta"><span class="star">★ ${m.rating.toFixed(1)}</span> ${m.year}</p>
  ${likeButton(m)}
</li>`;

const meter = (label, value) =>
  `<div class="meter"><span>${label}</span><i style="--value:${percent(value)}"></i><b>${Math.round(value * 100)}%</b></div>`;

function render() {
  const hadFocus = document.activeElement !== document.body;
  const cosine = recommendCosine(prefs.liked, TOP_N, m => meetsLimits(m, prefs));
  const rule = recommendRuleBased(prefs, TOP_N + prefs.liked.length).filter(m => !isLiked(m)).slice(0, TOP_N);

  // Alternate between the two lists, so the plan and the top pick draw on both
  const mixed = Array.from({ length: TOP_N }, (_, i) => [cosine[i], rule[i]]).flat().filter(Boolean);
  pool = [...new Map(mixed.map(m => [m.id, m])).values()];
  const pinned = prefs.pinned.map(id => byId.get(id));
  plan = [...pinned, ...pool.filter(m => !prefs.pinned.includes(m.id))].slice(0, prefs.sessions);

  renderControls();
  renderResults(cosine, rule);
  renderPlan();
  renderAi(cosine, rule);
  if (hadFocus && document.activeElement === document.body) $('results').focus({ preventScroll: true });
}

function renderControls() {
  $('liked').innerHTML = prefs.liked.map(id => {
    const m = byId.get(id);
    return `<li>${art(m)}<span>${escapeHtml(m.title)}</span><button type="button" data-like="${id}" aria-label="Remove ${escapeHtml(m.title)}">×</button></li>`;
  }).join('');
  document.querySelectorAll('#picks [data-like]').forEach(b => {
    b.setAttribute('aria-pressed', prefs.liked.includes(Number(b.dataset.like)));
  });
  document.querySelectorAll('#moods button').forEach((b, i) => b.setAttribute('aria-pressed', filtersMatch(MOODS[i][1])));
  document.querySelectorAll('#genres button').forEach(b => {
    b.setAttribute('aria-pressed', b.dataset.genre ? prefs.genres.includes(b.dataset.genre) : !prefs.genres.length);
  });
  for (const key of ['rating', 'runtime']) $(key).value = prefs[key];
  $('family').checked = prefs.family;
  showRangeValues();
  $('filter-summary').textContent = [`★ ${prefs.rating.toFixed(1)} and up`,
    prefs.runtime >= RUNTIME_ANY ? 'any length' : `up to ${prefs.runtime} min`, prefs.family && 'family friendly'].filter(Boolean).join(', ');
  $('reset').hidden = filtersMatch({});
  $('jump').hidden = !prefs.liked.length;
}

function showRangeValues() {
  $('rating-val').textContent = Number($('rating').value).toFixed(1);
  $('runtime-val').textContent = $('runtime').value >= RUNTIME_ANY ? 'Any' : `${$('runtime').value} min`;
}

function renderResults(cosine, rule) {
  if (!pool.length) {
    $('results').innerHTML = `<div class="block empty"><p>No film fits all of those filters.</p>
      <button type="button" class="btn-secondary" data-clear>Clear filters</button></div>`;
    $('backdrop').style.backgroundImage = '';
    return;
  }
  const names = prefs.liked.map(id => escapeHtml(byId.get(id).title));
  const because = names.length > 2 ? `${names[0]}, ${names[1]} and ${names.length - 2} more` : names.join(' and ');
  $('results').innerHTML = `
    <section class="block spotlight" id="spotlight" aria-labelledby="spotlight-title"></section>
    ${names.length ? `<section class="block"><h2>Because you love ${because}</h2>
      ${cosine.length ? `<ul class="grid">${cosine.map(card).join('')}</ul>` : '<p class="note">Nothing similar fits your filters. Try clearing one.</p>'}</section>` : ''}
    ${rule.length ? `<section class="block"><h2>Top rated${filtersMatch({}) ? '' : ' for your filters'}</h2>
      <ul class="grid">${rule.map(card).join('')}</ul></section>` : ''}`;
  renderSpotlight();
}

function renderSpotlight() {
  const m = pool[spotlight % pool.length];
  $('backdrop').style.backgroundImage = posters[m.id] ? `url(${JSON.stringify(posters[m.id])})` : '';
  const inPlan = plan.some(p => p.id === m.id);
  $('spotlight').innerHTML = `
    <button type="button" class="spot-art" data-open="${m.id}" tabindex="-1" aria-hidden="true">${art(m)}</button>
    <div>
      <p class="small-title">${prefs.liked.length ? 'Your top pick' : 'Start here'}</p>
      <h2 id="spotlight-title">${escapeHtml(m.title)}</h2>
      ${meta(m)}
      <p class="overview">${escapeHtml(m.overview)}</p>
      <div class="actions">
        <button type="button" class="btn-primary" data-like="${m.id}">More like this</button>
        <button type="button" class="btn-secondary" id="another">Show me another</button>
        <button type="button" class="btn-text" data-plan="${m.id}">${inPlan ? 'Remove from plan' : 'Add to plan'}</button>
      </div>
    </div>`;
}

function renderPlan() {
  const total = plan.reduce((sum, m) => sum + m.runtime, 0);
  $('plan').hidden = !plan.length;
  $('plan').innerHTML = `
    <div class="plan-head">
      <div><h2 id="plan-title">Your week in films</h2>
        <p class="note">${plan.length} film${plan.length === 1 ? '' : 's'}, ${hours(total)} in total.</p></div>
      <div class="actions">
        <label class="stepper">Films per week <select id="sessions">${DAYS.map((_, i) => `<option${i + 1 === prefs.sessions ? ' selected' : ''}>${i + 1}</option>`).join('')}</select></label>
        ${prefs.pinned.length ? '<button type="button" class="btn-text" id="reset-plan">Start over</button>' : ''}
        <button type="button" class="btn-secondary" id="copy-plan">Copy plan</button>
      </div>
    </div>
    <ol class="week">${plan.map((m, i) => `<li>
      <p class="day">${DAYS[i]}</p>
      <button type="button" class="card-open" data-open="${m.id}">${art(m)}<span class="card-title">${escapeHtml(m.title)}</span></button>
      <p class="meta">${hours(m.runtime)}</p>
      <button type="button" class="btn-text" data-swap="${i}" aria-label="Swap ${escapeHtml(m.title)} for another film">Swap</button>
    </li>`).join('')}</ol>`;
}

// Editing the plan pins all of it, so later changes elsewhere don't undo the edit
function swapPlan(index) {
  // Continue from the film's place in the pool, so repeated swaps move through every option
  const from = pool.findIndex(m => m.id === plan[index].id) + 1;
  const next = [...pool.slice(from), ...pool.slice(0, from)].find(m => !plan.some(p => p.id === m.id));
  if (!next) {
    toast('No other film fits your filters.');
    return false;
  }
  update({ pinned: plan.map((m, i) => (i === index ? next.id : m.id)) });
  return true;
}

function renderAi(cosine, rule) {
  const compared = [...new Map([...cosine.slice(0, 5), ...rule.slice(0, 5)].map(m => [m.id, m])).values()];
  const shared = cosine.filter(c => rule.some(x => x.id === c.id));
  const score = (name, net) => `<tr><th scope="row">${name}</th>${['accuracy', 'precision', 'recall'].map(k => `<td>${percent(net.metrics[k])}</td>`).join('')}</tr>`;
  const similarity = new Map(cosine.map(m => [m.id, m.similarity]));
  $('ai').hidden = false;
  $('ai').innerHTML = `
    <h2 id="ai-title">How the AI chooses</h2>
    <div class="methods">
      <article><h3>Cosine similarity</h3><p>Turns the films you love into one taste profile, then finds films with the closest genre, rating, length, popularity and year. It fills “Because you love”.</p></article>
      <article><h3>Rule-based filter</h3><p>Keeps films that fit your filters, best rated first. It fills “Top rated” and needs no history.</p></article>
      <article><h3>Neural network</h3><p>Trained in Python and running in your browser, it estimates whether a film is a hit, meaning rated ${network.threshold} or higher.</p></article>
    </div>
    <p class="note">Only films with at least ${network.min_votes} votes are recommended.</p>
    <details class="more"><summary>Compare the scores for your films</summary>
      ${compared.length ? `<div class="table-wrap"><table>
        <thead><tr><th>Film</th><th>Similarity</th><th>Rating</th><th>Hit chance</th><th>Hit chance, rating hidden</th></tr></thead>
        <tbody>${compared.map(m => `<tr><th scope="row">${escapeHtml(m.title)}</th><td>${similarity.has(m.id) ? percent(similarity.get(m.id)) : '–'}</td>
          <td>${m.rating.toFixed(1)}</td><td>${percent(predictLike(m, network.full))}</td><td>${percent(predictLike(m, network.no_rating))}</td></tr>`).join('')}</tbody></table></div>
      <p class="note">${!cosine.length ? 'Add a film you love to compare the first two methods.'
        : shared.length ? `Both lists include ${shared.map(m => escapeHtml(m.title)).join(', ')}.`
        : 'The two lists share no films: one follows your taste, the other goes straight to the top ratings.'}</p>` : '<p class="note">No films to compare.</p>'}
    </details>
    <details class="more"><summary>See how accurate the neural network is</summary>
      <div class="table-wrap"><table>
        <thead><tr><th>Network</th><th>Accuracy</th><th>Precision</th><th>Recall</th></tr></thead>
        <tbody>${score('With rating', network.full)}${score('Rating hidden', network.no_rating)}
          <tr><th scope="row">Always guess “not a hit”</th><td>${percent(network.full.metrics.baseline)}</td><td>–</td><td>0.0%</td></tr></tbody></table></div>
      <p class="note">Tested on ${network.full.test_size} films it never saw in training. A hit is defined by its rating, so the first network mostly relearns that cut-off. With the rating hidden, it beats guessing only slightly.</p>
    </details>`;
}

function openDetails(id) {
  const m = byId.get(id);
  const taste = prefs.liked.length && !isLiked(m)
    ? recommendCosine(prefs.liked, 1, x => x.id === id)[0].similarity : null;
  $('details').innerHTML = `
    <button type="button" class="close" data-close aria-label="Close">×</button>
    <div class="details-grid">
      ${art(m)}
      <div>
        <h2 id="details-title">${escapeHtml(m.title)}</h2>
        ${meta(m)}
        <p>${escapeHtml(m.overview) || 'No description available.'}</p>
        ${taste === null ? '' : meter('Match with your taste', taste)}
        <div class="actions">
          <button type="button" class="btn-primary" data-like="${id}">${isLiked(m) ? 'Remove from films you love' : 'More like this'}</button>
          <button type="button" class="btn-secondary" data-plan="${id}">${plan.some(p => p.id === id) ? 'Remove from plan' : 'Add to plan'}</button>
        </div>
      </div>
    </div>`;
  if (!$('details').open) $('details').showModal();
}

// ──── EVENTS ────

function setupControls() {
  const popular = [...movies].sort((a, b) => b.votes - a.votes).slice(0, 18);
  $('picks').innerHTML = popular.map(m => `<button type="button" class="pick" data-like="${m.id}" aria-label="${escapeHtml(m.title)}">${art(m)}<span class="tick" aria-hidden="true">${HEART}</span></button>`).join('');
  $('moods').innerHTML = MOODS.map(([name]) => `<button type="button">${name}</button>`).join('');
  $('genres').innerHTML = `<button type="button" data-genre="">Any genre</button>${network.genres.filter(g => !RARE_GENRES.includes(g))
    .map(g => `<button type="button" data-genre="${g}">${g === 'Science Fiction' ? 'Sci-fi' : g}</button>`).join('')}`;

  $('moods').addEventListener('click', e => {
    const i = [...$('moods').children].indexOf(e.target);
    if (i >= 0) update(filtersMatch(MOODS[i][1]) ? NO_FILTERS : { ...NO_FILTERS, ...MOODS[i][1] });
  });
  $('genres').addEventListener('click', e => {
    const g = e.target.dataset.genre;
    if (g === undefined) return;
    // Keep one fixed order, so a mood is recognised however its genres were chosen
    const next = network.genres.filter(x => (x === g) !== prefs.genres.includes(x));
    update({ genres: g ? next : [] });
  });
  for (const key of ['rating', 'runtime']) {
    $(key).addEventListener('input', showRangeValues);
    $(key).addEventListener('change', e => update({ [key]: Number(e.target.value) }));
  }
  $('family').addEventListener('change', e => update({ family: e.target.checked }));
  $('reset').addEventListener('click', () => update(NO_FILTERS));
  $('plan').addEventListener('change', e => {
    if (e.target.id !== 'sessions') return;
    const sessions = Number(e.target.value);
    update({ sessions, pinned: prefs.pinned.slice(0, sessions) });
    $('sessions').focus();
  });
}

function setupClicks() {
  document.addEventListener('click', async e => {
    const b = e.target.closest('button');
    if (e.target === $('details') || b?.dataset.close !== undefined) return $('details').close();
    if (!b) return;
    const { open, like, plan: planId, swap, clear } = b.dataset;
    if (open) openDetails(Number(open));
    else if (like) { $('details').close(); toggleLiked(Number(like)); }
    else if (planId) { $('details').close(); togglePinned(Number(planId)); }
    else if (swap) { swapPlan(Number(swap)); document.querySelector(`[data-swap="${swap}"]`)?.focus({ preventScroll: true }); }
    else if (clear !== undefined) update(NO_FILTERS);
    else if (b.id === 'another') { spotlight += 1; renderSpotlight(); $('another').focus({ preventScroll: true }); }
    else if (b.id === 'reset-plan') update({ pinned: [] });
    else if (b.id === 'copy-plan') {
      try {
        await navigator.clipboard.writeText(plan.map((m, i) => `${DAYS[i]}: ${m.title} (${m.runtime} min)`).join('\n'));
        toast('Plan copied');
      } catch {
        toast('Your browser blocked copying.');
      }
    }
  });
  // Wikipedia may briefly refuse images when many load at once: retry once, then show the title card
  document.addEventListener('error', e => {
    const img = e.target;
    if (img.tagName !== 'IMG') return;
    if (img.dataset.retried) return img.remove();
    img.dataset.retried = '1';
    img.style.visibility = 'hidden';
    img.addEventListener('load', () => { img.style.visibility = ''; }, { once: true });
    setTimeout(() => { img.loading = 'eager'; img.src = img.getAttribute('src'); }, 3000 + Math.random() * 3000);
  }, true);
}

function setupSearch() {
  const input = $('liked-input');
  const box = $('suggestions');
  let active = -1;

  const close = () => {
    box.hidden = true;
    active = -1;
    input.setAttribute('aria-expanded', 'false');
    input.removeAttribute('aria-activedescendant');
  };
  const choose = li => { toggleLiked(Number(li.dataset.id)); input.value = ''; close(); };

  input.addEventListener('input', () => {
    const q = input.value.trim().toLowerCase();
    if (q.length < 2) return close();
    const matches = movies
      .filter(m => m.title.toLowerCase().includes(q) && !prefs.liked.includes(m.id))
      .sort((a, b) => b.title.toLowerCase().startsWith(q) - a.title.toLowerCase().startsWith(q) || b.votes - a.votes)
      .slice(0, 8);
    active = -1;
    input.removeAttribute('aria-activedescendant');
    box.innerHTML = matches.length
      ? matches.map((m, i) => `<li role="option" id="opt-${i}" data-id="${m.id}" aria-selected="false">${escapeHtml(m.title)} <span>${m.year}</span></li>`).join('')
      : '<li class="none">No film with that title</li>';
    box.hidden = false;
    input.setAttribute('aria-expanded', 'true');
  });

  input.addEventListener('keydown', e => {
    const options = box.hidden ? [] : [...box.querySelectorAll('[role="option"]')];
    if (e.key === 'Escape') return close();
    if (e.key === 'Enter' && input.value.trim()) {
      e.preventDefault(); // Enter picks a film here, it doesn't submit the form
      if (options.length) choose(options[Math.max(active, 0)]);
      return;
    }
    if (!options.length || !['ArrowDown', 'ArrowUp'].includes(e.key)) return;
    e.preventDefault();
    active = e.key === 'ArrowDown' ? (active + 1) % options.length : (active <= 0 ? options.length : active) - 1;
    options.forEach((o, i) => o.setAttribute('aria-selected', i === active));
    options[active].scrollIntoView({ block: 'nearest' });
    input.setAttribute('aria-activedescendant', options[active].id);
  });

  box.addEventListener('click', e => {
    const li = e.target.closest('[role="option"]');
    if (li) { choose(li); input.focus(); }
  });
  document.addEventListener('click', e => { if (!e.target.closest('.search')) close(); });
}

// ──── START ────

async function fetchJson(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return r.json();
}

async function start() {
  try {
    [movies, network] = await Promise.all([fetchJson('movies_data.json'), fetchJson('model.json')]);
  } catch (err) {
    console.error(err);
    $('results').innerHTML = `<p class="block empty">The movie data couldn’t be loaded. If you opened this file directly, run <code>python -m http.server</code> in the project folder and visit <code>http://localhost:8000</code>.</p>`;
    return;
  }
  try { posters = await fetchJson('posters.json'); } catch { /* posters are optional */ }
  byId = new Map(movies.map(m => [m.id, m]));
  features = buildFeatureMatrix(movies, network.genres);
  prefs = loadPrefs();
  setupControls();
  setupSearch();
  setupClicks();
  render();
}

start();
