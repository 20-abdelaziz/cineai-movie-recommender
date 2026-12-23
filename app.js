'use strict';

const TOP_N = 5;
const RUNTIME_ANY = 240;
const DAYS = ['Saturday', 'Sunday', 'Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday'];
const STORAGE_KEY = 'cineai-preferences';
const DEFAULTS = { liked: [], genres: ['Action', 'Drama'], rating: 6, runtime: RUNTIME_ANY, sessions: 3, family: false };
const TABS = [['cosine', 'Similar films'], ['rule', 'Best matches'], ['nn', 'Neural network'], ['plan', 'Watch plan'], ['eval', 'Evaluation']];

const $ = id => document.getElementById(id);
const escapeHtml = s => String(s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);

let movies = [];
let byId = new Map();
let network = null;
let posters = {}; // film id -> image link, from fetch_posters.py
let features = null;
let prefs = { ...DEFAULTS };
let planText = '';
let shownResults = false;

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

function recommendCosine(likedIds, topN = TOP_N) {
  const liked = features.filter((_, i) => likedIds.includes(movies[i].id));
  if (!liked.length) return [];
  const profile = liked[0].map((_, j) => liked.reduce((sum, f) => sum + f[j], 0) / liked.length);
  return movies
    .map((m, i) => ({ ...m, similarity: cosineSimilarity(profile, features[i]) }))
    .filter(m => !likedIds.includes(m.id))
    .sort((a, b) => b.similarity - a.similarity)
    .slice(0, topN);
}

function withinLimits(m, p) {
  return (!p.family || m.family_friendly === 1) && (p.runtime >= RUNTIME_ANY || m.runtime <= p.runtime);
}

function recommendRuleBased(p, topN = TOP_N) {
  return movies
    .filter(m => p.genres.includes(m.genre) && m.votes >= network.min_votes && m.rating >= p.rating && withinLimits(m, p))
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
    saved.genres = saved.genres.filter(g => network.genres.includes(g));
    if (!saved.genres.length) saved.genres = DEFAULTS.genres;
    return saved;
  } catch {
    return { ...DEFAULTS };
  }
}

function savePrefs() {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(prefs)); } catch { /* storage unavailable */ }
}

function showRangeValues() {
  $('rating-val').textContent = prefs.rating.toFixed(1);
  $('runtime-val').textContent = prefs.runtime >= RUNTIME_ANY ? 'Any' : `${prefs.runtime} min`;
}

function renderPrefs() {
  $('rating').value = prefs.rating;
  $('runtime').value = prefs.runtime;
  $('sessions').value = prefs.sessions;
  $('family').checked = prefs.family;
  showRangeValues();
  document.querySelectorAll('#genres button').forEach(b => {
    b.setAttribute('aria-pressed', prefs.genres.includes(b.textContent));
  });
  renderLiked();
}

function renderLiked() {
  $('liked').innerHTML = prefs.liked.map(id => {
    const title = escapeHtml(byId.get(id).title);
    return `<li>${title}<button type="button" data-unlike="${id}" aria-label="Remove ${title}">×</button></li>`;
  }).join('');
  document.querySelectorAll('.picks [data-pick]').forEach(b => {
    b.setAttribute('aria-pressed', prefs.liked.includes(Number(b.dataset.pick)));
  });
}

function toggleLiked(id) {
  prefs.liked = prefs.liked.includes(id) ? prefs.liked.filter(x => x !== id) : [...prefs.liked, id];
  savePrefs();
  renderLiked();
}

function setupPrefs() {
  $('genres').innerHTML = network.genres.map(g => `<button type="button">${escapeHtml(g)}</button>`).join('');
  $('genres').addEventListener('click', e => {
    const g = e.target.closest('button')?.textContent;
    if (!g) return;
    const next = prefs.genres.includes(g) ? prefs.genres.filter(x => x !== g) : [...prefs.genres, g];
    if (!next.length) return; // keep at least one genre
    prefs.genres = next;
    e.target.setAttribute('aria-pressed', next.includes(g));
    savePrefs();
  });
  for (const key of ['rating', 'runtime', 'sessions']) {
    $(key).addEventListener('input', e => {
      prefs[key] = Number(e.target.value);
      showRangeValues();
      savePrefs();
    });
  }
  $('family').addEventListener('change', e => { prefs.family = e.target.checked; savePrefs(); });
  $('liked').addEventListener('click', e => {
    const b = e.target.closest('[data-unlike]');
    if (b) { toggleLiked(Number(b.dataset.unlike)); $('liked-input').focus(); }
  });
  $('reset').addEventListener('click', () => {
    prefs = { ...DEFAULTS };
    savePrefs();
    renderPrefs();
    renderWelcome();
  });
  $('prefs').addEventListener('submit', e => { e.preventDefault(); renderResults(); });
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

// ──── RENDERING ────

const hue = m => Math.round(network.genres.indexOf(m.genre) * 137.5) % 360;
const percent = v => `${(v * 100).toFixed(1)}%`;

// The title and year stay underneath, so they show if there is no image or it fails to load
const posterInner = m => `<b>${escapeHtml(m.title)}</b><small>${m.year}</small>${posters[m.id]
  ? `<img src="${escapeHtml(posters[m.id])}" alt="" loading="lazy" onerror="this.remove()">` : ''}`;

const poster = (m, attrs) =>
  `<button type="button" class="poster" style="--hue:${hue(m)}" ${attrs}>${posterInner(m)}</button>`;

const meta = m =>
  `<p class="meta"><span class="star">★ ${m.rating.toFixed(1)}</span> · ${escapeHtml(m.genre)} · ${m.year} · ${m.runtime} min</p>`;

const meter = (label, value) =>
  `<div class="meter"><span>${label}</span><i style="--value:${(value * 100).toFixed(1)}%"></i><b>${Math.round(value * 100)}%</b></div>`;

const movieList = (list, extra = () => '') => `<div>${list.map(m => `
  <article class="movie">
    ${poster(m, `data-open="${m.id}" tabindex="-1" aria-hidden="true"`)}
    <div>
      <h3><button type="button" class="title-btn" data-open="${m.id}">${escapeHtml(m.title)}</button></h3>
      ${meta(m)}
      <p class="overview">${escapeHtml(m.overview)}</p>
      ${extra(m)}
    </div>
  </article>`).join('')}</div>`;

const empty = text => `<p class="empty">${text}</p>`;

function renderWelcome() {
  shownResults = false;
  const picks = [...movies].sort((a, b) => b.votes - a.votes).slice(0, 15);
  $('results').innerHTML = `
    <h2>Start with a film you love</h2>
    <p class="lead">Select any of these, or search for others. Then get your recommendations.</p>
    <div class="picks">${picks.map(m => poster(m, `data-pick="${m.id}" aria-pressed="${prefs.liked.includes(m.id)}"`)).join('')}</div>
    <button type="submit" form="prefs" class="btn-primary welcome-run">Get recommendations</button>`;
}

function renderResults() {
  const cosine = recommendCosine(prefs.liked);
  const rule = recommendRuleBased(prefs);
  const all = [...new Map([...cosine, ...rule].map(m => [m.id, m])).values()];
  const predicted = all
    .map(m => ({ ...m, full: predictLike(m, network.full), blind: predictLike(m, network.no_rating) }))
    .sort((a, b) => b.full - a.full || b.blind - a.blind);
  const plan = all.filter(m => withinLimits(m, prefs)).slice(0, prefs.sessions);
  planText = plan.map((m, i) => `${DAYS[i]}: ${m.title} (${m.runtime} min)`).join('\n');

  const noRule = empty('No film meets all your limits. Add a genre, lower the minimum rating, or allow a longer runtime.');
  const panels = {
    cosine: `<h2>Similar films</h2>
      <p class="lead">Ranked by cosine similarity to the films you like. Your genre and runtime limits don’t apply here.</p>
      ${cosine.length ? movieList(cosine, m => meter('Similarity', m.similarity)) : empty('Add at least one film you like, then get recommendations again.')}`,
    rule: `<h2>Best matches</h2>
      <p class="lead">The highest rated films that meet every limit you set, with at least ${network.min_votes} votes.</p>
      ${rule.length ? movieList(rule) : noRule}`,
    nn: `<h2>Neural network</h2>
      <p class="lead">How likely each recommended film is to be a hit, meaning rated ${network.threshold} or higher. The second bar hides the rating from the network, so it has to judge from genre, runtime, popularity and year.</p>
      ${predicted.length ? movieList(predicted, m => meter('With rating', m.full) + meter('Without rating', m.blind)) : noRule}`,
    plan: `<h2>Your watch plan</h2>
      <p class="lead">Taken from both lists, keeping to your runtime and family limits.</p>
      ${plan.length ? renderPlan(plan) : noRule}`,
    eval: renderEvaluation(cosine, rule),
  };

  const first = cosine.length ? 'cosine' : 'rule';
  $('results').innerHTML = `
    <div class="tabs" role="tablist" aria-label="Recommendation methods">${TABS.map(([id, label]) =>
      `<button type="button" role="tab" id="tab-${id}" aria-controls="panel-${id}">${label}</button>`).join('')}</div>
    ${TABS.map(([id]) => `<section role="tabpanel" id="panel-${id}" aria-labelledby="tab-${id}">${panels[id]}</section>`).join('')}`;
  selectTab(first);
  shownResults = true;
  $('results').focus({ preventScroll: true });
  if ($('results').getBoundingClientRect().top < 0 || matchMedia('(max-width: 860px)').matches) {
    $('results').scrollIntoView({ behavior: 'instant' });
  }
}

function renderPlan(plan) {
  const total = plan.reduce((sum, m) => sum + m.runtime, 0);
  const short = plan.length < prefs.sessions ? ` Only ${plan.length} of ${prefs.sessions} slots could be filled.` : '';
  return `<ol class="plan">${plan.map((m, i) => `
      <li><span class="day">${DAYS[i]}</span>
        <button type="button" class="title-btn" data-open="${m.id}">${escapeHtml(m.title)}</button>
        <span class="time">${m.runtime} min</span></li>`).join('')}</ol>
    <div class="plan-foot"><span>Total: ${Math.floor(total / 60)} h ${total % 60} min.${short}</span>
      <button type="button" class="btn-secondary" id="copy-plan">Copy plan</button></div>`;
}

function renderEvaluation(cosine, rule) {
  const shared = cosine.filter(c => rule.some(r => r.id === c.id));
  const row = (name, net) => `<tr><th scope="row">${name}</th>${['accuracy', 'precision', 'recall'].map(k => `<td>${percent(net.metrics[k])}</td>`).join('')}</tr>`;
  return `<h2>Evaluation</h2>
    <p class="lead">How the three methods differ, and how the network scored on ${network.full.test_size} films it never saw in training.</p>
    <div class="table-wrap"><table>
      <thead><tr><th>Method</th><th>Needs liked films</th><th>Uses your limits</th><th>Ranked by</th></tr></thead>
      <tbody>
        <tr><th scope="row">Cosine similarity</th><td>Yes</td><td>No</td><td>Similarity</td></tr>
        <tr><th scope="row">Rule-based</th><td>No</td><td>Yes</td><td>Rating</td></tr>
        <tr><th scope="row">Neural network</th><td>No</td><td>No</td><td>Predicted score</td></tr>
      </tbody></table></div>
    <h3 class="sub">Neural network test results</h3>
    <div class="table-wrap"><table>
      <thead><tr><th>Network</th><th>Accuracy</th><th>Precision</th><th>Recall</th></tr></thead>
      <tbody>${row('With rating', network.full)}${row('Without rating', network.no_rating)}
        <tr><th scope="row">Always guess “not a hit”</th><td>${percent(network.full.metrics.baseline)}</td><td>–</td><td>0.0%</td></tr>
      </tbody></table></div>
    <p class="note">A hit is defined by its rating, so the first network mostly relearns that cut-off. The second is the fairer test: it beats guessing only slightly, because few films are hits and the remaining features say little about quality.</p>
    <h3 class="sub">Overlap between your two lists</h3>
    <p class="note">${!cosine.length ? 'Add a film you like to compare the two methods.'
      : shared.length ? `Both methods chose ${shared.map(m => escapeHtml(m.title)).join(', ')}.`
      : 'None. Similarity follows your taste, while the rules go straight to the top ratings.'}</p>`;
}

function selectTab(id, focus = false) {
  TABS.forEach(([t]) => {
    const on = t === id;
    $(`tab-${t}`).setAttribute('aria-selected', on);
    $(`tab-${t}`).tabIndex = on ? 0 : -1;
    $(`panel-${t}`).hidden = !on;
  });
  if (focus) $(`tab-${id}`).focus();
}

function openDetails(id) {
  const m = byId.get(id);
  const liked = prefs.liked.includes(id);
  $('details').innerHTML = `
    <div class="details-grid">
      <div class="poster" style="--hue:${hue(m)}" aria-hidden="true">${posterInner(m)}</div>
      <div>
        <h2 id="details-title">${escapeHtml(m.title)}</h2>
        ${meta(m)}
        <p>${escapeHtml(m.overview) || 'No description available.'}</p>
        <p class="meta">${m.votes.toLocaleString('en')} votes</p>
        <div class="actions">
          <button type="button" class="btn-primary" data-like="${id}">${liked ? 'Remove from films you like' : 'Add to films you like'}</button>
          <button type="button" class="btn-secondary" data-close>Close</button>
        </div>
      </div>
    </div>`;
  $('details').showModal();
}

function setupResults() {
  $('results').addEventListener('click', async e => {
    const target = e.target.closest('button');
    if (!target) return;
    if (target.dataset.pick) toggleLiked(Number(target.dataset.pick));
    else if (target.dataset.open) openDetails(Number(target.dataset.open));
    else if (target.getAttribute('role') === 'tab') selectTab(target.id.slice(4));
    else if (target.id === 'copy-plan') {
      try {
        await navigator.clipboard.writeText(planText);
        target.textContent = 'Copied';
      } catch {
        target.textContent = 'Copy failed';
      }
      setTimeout(() => { target.textContent = 'Copy plan'; }, 1800);
    }
  });
  $('results').addEventListener('keydown', e => {
    if (e.target.getAttribute('role') !== 'tab') return;
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!step) return;
    const i = TABS.findIndex(([t]) => `tab-${t}` === e.target.id);
    selectTab(TABS[(i + step + TABS.length) % TABS.length][0], true);
  });
  $('details').addEventListener('click', e => {
    if (e.target.dataset.like) {
      toggleLiked(Number(e.target.dataset.like));
      $('details').close();
      if (shownResults) refreshKeepingTab();
    } else if (e.target === $('details') || 'close' in e.target.dataset) {
      $('details').close();
    }
  });
}

function refreshKeepingTab() {
  const current = document.querySelector('[role="tab"][aria-selected="true"]').id.slice(4);
  renderResults();
  selectTab(current);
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
    $('results').innerHTML = `<p class="empty">The movie data couldn’t be loaded. If you opened this file directly, run <code>python -m http.server</code> in the project folder and visit <code>http://localhost:8000</code>.</p>`;
    return;
  }
  try { posters = await fetchJson('posters.json'); } catch { /* posters are optional */ }
  byId = new Map(movies.map(m => [m.id, m]));
  features = buildFeatureMatrix(movies, network.genres);
  $('movie-count').textContent = movies.length.toLocaleString('en');
  prefs = loadPrefs();
  setupPrefs();
  setupSearch();
  setupResults();
  renderPrefs();
  renderWelcome();
  $('run').disabled = false;
}

start();
