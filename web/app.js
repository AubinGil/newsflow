const state = { profiles: [], activeProfile: 0, searching: false, feedback: loadFeedback() };
const $ = selector => document.querySelector(selector);
const profileList = $('#profile-list');
const leadStory = $('#lead-story');
const storyGrid = $('#story-grid');
const historyList = $('#history-list');
const feedTitle = $('#feed-title');
const feedKicker = $('#feed-kicker');
const resetSearch = $('#reset-search');
const emptyState = $('#empty-state');
const clusterList = $('#cluster-list');
let toastTimer;

async function request(path) {
  const response = await fetch(path);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || 'The signal could not be loaded.');
  return payload;
}

async function post(path) {
  const response = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: '{}'
  });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || 'The pipeline could not be submitted.');
  return payload;
}

function escapeHtml(value = '') {
  return String(value).replace(/[&<>'"]/g, character => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;' })[character]);
}

function loadFeedback() {
  try { return JSON.parse(localStorage.getItem('newsflow-feedback') || '{}'); }
  catch { return {}; }
}

function showToast(message) {
  const toast = $('#toast');
  toast.textContent = message;
  toast.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => toast.classList.remove('show'), 2600);
}

function storyLink(story, label = 'Read original') {
  if (!story.url) return '';
  return `<a class="story-link" href="${escapeHtml(story.url)}" target="_blank" rel="noreferrer">${label} <span aria-hidden="true">↗</span></a>`;
}

function signalBadge(story, label = '') {
  const title = story.score === undefined ? '' : ` title="Blended score ${story.score}; relative to this candidate set"`;
  return `<span class="relevance"${title}>${story.relevance}${label}</span>`;
}

function feedbackButtons(story) {
  const current = state.feedback[story.id];
  return `<div class="feedback" data-story="${story.id}" aria-label="Private local feedback">
    <button class="${current === 'useful' ? 'selected' : ''}" data-feedback="useful" type="button">Useful</button>
    <button class="${current === 'less' ? 'selected' : ''}" data-feedback="less" type="button">Less like this</button>
  </div>`;
}

function renderLead(story) {
  leadStory.classList.remove('loading-card');
  leadStory.classList.toggle('compact', !story.abstract);
  leadStory.innerHTML = `
    <div class="signal-rail" style="transform:scaleY(${story.relevance / 100})" aria-hidden="true"></div>
    <div class="lead-content">
      <div>
        <div class="story-meta"><span>${escapeHtml(story.category)} / ${escapeHtml(story.subcategory)}</span>${signalBadge(story, ' signal')}</div>
        <h3>${escapeHtml(story.title)}</h3>
        ${story.abstract ? `<p class="abstract">${escapeHtml(story.abstract)}</p>` : ''}
      </div>
      <div><p class="story-reason">${escapeHtml(story.reason)}</p>${storyLink(story, 'Open lead story')}${feedbackButtons(story)}</div>
    </div>`;
}

function renderStories(stories) {
  if (!stories.length) {
    leadStory.hidden = true;
    storyGrid.innerHTML = '';
    emptyState.hidden = false;
    return;
  }
  leadStory.hidden = false;
  emptyState.hidden = true;
  renderLead(stories[0]);
  storyGrid.innerHTML = stories.slice(1).map(story => `
    <article class="story-card">
      <div class="signal-rail" style="transform:scaleY(${story.relevance / 100})" aria-hidden="true"></div>
      <div class="story-meta"><span>${escapeHtml(story.category)}</span>${signalBadge(story)}</div>
      <h3>${escapeHtml(story.title)}</h3>
      ${story.abstract ? `<p class="abstract">${escapeHtml(story.abstract)}</p>` : ''}
      <p class="story-reason">${escapeHtml(story.reason)}</p>
      ${feedbackButtons(story)}
      ${storyLink(story)}
    </article>`).join('');
}

function renderHistory(profile) {
  historyList.innerHTML = profile.history.map(story => `
    <div class="history-item"><span>${escapeHtml(story.category)}</span><p>${escapeHtml(story.title)}</p></div>`).join('');
}

function renderProfiles() {
  profileList.innerHTML = state.profiles.map(profile => {
    const origin = profile.matched ? `Mined from MIND dev reader ${profile.source}` : `Stand-in reader: ${profile.source}`;
    return `<button class="profile-button ${profile.id === state.activeProfile ? 'active' : ''}" type="button" data-profile="${profile.id}" role="listitem" aria-pressed="${profile.id === state.activeProfile}" title="${escapeHtml(origin)}">
      <strong>${escapeHtml(profile.name)}${profile.matched ? '' : ' *'}</strong><span>${escapeHtml(profile.interests.join(' · '))}</span>
    </button>`;
  }).join('');
}

async function loadFeed(profileId = state.activeProfile) {
  state.activeProfile = profileId;
  state.searching = false;
  renderProfiles();
  feedKicker.textContent = 'Personalized briefing';
  feedTitle.textContent = 'Reading the signal';
  resetSearch.hidden = true;
  $('#feed-view').setAttribute('aria-busy', 'true');
  try {
    const payload = await request(`/api/feed?profile=${profileId}`);
    renderHistory(payload.profile);
    renderStories(payload.stories);
  } catch (error) {
    showError(error.message);
  } finally {
    $('#feed-view').setAttribute('aria-busy', 'false');
  }
}

function showError(message) {
  leadStory.classList.remove('loading-card');
  leadStory.innerHTML = `<div class="lead-content"><p class="eyebrow">Signal interrupted</p><h3>${escapeHtml(message)}</h3><p>Restart NewsFlow and refresh this page.</p></div>`;
  storyGrid.innerHTML = '';
}

function switchView(view) {
  document.querySelectorAll('.view').forEach(panel => panel.classList.toggle('active', panel.id === `view-${view}`));
  document.querySelectorAll('.nav-button').forEach(button => button.classList.toggle('active', button.dataset.view === view));
  window.scrollTo({ top: 0, behavior: 'smooth' });
  if (view === 'systems') loadJobs();
}

async function loadJobs() {
  try {
    const payload = await request('/api/jobs');
    $('#job-list').innerHTML = payload.jobs.length ? payload.jobs.map(job => `
      <div class="job-row">
        <strong>${escapeHtml(job.status)}</strong>
        <span>${escapeHtml(job.summary)}</span>
        <time>${new Date(job.created_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}</time>
      </div>`).join('') : '<p class="cluster-empty">No pipeline runs in this session.</p>';
  } catch (error) {
    $('#job-list').innerHTML = `<p class="cluster-empty">${escapeHtml(error.message)}</p>`;
  }
}

function renderRanking(target, stories, compareRanks = null) {
  const rankMap = compareRanks ? new Map(compareRanks.map((story, index) => [story.id, index + 1])) : null;
  target.innerHTML = stories.slice(0, 10).map((story, index) => {
    const otherRank = rankMap?.get(story.id);
    const shift = otherRank ? otherRank - (index + 1) : null;
    const movement = shift === null ? 'NEW' : shift === 0 ? '—' : shift > 0 ? `↑${shift}` : `↓${Math.abs(shift)}`;
    return `<li><div><strong>${escapeHtml(story.title)}</strong><small>${escapeHtml(story.category)} · signal ${story.relevance}</small></div><span class="rank-shift">${movement}</span></li>`;
  }).join('');
}

async function runExperiment() {
  const popularity = Number($('#popularity-control').value);
  const categoryCap = Number($('#diversity-control').value);
  const button = $('#run-experiment');
  button.disabled = true;
  button.firstChild.textContent = 'Computing ';
  try {
    const payload = await request(`/api/compare?profile=${state.activeProfile}&popularity=${popularity / 100}&category_cap=${categoryCap}`);
    const values = [
      [`${payload.metrics.overlap_at_10}/10`, 'shared stories'],
      [payload.metrics.changed_at_10, 'inside top 10'],
      [payload.metrics.mean_rank_shift, 'shared items'],
      [`${payload.metrics.variant_categories}/${payload.metrics.control_categories}`, 'variant / control']
    ];
    $('#experiment-metrics').querySelectorAll('div').forEach((item, index) => {
      item.querySelector('strong').textContent = values[index][0];
      item.querySelector('small').textContent = values[index][1];
    });
    renderRanking($('#control-ranking'), payload.control.stories);
    renderRanking($('#variant-ranking'), payload.variant.stories, payload.control.stories);
    $('#variant-label').textContent = `${100 - popularity}% affinity · ${popularity}% popularity · cap ${categoryCap}`;
    showToast('The model recomputed both rankings.');
  } catch (error) {
    showToast(error.message);
  } finally {
    button.disabled = false;
    button.firstChild.textContent = 'Run comparison ';
  }
}

profileList.addEventListener('click', event => {
  const button = event.target.closest('[data-profile]');
  if (button) loadFeed(Number(button.dataset.profile));
});

document.addEventListener('click', event => {
  const navButton = event.target.closest('[data-view]');
  if (navButton) switchView(navButton.dataset.view);
  if (event.target.closest('[data-open-lab]')) switchView('lab');
  const feedback = event.target.closest('[data-feedback]');
  if (feedback) {
    const container = feedback.closest('[data-story]');
    state.feedback[container.dataset.story] = feedback.dataset.feedback;
    localStorage.setItem('newsflow-feedback', JSON.stringify(state.feedback));
    container.querySelectorAll('button').forEach(button => button.classList.toggle('selected', button === feedback));
    showToast('Saved locally for the next feedback-learning experiment.');
  }
});

$('#search-form').addEventListener('submit', async event => {
  event.preventDefault();
  const query = $('#search-input').value.trim();
  if (!query) return;
  state.searching = true;
  feedKicker.textContent = 'Catalog retrieval';
  feedTitle.textContent = `Results for “${query}”`;
  resetSearch.hidden = false;
  try {
    const payload = await request(`/api/search?q=${encodeURIComponent(query)}`);
    feedKicker.textContent = `Catalog retrieval · ${payload.mode}`;
    renderStories(payload.stories);
    $('#feed-view').scrollIntoView({ behavior: 'smooth' });
  } catch (error) { showError(error.message); }
});

resetSearch.addEventListener('click', () => loadFeed());
emptyState.querySelector('button').addEventListener('click', () => loadFeed());
$('#popularity-control').addEventListener('input', event => { $('#popularity-value').textContent = `${event.target.value}%`; });
$('#diversity-control').addEventListener('input', event => { $('#diversity-value').textContent = event.target.value; });
$('#run-experiment').addEventListener('click', runExperiment);
$('#trigger-newsflow-refresh').addEventListener('click', async event => {
  const button = event.currentTarget;
  button.disabled = true;
  try {
    await post('/api/airflow/newsflow_live_refresh');
    showToast('Submitted to Airflow. The local job lane will update shortly.');
    setTimeout(loadJobs, 4000);
    setTimeout(loadJobs, 12000);
  } catch (error) {
    showToast(error.message);
  } finally {
    button.disabled = false;
  }
});
$('#reset-experiment').addEventListener('click', () => {
  $('#popularity-control').value = 10;
  $('#diversity-control').value = 4;
  $('#popularity-value').textContent = '10%';
  $('#diversity-value').textContent = '4';
  runExperiment();
});

async function start() {
  try {
    const payload = await request('/api/bootstrap');
    state.profiles = payload.profiles;
    $('#catalog-state').textContent = `${payload.catalog_size.toLocaleString()} stories · model online`;
    renderProfiles();
    await Promise.all([
      loadFeed(0),
      request('/api/clusters/today').then(clusterPayload => {
        clusterList.innerHTML = clusterPayload.clusters.length ? clusterPayload.clusters.map(cluster => `
          <article class="cluster-row">
            <div class="cluster-spine"><strong>${cluster.outlets}</strong><span>outlets</span></div>
            <div><p class="eyebrow">${escapeHtml(cluster.lead.subcategory)}</p><h3>${escapeHtml(cluster.lead.title)}</h3>
              <ul>${cluster.stories.slice(1,4).map(story => `<li>${escapeHtml(story.subcategory)} — ${escapeHtml(story.title)}</li>`).join('')}</ul>
            </div>
          </article>`).join('') : '<p class="cluster-empty">No multi-outlet stories in the current 48-hour wire.</p>';
      }),
      runExperiment()
    ]);
  } catch (error) {
    showError(error.message);
    $('#catalog-state').textContent = 'Signal unavailable';
  }
}

start();
