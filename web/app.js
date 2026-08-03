const state = { profiles: [], activeProfile: 0, searching: false };
const profileList = document.querySelector('#profile-list');
const leadStory = document.querySelector('#lead-story');
const storyGrid = document.querySelector('#story-grid');
const historyList = document.querySelector('#history-list');
const feedTitle = document.querySelector('#feed-title');
const feedKicker = document.querySelector('#feed-kicker');
const resetSearch = document.querySelector('#reset-search');
const emptyState = document.querySelector('#empty-state');
const clusterList = document.querySelector('#cluster-list');

async function request(path) {
  const response = await fetch(path);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || 'The signal could not be loaded.');
  return payload;
}

function escapeHtml(value = '') {
  return value.replace(/[&<>'"]/g, character => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;' })[character]);
}

function storyLink(story, label = 'Read original') {
  if (!story.url) return '';
  return `<a class="story-link" href="${escapeHtml(story.url)}" target="_blank" rel="noreferrer">${label} <span aria-hidden="true">↗</span></a>`;
}

function signalBadge(story, label = '') {
  const title = story.score === undefined ? '' : ` title="Blended score ${story.score}, ranked against the other stories shown"`;
  return `<span class="relevance"${title}>${story.relevance}${label}</span>`;
}

function renderLead(story) {
  leadStory.classList.remove('loading-card');
  // Some MIND items carry no abstract once a headline restatement is stripped; keep
  // the card from reserving hero height it cannot fill.
  leadStory.classList.toggle('compact', !story.abstract);
  leadStory.innerHTML = `
    <div class="signal-rail" style="transform:scaleY(${story.relevance / 100})" aria-hidden="true"></div>
    <div class="lead-content">
      <div>
        <div class="story-meta"><span>${escapeHtml(story.category)} / ${escapeHtml(story.subcategory)}</span>${signalBadge(story, ' signal')}</div>
        <h3>${escapeHtml(story.title)}</h3>
        ${story.abstract ? `<p class="abstract">${escapeHtml(story.abstract)}</p>` : ''}
      </div>
      <div><p class="story-reason">${escapeHtml(story.reason)}</p>${storyLink(story, 'Open lead story')}</div>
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
      ${storyLink(story)}
    </article>`).join('');
}

function renderHistory(profile) {
  historyList.innerHTML = profile.history.map(story => `
    <div class="history-item"><span>${escapeHtml(story.category)}</span><p>${escapeHtml(story.title)}</p></div>`).join('');
}

function renderProfiles() {
  profileList.innerHTML = state.profiles.map(profile => {
    const origin = profile.matched
      ? `Mined from MIND dev reader ${profile.source}`
      : `Stand-in: no reader dominated by this interest was found (${profile.source})`;
    return `
    <button class="profile-button ${profile.id === state.activeProfile ? 'active' : ''}" type="button" data-profile="${profile.id}" role="listitem" aria-pressed="${profile.id === state.activeProfile}" title="${escapeHtml(origin)}">
      <strong>${escapeHtml(profile.name)}${profile.matched ? '' : ' *'}</strong><span>${escapeHtml(profile.interests.join(' · '))}</span>
    </button>`;
  }).join('');
}

async function loadFeed(profileId = state.activeProfile) {
  state.activeProfile = profileId;
  state.searching = false;
  renderProfiles();
  feedKicker.textContent = 'Today’s edition';
  feedTitle.textContent = 'Reading the signal';
  resetSearch.hidden = true;
  document.querySelector('#feed-view').setAttribute('aria-busy', 'true');
  try {
    const payload = await request(`/api/feed?profile=${profileId}`);
    renderHistory(payload.profile);
    renderStories(payload.stories);
  } catch (error) {
    showError(error.message);
  } finally {
    document.querySelector('#feed-view').setAttribute('aria-busy', 'false');
  }
}

function showError(message) {
  leadStory.classList.remove('loading-card');
  leadStory.innerHTML = `<div class="lead-content"><p class="eyebrow">Signal interrupted</p><h3>${escapeHtml(message)}</h3><p>Restart Newsflow and refresh this page.</p></div>`;
  storyGrid.innerHTML = '';
}

profileList.addEventListener('click', event => {
  const button = event.target.closest('[data-profile]');
  if (button) loadFeed(Number(button.dataset.profile));
});

document.querySelector('#search-form').addEventListener('submit', async event => {
  event.preventDefault();
  const query = document.querySelector('#search-input').value.trim();
  if (!query) return;
  state.searching = true;
  feedKicker.textContent = 'Catalog search';
  feedTitle.textContent = `Results for “${query}”`;
  resetSearch.hidden = false;
  try {
    const payload = await request(`/api/search?q=${encodeURIComponent(query)}`);
    renderStories(payload.stories);
    document.querySelector('#feed-view').scrollIntoView({ behavior: 'smooth' });
  } catch (error) {
    showError(error.message);
  }
});

resetSearch.addEventListener('click', () => loadFeed());
emptyState.querySelector('button').addEventListener('click', () => loadFeed());

async function start() {
  try {
    const payload = await request('/api/bootstrap');
    state.profiles = payload.profiles;
    document.querySelector('#catalog-state').textContent = `${payload.catalog_size.toLocaleString()} stories online`;
    renderProfiles();
    await loadFeed(0);
    const clusterPayload = await request('/api/clusters/today');
    clusterList.innerHTML = clusterPayload.clusters.length ? clusterPayload.clusters.map(cluster => `
      <article class="cluster-row">
        <div class="cluster-spine"><strong>${cluster.outlets}</strong><span>outlets</span></div>
        <div><p class="eyebrow">${escapeHtml(cluster.lead.subcategory)}</p>
          <h3>${escapeHtml(cluster.lead.title)}</h3>
          <ul>${cluster.stories.slice(1, 4).map(story => `<li>${escapeHtml(story.subcategory)} — ${escapeHtml(story.title)}</li>`).join('')}</ul>
        </div>
      </article>`).join('') : '<p class="cluster-empty">No multi-outlet stories in the current 48-hour wire.</p>';
  } catch (error) {
    showError(error.message);
    document.querySelector('#catalog-state').textContent = 'Signal unavailable';
  }
}

start();
