const $ = selector => document.querySelector(selector);
const content = $('#content');
const reader = $('select');
let page, requestId = 0, timer;
let saved = [];
try { saved = JSON.parse(localStorage.getItem('newsflow-saved') || '[]'); } catch {}
const stories = new Map();
const escape = value => String(value).replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
const date = stamp => new Date(stamp).toLocaleDateString('en-US', {month:'long', day:'numeric', year:'numeric'});

async function get(path) {
  const response = await fetch('/api/' + path);
  if (!response.ok) throw Error('Unavailable');
  return response.json();
}

function source(story) {
  if (story.category !== 'Live') return story.category + ' archive';
  const name = story.subcategory;
  if (name === 'Just In') return new URL(story.url).hostname.replace(/^www\./, '');
  return name.includes('The Guardian') ? 'The Guardian' : name.split(/ – | \|| Topics:/)[0];
}

function link(story) {
  if (story.category !== 'Live' || !/^https?:\/\//i.test(story.url)) return escape(story.title);
  return `<a href="${escape(story.url)}" target="_blank" rel="noopener noreferrer">${escape(story.title)}</a>`;
}

function bookmark(story) {
  stories.set(story.news_id, story);
  const on = saved.some(item => item.news_id === story.news_id);
  return `<button class="save" data-id="${escape(story.news_id)}" aria-pressed="${on}" aria-label="Save story" title="${on ? 'Remove from saved' : 'Save story'}"><svg width="21" height="21" viewBox="0 0 24 24"><path d="M5 4Q5 3 6 3H18Q19 3 19 4V21L12 16L5 21Z"/></svg></button>`;
}

function card(story, group = []) {
  const outlets = [...new Set(group.map(source))];
  const meta = outlets.length ? outlets.slice(0,2).join('  +  ') + (outlets.length > 2 ? '  +' + (outlets.length-2) : '')
    : source(story) + (story.first_seen ? ' · ' + date(story.first_seen) : '');
  const coverage = outlets.length ? `<details><summary>Compare ${outlets.length} sources</summary>
    ${group.map(item => `<div class="report"><b>${escape(source(item))}</b>${link(item)}</div>`).join('')}</details>` : '';
  return `<article><div class="meta">${escape(meta)}${bookmark(story)}</div>
    <h2>${link(story)}</h2>
    ${story.abstract ? '<p>' + escape(story.abstract) + '</p>' : ''}
    ${story.category !== 'Live' ? `<p class="archive">${story.abstract ? 'Archive excerpt only' : 'Archived headline only'} · <a href="https://www.google.com/search?q=${encodeURIComponent(story.title)}" target="_blank" rel="noopener noreferrer">Search the web for this headline ↗</a></p>` : ''}
    ${story.reason ? '<details><summary>Why this story?</summary><p>' + escape(story.reason) + '</p></details>' : ''}
    ${coverage}</article>`;
}

function renderTop(clusters) {
  const groups = clusters.filter(c => new Set(c.stories.map(source)).size > 1);
  if (!groups.length) return '<p>No overlapping coverage yet. Try For you for individual stories.</p>';
  const [lead, ...rest] = groups;
  const item = c => card(c.lead, c.stories);
  const art = /hormuz|tanker|shipping/i.test(lead.lead.title) ? '<div class="illustration" aria-hidden="true"></div>' : '';
  return `<div class="front"><div class="feature">${art}${item(lead)}</div>
    <aside>${rest.slice(0,3).map(item).join('')}</aside></div>
    ${rest.length > 3 ? '<h3>More coverage</h3><div class="grid">' + rest.slice(3).map(item).join('') + '</div>' : ''}`;
}

async function show(next, query = '', archive = false) {
  const id = ++requestId;
  page = next;
  document.querySelectorAll('nav button').forEach(button => {
    if (button.dataset.page === page) button.setAttribute('aria-current','page');
    else button.removeAttribute('aria-current');
  });
  if (!query) $('input').value = '';
  $('h1').textContent = {top:'Top stories', feed:'For you', saved:'Saved', search:'Results for “' + query + '”'}[page];
  $('label').hidden = page !== 'feed';
  $('#date').hidden = page !== 'top';
  content.textContent = 'Loading stories…';
  try {
    let html;
    if (page === 'top') {
      html = renderTop((await get('clusters/today')).clusters);
    } else {
      const path = page === 'feed' ? 'feed?profile=' + reader.value :
        'search?q=' + encodeURIComponent(query) + (archive ? '' : '&scope=publishers');
      let list = page === 'saved' ? saved : (await get(path)).stories;
      if (page === 'search') list = list.filter(s => archive ? s.category !== 'Live' : s.category === 'Live');
      html = list.length ? '<div class="grid">' + list.map(story => card(story)).join('') + '</div>' :
        page === 'saved' ? '<p>Use the bookmark on a story to save it in this browser.</p>' :
        archive ? '<p>No matching archive excerpts.</p>' : '<p>No matching publisher stories in this edition. Try another search or browse archive excerpts.</p>';
      if (page === 'search') {
        html = `<div class="scope"><strong>${archive ? 'Archive excerpts' : 'Publisher stories'}</strong>
          <button id="scope" data-archive="${!archive}" data-query="${escape(query)}">${archive ? 'Show publisher stories' : 'Browse archive excerpts'}</button></div>` + html;
      }
    }
    if (id === requestId) content.innerHTML = html;
  } catch {
    if (id === requestId) content.innerHTML = '<p>Couldn’t load stories. <button id="retry">Try again</button></p>';
  }
}

$('nav').onclick = event => {
  if (event.target.dataset.page) show(event.target.dataset.page);
};
reader.onchange = () => show('feed');
$('form').onsubmit = event => {
  event.preventDefault();
  const query = $('input').value.trim();
  if (query) show('search', query);
};
content.onclick = event => {
  if (event.target.id === 'scope') return show('search', event.target.dataset.query, event.target.dataset.archive === 'true');
  if (event.target.id === 'retry') show(page, page === 'search' ? $('input').value.trim() : '');
  const button = event.target.closest('.save');
  if (!button) return;
  const story = stories.get(button.dataset.id);
  const remove = button.getAttribute('aria-pressed') === 'true';
  const next = remove ? saved.filter(item => item.news_id !== story.news_id) : [story, ...saved];
  try {
    localStorage.setItem('newsflow-saved', JSON.stringify(next));
    saved = next;
    if (page === 'saved') show('saved');
    else {
      button.setAttribute('aria-pressed', String(!remove));
      button.title = remove ? 'Save story' : 'Remove from saved';
    }
    $('#notice').textContent = remove ? 'Removed from saved' : 'Saved in this browser';
  } catch { $('#notice').textContent = 'Browser storage unavailable'; }
  clearTimeout(timer);
  timer = setTimeout(() => $('#notice').textContent = '', 2200);
};

get('bootstrap').then(data => {
  reader.replaceChildren(...data.profiles.map(p => new Option(p.name, p.id)));
  if (data.last_seen) $('#date').textContent = 'Edition of ' + date(data.last_seen);
}).catch(() => { $('label').textContent = 'Default reader'; });
show('top');
