'use strict';

const els = {
  form: document.getElementById('ask-form'),
  input: document.getElementById('question'),
  send: document.getElementById('send'),
  messages: document.getElementById('messages'),
  list: document.getElementById('video-list'),
  filter: document.getElementById('video-filter'),
  player: document.getElementById('player'),
  embed: document.getElementById('embed'),
  shell: document.querySelector('.player-shell'),
  empty: document.getElementById('player-empty'),
  nowTitle: document.getElementById('now-title'),
  nowSub: document.getElementById('now-sub'),
  nowTime: document.getElementById('now-time'),
  clear: document.getElementById('clear-chat'),
  health: document.getElementById('health'),
  healthText: document.getElementById('health-text'),
};

const state = {
  videos: [],
  history: [],
  busy: false,
  activeVideo: null,
};

/* ---------------- helpers ---------------- */
const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => (
  { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
));

function formatMarkdown(text) {
  // Deliberately tiny: bold, inline code, lists, paragraphs. No HTML passthrough.
  const lines = escapeHtml(text).split('\n');
  const out = [];
  let list = null;
  for (const raw of lines) {
    const line = raw.trimEnd();
    const bullet = line.match(/^\s*[-*]\s+(.*)$/);
    const numbered = line.match(/^\s*\d+\.\s+(.*)$/);
    if (bullet || numbered) {
      if (!list) { list = []; }
      list.push(`<li>${inline((bullet || numbered)[1])}</li>`);
      continue;
    }
    if (list) { out.push(`<ul>${list.join('')}</ul>`); list = null; }
    if (!line.trim()) continue;
    out.push(`<p>${inline(line)}</p>`);
  }
  if (list) out.push(`<ul>${list.join('')}</ul>`);
  return out.join('') || '<p></p>';
}

function inline(s) {
  return s
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .replace(/(?<!\*)\*([^*]+)\*(?!\*)/g, '<em>$1</em>');
}

function scrollDown() {
  els.messages.scrollTop = els.messages.scrollHeight;
}

/* ---------------- lectures ---------------- */
async function loadVideos() {
  try {
    const res = await fetch('/api/videos');
    const data = await res.json();
    state.videos = data.videos || [];
    renderVideos();
  } catch {
    els.list.innerHTML = '<div class="empty">Could not load the lecture list.</div>';
  }
}

function renderVideos() {
  const q = els.filter.value.trim().toLowerCase();
  const shown = state.videos.filter((v) =>
    !q || v.title.toLowerCase().includes(q) || String(v.video).includes(q));
  if (!shown.length) {
    els.list.innerHTML = '<div class="empty">No lectures match that filter.</div>';
    return;
  }
  els.list.innerHTML = shown.map((v) => `
    <button class="video-item${v.video === state.activeVideo ? ' active' : ''}" data-video="${v.video}">
      <span class="num">${v.video}</span>
      <span class="labels">
        <span class="t">${escapeHtml(v.title)}</span>
        <span class="d">${v.chunks} chunks · ${escapeHtml(v.duration)}</span>
      </span>
    </button>`).join('');

  els.list.querySelectorAll('.video-item').forEach((btn) => {
    btn.addEventListener('click', () => playVideo(Number(btn.dataset.video), 0, null));
  });
}

/* ---------------- player ---------------- */
function playVideo(video, startSeconds, citation) {
  state.activeVideo = video;
  els.list.querySelectorAll('.video-item').forEach((b) => {
    b.classList.toggle('active', Number(b.dataset.video) === video);
  });

  const meta = state.videos.find((v) => v.video === video);
  els.nowTitle.textContent = meta ? `Video ${video} — ${meta.title}` : `Video ${video}`;
  els.nowSub.textContent = citation
    ? `Cited segment ${citation.start_hms}–${citation.end_hms}`
    : 'Jump to any moment with the timeline.';

  els.empty.classList.add('hidden');
  els.nowTime.hidden = false;

  // The server resolves a local file OR a YouTube embed for this lecture, so the
  // client never has to guess whether video files exist in this deployment.
  const source = (citation && citation.source)
    || (meta && meta.source_mode === 'youtube' ? { mode: 'youtube' } : null)
    || { mode: 'local' };

  if (source.mode === 'youtube') {
    showEmbed(video, startSeconds || 0, source.embed_url);
  } else {
    showLocal(video, startSeconds || 0, source.src);
  }
}

function showLocal(video, startSeconds, srcUrl) {
  els.shell.classList.remove('mode-embed');
  els.embed.removeAttribute('src');
  const src = srcUrl || `/video/${video}.mp4`;
  if (els.player.getAttribute('src') !== src) {
    els.player.setAttribute('src', src);
  }
  const seek = () => {
    try {
      els.player.currentTime = Math.max(0, startSeconds || 0);
    } catch { /* metadata not ready yet */ }
    els.player.play().catch(() => { /* autoplay policy — user can press play */ });
  };
  if (els.player.readyState >= 1) seek();
  else els.player.addEventListener('loadedmetadata', seek, { once: true });

  els.player.onerror = () => {
    // Fall back to the YouTube embed rather than showing a broken player.
    fetch(`/api/source/${video}?start=${Math.floor(startSeconds || 0)}`)
      .then((r) => r.json())
      .then((res) => {
        if (res.mode === 'youtube' && res.embed_url) showEmbed(video, startSeconds, res.embed_url);
        else els.nowSub.textContent = 'No playable source for this lecture.';
      })
      .catch(() => { els.nowSub.textContent = 'No playable source for this lecture.'; });
  };
  els.nowSub.textContent = 'Playing local file · ' + (els.nowSub.textContent || '');
}

function showEmbed(video, startSeconds, embedUrl) {
  els.shell.classList.add('mode-embed');
  els.player.pause();
  els.player.removeAttribute('src');
  els.player.load();
  const start = Math.floor(startSeconds || 0);
  const url = embedUrl || `https://www.youtube-nocookie.com/embed/${video}?start=${start}`;
  // Reassign even if unchanged so the iframe reloads and honours the new ?start=.
  els.embed.src = 'about:blank';
  requestAnimationFrame(() => { els.embed.src = url; });
  els.nowTime.textContent = formatClock(start);
}

function formatClock(t) {
  const m = Math.floor(t / 60);
  const s = String(Math.floor(t % 60)).padStart(2, '0');
  return `${m}:${s}`;
}

els.player.addEventListener('timeupdate', () => {
  els.nowTime.textContent = formatClock(els.player.currentTime || 0);
});

/* ---------------- chat ---------------- */
function addUser(text) {
  const el = document.createElement('div');
  el.className = 'msg user';
  el.innerHTML = `<div class="bubble"><p>${escapeHtml(text)}</p></div>`;
  els.messages.appendChild(el);
  scrollDown();
}

function addTyping() {
  const el = document.createElement('div');
  el.className = 'msg assistant';
  el.dataset.typing = '1';
  el.innerHTML = '<div class="bubble"><span class="typing"><i></i><i></i><i></i></span></div>';
  els.messages.appendChild(el);
  scrollDown();
  return el;
}

function verifyBadge(v) {
  if (!v || !v.total) return '';
  const map = {
    SUPPORTED:  { cls: 'ok',   text: 'citations verified against retrieved passages' },
    PARTIAL:    { cls: 'warn', text: `${v.supported}/${v.total} citations verified` },
    UNVERIFIED: { cls: 'bad',  text: 'citations could not be verified — check the lecture' },
  };
  const meta = map[v.status];
  if (!meta) return '';
  const title = (v.citations || [])
    .map((c) => `${c.label} — ${c.status}${c.detail ? ': ' + c.detail : ''}`)
    .join('\n');
  return `<div class="verify ${meta.cls}" title="${escapeHtml(title)}">
    <span class="vdot"></span>${escapeHtml(meta.text)}</div>`;
}

function addAssistant(payload) {
  const el = document.createElement('div');
  el.className = 'msg assistant';

  const cites = (payload.results || []).map((r, i) => `
    <button class="cite" data-idx="${i}">
      <span class="ts">${escapeHtml(r.start_hms)}</span>
      <span class="vd">V${r.video}</span>
      <span class="sc">${(r.score * 100).toFixed(0)}%</span>
    </button>`).join('');

  const t = payload.timings || {};
  const expanded = (payload.expanded || []);
  const expandRow = expanded.length
    ? `<div class="expanded" title="The question was rewritten into lecture vocabulary before searching">
         <span class="elabel">searched as</span>
         ${expanded.map((q) => `<span class="eq">${escapeHtml(q)}</span>`).join('')}
       </div>`
    : '';
  const timing = [
    t.router_ms != null ? `route ${t.router_ms}ms` : '',
    t.embed_ms != null ? `embed ${t.embed_ms}ms` : '',
    t.retrieve_ms != null ? `search ${t.retrieve_ms}ms` : '',
    t.generate_ms != null ? `llm ${t.generate_ms}ms` : '',
    payload.top_score != null ? `top ${payload.top_score}` : '',
  ].filter(Boolean).join(' · ');

  el.innerHTML = `
    <div class="bubble">
      ${formatMarkdown(payload.answer || '')}
      ${cites ? `<div class="cites">${cites}</div>` : ''}
      ${expandRow}
      ${verifyBadge(payload.verification)}
      ${timing ? `<div class="meta-line"><span>${timing}</span></div>` : ''}
    </div>`;

  el.querySelectorAll('.cite').forEach((btn) => {
    btn.addEventListener('click', () => {
      const ref = payload.results[Number(btn.dataset.idx)];
      if (ref) playVideo(ref.video, ref.start, ref);
    });
  });

  els.messages.appendChild(el);
  scrollDown();
}

function addError(message) {
  const el = document.createElement('div');
  el.className = 'msg assistant error';
  el.innerHTML = `<div class="bubble"><p>${escapeHtml(message)}</p></div>`;
  els.messages.appendChild(el);
  scrollDown();
}

async function ask(question) {
  if (state.busy) return;
  state.busy = true;
  els.send.disabled = true;
  addUser(question);
  state.history.push({ role: 'user', content: question });
  const typing = addTyping();

  try {
    const res = await fetch('/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: question, history: state.history.slice(-4, -1) }),
    });
    const data = await res.json();
    typing.remove();

    if (!res.ok) {
      addError(data.error || `Request failed (HTTP ${res.status})`);
      state.history.pop();
      return;
    }

    addAssistant(data);
    state.history.push({ role: 'assistant', content: data.answer || '' });

    if (data.results && data.results.length) {
      const top = data.results[0];
      playVideo(top.video, top.start, top);
    }
    refreshHealth();
  } catch (err) {
    typing.remove();
    addError(`Network error: ${err.message}`);
    state.history.pop();
  } finally {
    state.busy = false;
    els.send.disabled = false;
    els.input.focus();
  }
}

/* ---------------- health ---------------- */
async function refreshHealth() {
  try {
    const res = await fetch('/health');
    const h = await res.json();
    // The engine decides what "healthy" means: a dense deployment needs Ollama, a
    // lexical one has no external dependency at all.
    const dense = h.retrieval_engine === 'dense';
    const ok = h.llm_configured && (!dense || h.embeddings_ready);
    els.health.className = `health ${ok ? 'ok' : 'degraded'}`;
    const engine = h.retrieval_engine === 'lexical' ? 'tf-idf' : 'bge-m3';
    const p = h.retrieval_precision_at_1 != null
      ? `${(h.retrieval_precision_at_1 * 100).toFixed(1)}% p@1`
      : '';
    els.healthText.textContent = !ok
      ? (h.llm_configured ? 'Ollama / bge-m3 offline' : 'LLM key missing')
      : `${h.index_chunks.toLocaleString()} chunks · ${engine} · ${p}`;
    els.health.title = `${h.retrieval_engine} engine${h.serverless ? ' (serverless)' : ''}`;
  } catch {
    els.health.className = 'health degraded';
    els.healthText.textContent = 'server unreachable';
  }
}

/* ---------------- events ---------------- */
els.form.addEventListener('submit', (e) => {
  e.preventDefault();
  const q = els.input.value.trim();
  if (!q || state.busy) return;
  els.input.value = '';
  els.input.style.height = 'auto';
  ask(q);
});

els.input.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    els.form.requestSubmit();
  }
});

els.input.addEventListener('input', () => {
  els.input.style.height = 'auto';
  els.input.style.height = `${Math.min(els.input.scrollHeight, 120)}px`;
});

els.filter.addEventListener('input', renderVideos);

els.clear.addEventListener('click', () => {
  state.history = [];
  els.messages.innerHTML = '';
  addAssistant({ answer: 'Conversation cleared. What would you like to look up?' });
});

/* ---------------- boot ---------------- */
loadVideos();
refreshHealth();
setInterval(refreshHealth, 30000);
els.input.focus();
