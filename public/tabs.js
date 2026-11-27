// Switches between the two demos with the URL hash (#bitplanes, #diffusion), so a tab
// can be linked to and survives a refresh. The diffusion tab's model starts loading as
// soon as the page opens, whichever tab is showing, so it's ready when you switch.

const VIEWS = ['bitplanes', 'diffusion'];

function show() {
  const name = VIEWS.includes(location.hash.slice(1)) ? location.hash.slice(1) : 'bitplanes';
  for (const v of VIEWS) document.getElementById(`view-${v}`).hidden = v !== name;
  for (const a of document.querySelectorAll('.tabs a')) {
    if (a.dataset.view === name) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  }
  // The bitplane chart sizes itself to its container, which has no width while hidden.
  if (name === 'bitplanes') window.dispatchEvent(new Event('resize'));
}

window.addEventListener('hashchange', show);
show();

import('./diffusion/chat.js').catch(err => {
  const box = document.getElementById('llmErrors');
  box.hidden = false;
  box.textContent = `Couldn't load the diffusion demo: ${err.message}`;
});
