;(() => {
  const panel = document.querySelector('.eg-panel');
  if (!panel) return;
  const bins = [...panel.querySelectorAll('.eg-bins button')];
  const play = panel.querySelector('.eg-play');
  const text = panel.querySelector('.eg-reading');
  // Original graph 005101, projected from zero-based half-open spans.
  const readings = [
    'Only the woman is visible.',
    'The woman looks at the man as he speaks.',
    'They look at each other while the man speaks.',
    'The man looks at the woman as he speaks.',
    'Only the man is visible.'
  ];
  let timer = null;
  let current = 2;
  let paused = false;
  function select(i) {
    current = i;
    panel.dataset.bin = i;
    bins.forEach((button, n) => button.setAttribute('aria-pressed', String(n === i)));
    panel.querySelector('.eg-time').textContent = bins[i].querySelector('small').textContent + ' s';
    panel.querySelector('.eg-woman .eg-affect').textContent = i === 4 ? 'Off screen' : 'Neutral';
    panel.querySelector('.eg-man .eg-affect').textContent = i === 0 ? 'Off screen' : 'Neutral';
    text.textContent = readings[i];
  }
  function stop(resumable) {
    clearInterval(timer);
    timer = null;
    paused = resumable;
    play.setAttribute('aria-label', paused ? 'Resume playback' : 'Play all five intervals');
    play.querySelector('use').setAttribute('href', '#play');
  }
  play.addEventListener('click', () => {
    if (timer !== null) return stop(true);
    select(paused && current < 4 ? current : 0);
    play.setAttribute('aria-label', 'Pause playback');
    play.querySelector('use').setAttribute('href', '#pause');
    timer = setInterval(() => {
      if (current === 4) stop(false);
      else select(current + 1);
    }, 800);
  });
  bins.forEach((button, i) => {
    button.setAttribute('aria-label', 'Interval ' + (i + 1) + ', ' + button.querySelector('small').textContent + ' seconds. ' + readings[i]);
    button.addEventListener('click', () => {
      stop(false);
      select(i);
    });
  });
  document.addEventListener('visibilitychange', () => {
    if (document.hidden && timer !== null) stop(true);
  });
})();

(() => {
  'use strict';
  // Supply the arXiv identifier here when the preprint becomes available.
  const arxivId = '';
  const $ = s => document.querySelector(s);
  const $$ = s => [...document.querySelectorAll(s)];
  if (arxivId) {
    const url = 'https://arxiv.org/abs/' + arxivId;
    const link = document.createElement('a');
    link.className = 'btn';
    link.href = url;
    link.append($('#arxiv svg'), 'arXiv');
    $('#arxiv').replaceWith(link);
    $('#bib').textContent = $('#bib').textContent.replace('  url = {https://github.com/LynionAI/SECI}', '  eprint = {' + arxivId + '},\n  archivePrefix = {arXiv},\n  url = {' + url + '}');
  }

  const menu = $('#menu');
  const close = () => menu.setAttribute('aria-expanded','false');
  menu.addEventListener('click', () => menu.setAttribute('aria-expanded', menu.getAttribute('aria-expanded') !== 'true'));
  document.addEventListener('click', e => { if (!menu.contains(e.target)) close(); });
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && menu.getAttribute('aria-expanded') === 'true') {
      close();
      menu.focus();
    }
  });
  const tabs = $$('#nav a');
  const sections = tabs.map(a => $(a.hash));
  const onScroll = () => {
    let active = 0;
    sections.forEach((s,i) => { if (s.getBoundingClientRect().top <= 130) active = i; });
    if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 4) active = tabs.length-1;
    tabs.forEach((t,i) => {
      t.classList.toggle('active',i === active);
      if (i === active) t.setAttribute('aria-current','location');
      else t.removeAttribute('aria-current');
    });
  };
  onScroll();
  window.addEventListener('scroll',onScroll,{passive:true});

  function connect(selector, select) {
    const buttons = $$(selector+' button');
    buttons.forEach((button,n) => button.addEventListener('click', () => {
      buttons.forEach((b,i) => b.setAttribute('aria-pressed', String(n === i)));
      select(n);
    }));
  }

  // Supplementary Fig. S3. Each target uses a brain-selected donor.
  const cases = [
    ['005257','001515','0.8–1.6','b','Left → Right','Right → Left','Right → Left',
     'The same two people appear in all three frames. The direction of the look reverses during retrieval and stays reversed in the reconstruction.'],
    ['008021','002144','1.6–2.4','c','Left → Right','Unclear target','Unclear target',
     'Both people remain identifiable, but the assessments could not establish who receives the look in either the retrieved clip or the reconstruction.'],
    ['005358','006969','3.2–4.0','f','Left → Right','Only R identified','Only R identified',
     'A directed look is visible in the reconstruction. Only one member of the original pair can be identified, so the look cannot be attributed to the same two people.']
  ];
  connect('#case-switch', index => {
    const [clip,donor,time,letter,source,reference,result,summary] = cases[index];
    $('#case-key').textContent = 'Clip '+clip+' · '+time+' s';
    $('#panel').textContent = letter;
    $$('.triptych figure').forEach((f,i) => {
      const stage = ['viewed','retrieved','matched'][i];
      const label = [source,reference,result][i];
      const image = f.querySelector('img');
      image.src = 'assets/examples/'+clip+'-'+stage+'-marked.webp';
      image.alt = ['Viewed clip '+clip,'Retrieved clip '+donor,'Reconstruction of '+clip][i]+'. '+label+'.';
      f.querySelector('span').textContent = label;
    });
    $('#case-summary').textContent = summary;
  });
  // The plus sign marks targets confirmed by both readers after visual selection.
  const targets = '002652 002654+ 002657 002662 002667+ 002671 005233+ 005247 005257 005324 005329 005331 005358 005363 007935+ 007949+ 007954+ 007962+ 007976+ 008018 008021+';
  for (const item of targets.split(' ')) {
    for (const row of ['brain','visual']) {
      const dot = document.createElement('span');
      const yes = row === 'visual' && item.endsWith('+');
      dot.title = 'Clip '+item.slice(0,6)+(yes ? ' · Confirmed' : ' · Unconfirmed');
      if (yes) dot.className = 'hit';
      $('#'+row).append(dot);
    }
  }

  const rows = $$('tbody tr');
  const metrics = [
    rows.map(r=>Number(r.cells[1].textContent)),
    [.0897,.0895,.0895,.0903,.0885,.0865],
    [.0897,.0816,.0889,.0884,.0937,.0887]
  ];
  function changeMetric(i) {
    const input = ['EEG + fMRI','EEG','fMRI'][i];
    $('.comparison table').classList.toggle('single',i !== 0);
    $$('.joint').forEach(c => c.hidden = i !== 0);
    rows.forEach((r,n) => {
      r.cells[1].textContent = metrics[i][n].toFixed(4);
    });
    for (let col = 1; col < 5; col++) {
      const best = Math.max(...rows.map(r => Number(r.cells[col].textContent)));
      rows.forEach(r => r.cells[col].classList.toggle('best', Number(r.cells[col].textContent) === best));
    }
    $('#table-title').textContent = 'Controlled decoder comparison with '+input;
    $('#score-note').textContent = input+' · Means over three training seeds on 1,620 held-out paired recordings from 810 clips. '+
      (i===0 ? 'The refit uses the same training protocol as the other four decoders.' : 'The single-modality comparison reports directed-relation macro F1.');
  }
  connect('#modality',changeMetric);
  changeMetric(0);

  let feedback;
  $('#copy-btn').addEventListener('click',async () => {
    const label = $('#copy-btn span');
    const bib = $('#bib');
    let copied = false;
    try {
      await navigator.clipboard.writeText(bib.textContent);
      copied = true;
    } catch {
      const selection = window.getSelection();
      const range = document.createRange();
      range.selectNodeContents(bib);
      selection.removeAllRanges();
      selection.addRange(range);
      try { copied = document.execCommand('copy'); } catch {}
      if (copied) selection.removeAllRanges();
    }
    label.textContent = copied ? 'Copied!' : 'Text selected';
    clearTimeout(feedback);
    feedback = setTimeout(() => label.textContent = 'Copy BibTeX',2200);
  });
})();
