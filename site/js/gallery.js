(() => {
  const tasks = window.KITCHEN_TASKS;
  const themes = [...new Set(tasks.map(task => task.theme))];
  const featured = ['CoffeeSetupMug', 'PrepareSandwichStation', 'StackBowlsInSink',
    'ToastBagel', 'GarnishCake', 'ServeTea', 'SetupWineGlasses'];
  const ordered = [...featured.map(id => tasks.find(task => task.id === id)),
    ...tasks.filter(task => !featured.includes(task.id))];
  const find = selector => document.querySelector(selector);
  const dialog = find('#task-detail');
  const image = find('#task-image');
  const cards = find('#cards');
  let current = null;
  let opener = null;

  function asset(task, kind) {
    return 'assets/kitchen-50/gallery/' + task.id + '-' + kind + '.webp';
  }
  function taskURL(id) {
    const url = new URL(location.href);
    url.searchParams.set('task', id);
    return url;
  }
  function card(task) {
    const link = document.createElement('a');
    link.className = 'task-card';
    link.href = taskURL(task.id);
    const preview = new Image(440, 330);
    preview.loading = 'lazy';
    preview.alt = '';
    preview.src = asset(task, 'thumb');
    const title = document.createElement('strong');
    title.textContent = task.title;
    const label = document.createElement('small');
    label.textContent = task.theme;
    link.append(preview, title, label);
    link.addEventListener('click', event => {
      if (event.ctrlKey || event.shiftKey || event.altKey || event.metaKey) return;
      event.preventDefault();
      opener = link;
      history.pushState({ taskDialog: true }, '', link.href);
      syncDetail();
    });
    return link;
  }
  function filter(theme) {
    const rows = theme === 'All tasks' ? ordered : tasks.filter(task => task.theme === theme);
    for (const button of find('#themes').children) {
      button.setAttribute('aria-pressed', String(button.dataset.theme === theme));
    }
    find('#list-title').textContent = theme;
    find('#task-count').textContent = rows.length + ' task classes';
    cards.replaceChildren(...rows.map(card));
  }
  for (const theme of ['All tasks', ...themes]) {
    const button = document.createElement('button');
    button.type = 'button';
    button.dataset.theme = theme;
    button.textContent = theme;
    const count = document.createElement('small');
    count.textContent = theme === 'All tasks' ? tasks.length : tasks.filter(task => task.theme === theme).length;
    button.append(count);
    button.addEventListener('click', () => filter(theme));
    find('#themes').append(button);
  }
  function showView(view) {
    image.src = asset(current, view);
    image.alt = (view === 'scene' ? 'Workspace' : 'Robot view') + ' at the start of the task: ' + current.title;
    for (const button of document.querySelectorAll('[data-view]')) {
      button.setAttribute('aria-pressed', String(button.dataset.view === view));
    }
  }
  function syncDetail() {
    const id = new URL(location.href).searchParams.get('task');
    current = tasks.find(task => task.id === id);
    if (!current) {
      if (dialog.open) dialog.close();
      return;
    }
    find('#detail-title').textContent = current.title;
    find('#detail-theme').textContent = current.theme;
    find('#instruction').textContent = current.instruction;
    find('#task-id').textContent = current.id;
    find('#configuration').textContent = current.layout + ' · ' + current.style;
    find('#robot').textContent = current.robot;
    showView('scene');
    if (!dialog.open) dialog.showModal();
    dialog.scrollTop = 0;
  }
  function dismiss() {
    if (history.state?.taskDialog) {
      history.back();
    } else {
      const url = new URL(location.href);
      url.searchParams.delete('task');
      history.replaceState(null, '', url);
      syncDetail();
    }
  }
  for (const button of document.querySelectorAll('[data-view]')) {
    button.addEventListener('click', () => showView(button.dataset.view));
  }
  find('#dismiss').addEventListener('click', dismiss);
  dialog.addEventListener('cancel', event => { event.preventDefault(); dismiss(); });
  dialog.addEventListener('close', () => {
    (opener?.isConnected ? opener : find('#themes button[aria-pressed=true]')).focus({ preventScroll:true });
  });
  window.addEventListener('popstate', syncDetail);
  filter('All tasks');
  syncDetail();
})();
