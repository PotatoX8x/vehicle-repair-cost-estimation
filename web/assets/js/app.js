import { api, ApiError, SignInRequired } from './api.js';
import { ACTIONS, SEGMENT_BASIS, VERDICTS, countryName, render, useReference } from './messages.js';
import { zip } from './zip.js';

const SVG_NS = 'http://www.w3.org/2000/svg';
const POLL_MS = 1200;
// Longest wait between retries while the server cannot be reached
const RETRY_MAX_MS = 30000;
const ACCEPT = 'image/jpeg,image/png,image/webp';

const view = document.getElementById('view');
let reference = null;
// The signed-in account, { email }, or null
let user = null;
// Bumped on every navigation so a stale poll loop knows to stop
let routeToken = 0;
// Frees what the shown page holds (photo previews) before the next one is drawn
let leaveView = () => {};

function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) continue;
    if (key.startsWith('on')) el.addEventListener(key.slice(2), value);
    else if (key === 'class') el.className = value;
    else el.setAttribute(key, value === true ? '' : value);
  }
  el.append(...children.flat().filter((c) => c !== null && c !== undefined && c !== false));
  return el;
}

function s(tag, attrs = {}) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
  return el;
}

function errorBox(message) {
  return h('p', { class: 'error' }, message);
}

// Line icons drawn with the text color; trusted constants, so innerHTML is safe
const ICONS = {
  trash:
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/><line x1="10" y1="11" x2="10" y2="17"/><line x1="14" y1="11" x2="14" y2="17"/></svg>',
};

function icon(name) {
  const el = h('span', { class: 'icon', 'aria-hidden': 'true' });
  el.innerHTML = ICONS[name];
  return el;
}

// Times are shown as stored, in UTC, whatever the browser's time zone
function formatTime(iso) {
  return `${new Date(iso).toLocaleString(undefined, { timeZone: 'UTC' })} UTC`;
}

function labelOf(list, value) {
  return (list || []).find((item) => item.value === value)?.label ?? value;
}

async function loadReference() {
  if (!reference) {
    const loaded = await api.reference();
    loaded.countries = loaded.countries.map((code) => ({ value: code, label: countryName(code) }));
    useReference(loaded);
    reference = loaded;
  }
  return reference;
}

function setActiveNav(name) {
  for (const link of document.querySelectorAll('[data-nav]')) {
    link.classList.toggle('is-active', link.dataset.nav === name);
  }
}

function showAccount() {
  document.getElementById('account').hidden = !user;
  document.getElementById('account-email').textContent = user ? user.email : '';
  for (const link of document.querySelectorAll('[data-nav]')) link.hidden = !user;
}

async function route() {
  const token = ++routeToken;
  leaveView();
  leaveView = () => {};
  const hash = location.hash || '#/';
  const match = hash.match(/^#\/assessments\/([0-9a-f-]{36})$/);
  try {
    await loadReference();
    if (!user) {
      user = await api.me();
      showAccount();
    }
    if (match) {
      setActiveNav(null);
      await renderResult(match[1], token);
    } else if (hash === '#/history') {
      setActiveNav('history');
      await renderHistory();
    } else {
      setActiveNav('new');
      renderNew();
    }
  } catch (err) {
    if (err instanceof SignInRequired) {
      user = null;
      showAccount();
      renderSignIn();
    } else {
      view.replaceChildren(errorBox(err.message));
    }
  }
}

document.getElementById('sign-out').addEventListener('click', async () => {
  await api.logout().catch(() => null);
  user = null;
  showAccount();
  location.hash = '#/';
  route();
});

window.addEventListener('hashchange', route);

// A link to the page already shown changes no hash, so it would do nothing;
// it draws the page afresh instead (New assessment starts an empty form)
document.addEventListener('click', (e) => {
  const link = e.target.closest('a[href^="#"]');
  if (!link || e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
  if (link.getAttribute('href') !== (location.hash || '#/')) return;
  e.preventDefault();
  route();
});

route();

// Mirrors the server's check, which has the last word
const EMAIL = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

// A labeled input with a message line under it, outside the label so a click
// on the message does not focus the input
function checkedField(input, label) {
  const message = h('span', { class: 'field-message', 'aria-live': 'polite' });
  const field = h('div', { class: 'field' }, h('label', { for: input.id }, label), input, message);
  return {
    input,
    field,
    show(text) {
      message.textContent = text;
      input.classList.toggle('is-invalid', Boolean(text));
    },
  };
}

// Each mode builds a fresh form: password managers read the autocomplete hints
// when a form appears, so switching hints on the same inputs leaves them stale
function renderSignIn(creating = false, emailValue = '') {
  setActiveNav(null);
  const { min: minLength, max: maxLength } = reference.password_length;
  // What the server refused, e.g. an email that already has an account
  const formMessage = h('span', { class: 'field-message', 'aria-live': 'polite' });
  let busy = false;
  const email = checkedField(h('input', {
    id: 'f-email', name: 'email', type: 'email', autocomplete: 'username', maxlength: 255,
  }), 'Email');
  email.input.value = emailValue;
  const password = checkedField(h('input', {
    id: 'f-password',
    name: 'password',
    type: 'password',
    autocomplete: creating ? 'new-password' : 'current-password',
    minlength: creating ? minLength : null,
    maxlength: maxLength,
  }), 'Password');
  const repeat = creating
    ? checkedField(h('input', {
      id: 'f-repeat', name: 'password-repeat', type: 'password', autocomplete: 'new-password', maxlength: maxLength,
    }), 'Repeat password')
    : null;
  const submit = h('button', { class: 'button', type: 'submit' }, creating ? 'Create account' : 'Sign in');
  const tabs = h('div', { class: 'tabs', role: 'tablist' }, [false, true].map((mode) => h('button', {
    class: `tab${mode === creating ? ' is-active' : ''}`,
    type: 'button',
    role: 'tab',
    'aria-selected': String(mode === creating),
    onclick: () => { if (mode !== creating) renderSignIn(mode, email.input.value); },
  }, mode ? 'Sign up' : 'Sign in')));

  // A field's message appears once it has been left, or typed into for the passwords
  const touched = new Set();

  function emailError() {
    const value = email.input.value.trim();
    if (!value) return 'Enter your email.';
    if (!EMAIL.test(value)) return 'Enter an email like name@example.com.';
    return '';
  }

  function passwordError() {
    const { length } = password.input.value;
    if (!length) return 'Enter your password.';
    if (creating && length < minLength) return `At least ${minLength} characters: ${minLength - length} more.`;
    return '';
  }

  // strict: as on submit, with no allowance for a password still being typed
  function repeatError(strict) {
    const value = repeat.input.value;
    if (!value) return 'Repeat the password.';
    if (value === password.input.value) return '';
    // Still being typed out correctly
    const typing = !strict && document.activeElement === repeat.input
      && password.input.value.startsWith(value);
    return typing ? '' : 'The passwords do not match.';
  }

  function validate(strict = false) {
    const errors = { email: emailError(), password: passwordError() };
    if (repeat) errors.repeat = repeatError(strict);
    email.show(touched.has('email') ? errors.email : '');
    password.show(touched.has('password') ? errors.password : '');
    if (repeat) repeat.show(touched.has('repeat') ? errors.repeat : '');
    // Sign-up waits for valid fields. Sign-in stays enabled: Chrome may autofill
    // a saved password without an input event
    const ready = !errors.email && !errors.password
      && (!repeat || repeat.input.value === password.input.value);
    submit.disabled = busy || (repeat !== null && !ready);
    return Object.values(errors).every((error) => !error);
  }

  for (const [name, entry] of Object.entries({ email, password, repeat })) {
    if (!entry) continue;
    entry.input.addEventListener('blur', () => { if (entry.input.value) touched.add(name); validate(); });
    entry.input.addEventListener('input', () => {
      if (name !== 'email') touched.add(name);
      formMessage.textContent = '';
      validate();
    });
  }

  const form = h('form', {
    class: 'panel sign-in',
    novalidate: true,
    onsubmit: async (e) => {
      e.preventDefault();
      formMessage.textContent = '';
      ['email', 'password', 'repeat'].forEach((name) => touched.add(name));
      if (!validate(true)) return;
      busy = true;
      submit.disabled = true;
      try {
        user = await (creating ? api.register : api.login)(email.input.value.trim(), password.input.value);
        showAccount();
        route();
      } catch (err) {
        formMessage.textContent = err.message;
        busy = false;
        validate();
      }
    },
  },
  h('h1', {}, creating ? 'Create an account' : 'Sign in'),
  email.field,
  password.field,
  repeat ? repeat.field : null,
  tabs,
  submit,
  formMessage);

  view.replaceChildren(form);
  validate();
}

const TRI = [
  { value: '', label: 'Unknown' },
  { value: 'true', label: 'Yes' },
  { value: 'false', label: 'No' },
];

function lotFields(ref) {
  return [
    { name: 'vin', label: 'VIN', type: 'text', attrs: { maxlength: 17, placeholder: '17 characters' } },
    { name: 'year', label: 'Year', type: 'number', attrs: { min: 1950, max: new Date().getFullYear() + 2 } },
    { name: 'make', label: 'Make', type: 'text', attrs: { placeholder: 'Toyota' } },
    { name: 'model', label: 'Model', type: 'text', attrs: { placeholder: 'Camry' } },
    { name: 'trim', label: 'Trim', type: 'text', attrs: { placeholder: 'SE' } },
    { name: 'fuel_type', label: 'Fuel', type: 'select', options: ref.fuel_types, value: 'unknown' },
    { name: 'engine_volume', label: 'Engine volume, l', type: 'number', attrs: { min: 0.5, max: 10, step: 0.1, placeholder: '2.5' } },
    { name: 'battery_kwh', label: 'Battery, kWh', type: 'number', attrs: { min: 1, max: 300, step: 0.1, placeholder: '75' } },
    { name: 'odometer', label: 'Odometer', type: 'number', attrs: { min: 0 } },
    { name: 'odometer_unit', label: 'Odometer unit', type: 'select', options: ref.odometer_units },
    { name: 'odometer_status', label: 'Odometer status', type: 'select', options: ref.odometer_statuses, value: 'unknown' },
    { name: 'title_type', label: 'Title / sale document', type: 'select', options: ref.title_types, value: 'unknown' },
    { name: 'primary_damage', label: 'Primary damage', type: 'select', options: ref.damage_zones, value: 'unknown' },
    { name: 'secondary_damage', label: 'Secondary damage', type: 'select', options: [{ value: '', label: '—' }, ...ref.damage_zones] },
    { name: 'run_condition', label: 'Runs', type: 'select', options: ref.run_conditions, value: 'unknown' },
    { name: 'keys_present', label: 'Keys', type: 'tri' },
    { name: 'airbags_deployed', label: 'Airbags deployed', type: 'tri' },
    { name: 'est_retail_value', label: 'Est. retail value, $', type: 'number', attrs: { min: 0, step: 100 } },
    { name: 'current_bid', label: 'Current bid, $', type: 'number', attrs: { min: 0, step: 25 } },
    { name: 'auction', label: 'Auction', type: 'select', options: [{ value: '', label: '—' }, ...ref.auctions] },
    { name: 'lot_number', label: 'Lot number', type: 'text' },
    { name: 'destination_country', label: 'Register in', type: 'select', options: ref.countries, value: ref.countries[0]?.value },
    { name: 'reference_url', label: 'Lot link', type: 'text', wide: true, attrs: { placeholder: 'https://…' } },
    { name: 'description', label: 'Description / notes from the lot card', type: 'textarea', wide: true },
  ];
}

function fieldControl(field) {
  const id = `f-${field.name}`;
  let control;
  if (field.type === 'select' || field.type === 'tri') {
    const options = field.type === 'tri' ? TRI : field.options;
    control = h('select', { id, name: field.name },
      options.map((o) => h('option', { value: o.value, selected: o.value === (field.value ?? '') }, o.label)));
  } else if (field.type === 'textarea') {
    control = h('textarea', { id, name: field.name, maxlength: 5000 });
  } else {
    control = h('input', { id, name: field.name, type: field.type, ...field.attrs });
  }
  return h('label', { class: `field${field.wide ? ' field-wide' : ''}`, for: id }, field.label, control);
}

// Shows the engine and battery fields only for the fuel types that have them
function fitPowertrain(form) {
  const fuel = form.elements.fuel_type.value;
  const { no_engine: noEngine, battery } = reference.powertrain;
  for (const [name, shown] of [['engine_volume', !noEngine.includes(fuel)], ['battery_kwh', battery.includes(fuel)]]) {
    const control = form.elements[name];
    control.closest('.field').hidden = !shown;
    if (!shown) control.value = '';
  }
}

function collectLot(form, fields) {
  const lot = {};
  for (const field of fields) {
    const raw = form.elements[field.name].value.trim();
    if (raw === '') continue;
    if (field.type === 'number') lot[field.name] = Number(raw);
    else if (field.type === 'tri') lot[field.name] = raw === 'true';
    else lot[field.name] = raw;
  }
  return lot;
}

function renderNew() {
  const fields = lotFields(reference);
  const { max_photos: maxPhotos, max_upload_mb: maxMb } = reference.limits;
  const files = [];
  leaveView = () => files.splice(0).forEach((item) => URL.revokeObjectURL(item.url));

  const input = h('input', { type: 'file', accept: ACCEPT, multiple: true, hidden: true });
  const thumbs = h('div', { class: 'thumbs' });
  const counter = h('span', { class: 'muted' });
  const errorSlot = h('div');
  const submit = h('button', { class: 'button', type: 'submit', disabled: true }, 'Run assessment');
  const exportButton = h('button', {
    class: 'button button-secondary', type: 'button', disabled: true,
    title: 'Save the details and the photos as a lot folder: lot.json and the photos it lists',
    onclick: () => exportLot(),
  }, 'Export lot folder…');

  function refreshPhotos() {
    thumbs.replaceChildren(...files.map((item, index) => h('div', { class: 'thumb' },
      h('img', { src: item.url, alt: item.file.name }),
      h('button', {
        class: 'thumb-remove', type: 'button', title: 'Remove',
        onclick: () => { URL.revokeObjectURL(item.url); files.splice(index, 1); refreshPhotos(); },
      }, '×'),
    )));
    counter.textContent = `${files.length} / ${maxPhotos} photos`;
    submit.disabled = files.length === 0;
    exportButton.disabled = files.length === 0;
  }

  function addFiles(list) {
    const accepted = [...list].filter((file) => ACCEPT.split(',').includes(file.type));
    for (const file of accepted.slice(0, maxPhotos - files.length)) {
      files.push({ file, url: URL.createObjectURL(file) });
    }
    refreshPhotos();
  }

  input.addEventListener('change', () => { addFiles(input.files); input.value = ''; });

  // Import a lot folder: a lot.json (see data/samples/README.md) plus its photos
  const importInput = h('input', { type: 'file', webkitdirectory: true, multiple: true, hidden: true });
  const importButton = h('button', {
    class: 'button button-secondary', type: 'button',
    title: 'Pick a folder with a lot.json and the photos it lists',
    onclick: () => importInput.click(),
  }, 'Import lot folder…');
  const notice = h('div');

  async function importLot(list) {
    notice.replaceChildren();
    errorSlot.replaceChildren();
    try {
      const pkg = await readLotPackage(list);
      const problems = fillLot(form, fields, pkg.lot);
      fitPowertrain(form);
      files.splice(0).forEach((item) => URL.revokeObjectURL(item.url));
      addFiles(pkg.photos);
      if (pkg.missing.length) problems.push(`photos not found in the folder: ${pkg.missing.join(', ')}`);
      if (pkg.photos.length > maxPhotos) problems.push(`only the first ${maxPhotos} photos were taken`);
      if (problems.length) notice.replaceChildren(h('p', { class: 'notice' }, `Check the import: ${problems.join('; ')}.`));
    } catch (err) {
      notice.replaceChildren(errorBox(err.message));
    }
  }

  importInput.addEventListener('change', () => { importLot(importInput.files); importInput.value = ''; });

  async function exportLot() {
    notice.replaceChildren();
    errorSlot.replaceChildren();
    exportButton.disabled = true;
    try {
      const saved = await saveLotPackage(lotPackage(collectLot(form, fields), files.map((f) => f.file)));
      notice.replaceChildren(h('p', { class: 'notice' }, saved));
    } catch (err) {
      // Closing the folder picker is not an error
      if (err.name !== 'AbortError') notice.replaceChildren(errorBox(err.message));
    } finally {
      exportButton.disabled = files.length === 0;
    }
  }

  const dropzone = h('div', {
    class: 'dropzone', tabindex: 0, role: 'button',
    onclick: () => input.click(),
    onkeydown: (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.click(); } },
    ondragover: (e) => { e.preventDefault(); dropzone.classList.add('is-over'); },
    ondragleave: () => dropzone.classList.remove('is-over'),
    ondrop: (e) => {
      e.preventDefault();
      dropzone.classList.remove('is-over');
      const dropped = [...e.dataTransfer.files];
      // A lot.json dropped together with its photos is an import, not loose photos
      if (dropped.some(isJsonFile)) importLot(dropped);
      else addFiles(dropped);
    },
  },
  h('p', {}, 'Drop the lot photos here, or ', h('span', { class: 'link' }, 'browse')),
  h('p', { class: 'muted' }, `JPEG, PNG or WebP, up to ${maxMb} MB each`));

  const form = h('form', {
    onsubmit: async (e) => {
      e.preventDefault();
      errorSlot.replaceChildren();
      submit.disabled = true;
      submit.textContent = 'Uploading…';
      try {
        const created = await api.create(files.map((f) => f.file), collectLot(form, fields));
        files.forEach((f) => URL.revokeObjectURL(f.url));
        location.hash = `#/assessments/${created.id}`;
      } catch (err) {
        errorSlot.replaceChildren(errorBox(err.message));
        submit.disabled = false;
        submit.textContent = 'Run assessment';
      }
    },
  },
  h('section', { class: 'panel' },
    h('h2', { class: 'panel-title' }, 'Photos'), dropzone, input, thumbs),
  h('section', { class: 'panel' },
    h('h2', { class: 'panel-title' }, 'Vehicle and lot details'),
    h('div', { class: 'form-grid' }, fields.map(fieldControl))),
  h('div', { class: 'form-actions' }, submit, counter),
  errorSlot);

  form.elements.fuel_type.addEventListener('change', () => fitPowertrain(form));
  fitPowertrain(form);
  refreshPhotos();
  view.replaceChildren(
    h('div', { class: 'page-head' },
      h('h1', {}, 'New assessment'),
      h('div', { class: 'page-actions' }, importButton, exportButton),
      importInput),
    notice,
    form);
}

const LOT_FORMAT = 'vrce-lot';
const LOT_FORMAT_VERSION = 1;

function isJsonFile(file) {
  return file.name.toLowerCase().endsWith('.json');
}

function baseName(path) {
  return String(path).split(/[\\/]/).pop();
}

// Returns { name, lot, photos: File[], missing: string[] }
async function readLotPackage(list) {
  const all = [...list];
  const jsons = all.filter(isJsonFile);
  const manifest = jsons.find((f) => f.name.toLowerCase() === 'lot.json') ?? (jsons.length === 1 ? jsons[0] : null);
  if (!manifest) {
    throw new Error(jsons.length ? 'Several JSON files and none is named lot.json.' : 'No lot.json in the selected folder.');
  }

  let doc;
  try {
    doc = JSON.parse(await manifest.text());
  } catch {
    throw new Error(`${manifest.name} is not valid JSON.`);
  }
  if (doc?.format !== LOT_FORMAT || doc.version !== LOT_FORMAT_VERSION) {
    throw new Error(`${manifest.name} is not a "${LOT_FORMAT}" version ${LOT_FORMAT_VERSION} file.`);
  }
  if (doc.lot !== undefined && (typeof doc.lot !== 'object' || Array.isArray(doc.lot) || doc.lot === null)) {
    throw new Error(`"lot" in ${manifest.name} must be an object.`);
  }

  const images = all.filter((f) => ACCEPT.split(',').includes(f.type));
  const byName = new Map(images.map((f) => [f.name, f]));
  const photos = [];
  const missing = [];
  if (Array.isArray(doc.photos) && doc.photos.length) {
    // Keep the order the file gives: the first photo is the one shown first
    for (const entry of doc.photos) {
      const name = baseName(typeof entry === 'string' ? entry : entry?.file ?? '');
      const file = byName.get(name);
      if (file) photos.push(file);
      else missing.push(name || '(no name)');
    }
  } else {
    photos.push(...images.sort((a, b) => a.name.localeCompare(b.name)));
  }
  return { lot: doc.lot ?? {}, photos, missing };
}

// Characters Windows, macOS or Linux refuse in a file name
const UNSAFE_NAME = /[<>:"/\\|?*\u0000-\u001f]/g;

function safeFileName(name, fallback) {
  const clean = baseName(name).replace(UNSAFE_NAME, '_').replace(/[. ]+$/, '').trim();
  return clean || fallback;
}

// photo.jpg, photo-2.jpg, ...; compared without case, as Windows and macOS do
function uniqueName(name, taken) {
  const dot = name.lastIndexOf('.');
  const [stem, ext] = dot > 0 ? [name.slice(0, dot), name.slice(dot)] : [name, ''];
  let candidate = name;
  for (let n = 2; taken.has(candidate.toLowerCase()); n += 1) candidate = `${stem}-${n}${ext}`;
  taken.add(candidate.toLowerCase());
  return candidate;
}

// 2021-mercedes-benz-a-class-a-200, from what the lot names
function lotFolderName(lot) {
  const slug = [lot.year, lot.make, lot.model, lot.trim]
    .filter(Boolean)
    .join(' ')
    .normalize('NFKD')
    .replace(/\p{M}/gu, '')
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, '-')
    .replace(/^-+|-+$/g, '');
  return slug || 'lot';
}

// The folder Import lot folder… reads: lot.json and the photos in their order
function lotPackage(lot, photos) {
  const taken = new Set(['lot.json']);
  const entries = photos.map((file, index) => ({
    name: uniqueName(safeFileName(file.name, `photo-${index + 1}.jpg`), taken),
    file,
  }));
  const doc = {
    format: LOT_FORMAT,
    version: LOT_FORMAT_VERSION,
    lot,
    photos: entries.map((entry) => ({ file: entry.name })),
  };
  return {
    folder: lotFolderName(lot),
    manifest: new Blob([`${JSON.stringify(doc, null, 2)}\n`], { type: 'application/json' }),
    photos: entries,
  };
}

// Writes the folder where the File System Access API is offered (Chromium),
// else downloads it as a .zip; resolves to what to tell the user
async function saveLotPackage(pkg) {
  const count = `lot.json and ${pkg.photos.length} photo${pkg.photos.length === 1 ? '' : 's'}`;
  if ('showDirectoryPicker' in window) {
    const parent = await window.showDirectoryPicker({ id: 'vrce-lots', mode: 'readwrite' });
    const name = await freeFolderName(parent, pkg.folder);
    const folder = await parent.getDirectoryHandle(name, { create: true });
    await writeFile(folder, 'lot.json', pkg.manifest);
    for (const photo of pkg.photos) await writeFile(folder, photo.name, photo.file);
    return `Saved ${count} to ${parent.name}/${name}.`;
  }
  const archive = await zip([
    { path: `${pkg.folder}/lot.json`, blob: pkg.manifest },
    ...pkg.photos.map((photo) => ({ path: `${pkg.folder}/${photo.name}`, blob: photo.file })),
  ]);
  download(archive, `${pkg.folder}.zip`);
  return `Downloaded ${pkg.folder}.zip with ${count}; unzip it to get the folder.`;
}

// name, name-2, ...: never writes into a folder that is already there
async function freeFolderName(parent, name) {
  for (let n = 1; ; n += 1) {
    const candidate = n === 1 ? name : `${name}-${n}`;
    try {
      await parent.getDirectoryHandle(candidate);
    } catch (err) {
      if (err.name === 'NotFoundError') return candidate;
      // TypeMismatchError: a file has the name, so the next one is tried
      if (err.name !== 'TypeMismatchError') throw err;
    }
  }
}

async function writeFile(folder, name, blob) {
  const handle = await folder.getFileHandle(name, { create: true });
  const writable = await handle.createWritable();
  await writable.write(blob);
  await writable.close();
}

function download(blob, name) {
  const url = URL.createObjectURL(blob);
  h('a', { href: url, download: name }).click();
  // The download has started by the next task; the URL is no longer needed
  setTimeout(() => URL.revokeObjectURL(url));
}

// Resets the form and fills it from a lot object; returns a list of problems
function fillLot(form, fields, lot) {
  form.reset();
  const problems = [];
  const known = new Set(fields.map((f) => f.name));
  const unknown = Object.keys(lot).filter((key) => !known.has(key));
  if (unknown.length) problems.push(`unknown fields ignored: ${unknown.join(', ')}`);

  for (const field of fields) {
    const value = lot[field.name];
    if (value === undefined || value === null) continue;
    const el = form.elements[field.name];
    const text = field.type === 'tri' ? String(Boolean(value)) : String(value);
    if (el.tagName === 'SELECT' && ![...el.options].some((o) => o.value === text)) {
      problems.push(`${field.label}: "${text}" is not a known value`);
      continue;
    }
    el.value = text;
  }
  return problems;
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

// Resolves once the tab is shown, so a hidden tab stops polling
function whenVisible() {
  if (!document.hidden) return Promise.resolve();
  return new Promise((resolve) => {
    document.addEventListener('visibilitychange', function shown() {
      if (document.hidden) return;
      document.removeEventListener('visibilitychange', shown);
      resolve();
    });
  });
}

// Worth retrying: no answer at all, a rate limit, or a server error (a 502
// while the API restarts). Anything else would fail again
function transient(err) {
  return !(err instanceof ApiError) || err.status === 429 || err.status >= 500;
}

// Polls until the run ends. The server answers 304 while nothing changed. A
// failed poll keeps the last view on screen and is retried with growing waits
async function renderResult(id, token) {
  const state = { photo: 0, showParts: true, showDamage: true, showOrientation: false, showVehicle: false, lastUpdate: null, data: null, offline: false };
  let failures = 0;

  while (token === routeToken) {
    let data;
    try {
      data = await api.get(id);
    } catch (err) {
      if (!state.data || !transient(err)) throw err;
      if (token !== routeToken) return;
      failures += 1;
      if (!state.offline) {
        state.offline = true;
        drawResult(state);
      }
      await sleep(Math.min(POLL_MS * 2 ** failures, RETRY_MAX_MS));
      await whenVisible();
      continue;
    }
    if (token !== routeToken) return;
    failures = 0;
    if (data.updated_at !== state.lastUpdate || state.offline) {
      state.lastUpdate = data.updated_at;
      state.data = data;
      state.offline = false;
      drawResult(state);
    }
    if (data.status !== 'queued' && data.status !== 'running') return;
    await sleep(POLL_MS);
    await whenVisible();
  }
}

function drawResult(state) {
  const data = state.data;
  const busy = data.status === 'queued' || data.status === 'running';

  const head = h('div', { class: 'page-head' },
    h('h1', {}, data.title || 'Assessment'),
    h('span', { class: 'muted' }, formatTime(data.created_at)));

  // replaceChildren would print a null as the text "null"
  view.replaceChildren(...[
    head,
    state.offline ? h('p', { class: 'notice notice-warn' }, 'Connection lost. Retrying…') : null,
    data.error ? errorBox(data.error) : null,
    drawViewer(state),
    h('div', { class: 'cards' },
      damageCard(data, busy),
      adviceCard(data, busy)),
    costCard(data, busy),
    drawFacts(data.lot),
  ].filter(Boolean));
}

function drawViewer(state) {
  const { data } = state;
  const photos = data.photos;
  if (photos.length === 0) return null;
  const photo = photos[Math.min(state.photo, photos.length - 1)];
  const analysis = (data.results.parts || []).find((p) => p.photo_id === photo.id);
  const damage = (data.results.damage?.photos || []).find((p) => p.photo_id === photo.id);

  const overlay = s('svg', {
    class: 'overlay',
    viewBox: `0 0 ${photo.width} ${photo.height}`,
    preserveAspectRatio: 'xMidYMid meet',
  });
  const tooltip = h('div', { class: 'tooltip', hidden: true });
  const stageBox = h('div', { class: 'stage-box' }, h('img', { src: photo.url, alt: photo.filename }), overlay, tooltip);

  // Indexed like the detections, so the list and the photo can light each other up
  const polygons = [];
  const rows = [];
  const setHot = (index, on) => {
    polygons[index]?.classList.toggle('is-hot', on);
    rows[index]?.classList.toggle('is-hot', on);
    if (on) showRow(rows[index]);
  };
  const damagePolygons = [];
  const damageRows = [];
  const setDamageHot = (index, on) => {
    damagePolygons[index]?.classList.toggle('is-hot', on);
    damageRows[index]?.classList.toggle('is-hot', on);
    if (on) showRow(damageRows[index]);
  };

  if (analysis && state.showParts) {
    // Largest first, so a small part lying on a big one (a mirror on a door) stays reachable
    const ordered = analysis.detections
      .map((det, index) => ({ det, index, area: polygonArea(det.polygon) }))
      .filter(({ det }) => det.polygon.length >= 3)
      .sort((a, b) => b.area - a.area);
    for (const { det, index, area } of ordered) {
      const color = reference.part_colors[det.label] || '#ffffff';
      const poly = s('polygon', {
        points: det.polygon.map(([x, y]) => `${x},${y}`).join(' '),
        fill: color,
        stroke: color,
      });
      poly.addEventListener('pointerenter', () => {
        setHot(index, true);
        showTooltip(tooltip, det, area, color);
      });
      poly.addEventListener('pointermove', (e) => moveTooltip(tooltip, stageBox, e));
      poly.addEventListener('pointerleave', () => {
        setHot(index, false);
        tooltip.hidden = true;
      });
      overlay.append(poly);
      polygons[index] = poly;
    }
  }
  // Drawn over the parts: damage is small and lies on top of a panel
  if (damage && state.showDamage) {
    for (const [index, det] of damage.detections.entries()) {
      if (det.polygon.length < 3) continue;
      const color = damageColor(det.label);
      const poly = s('polygon', {
        class: 'damage',
        points: det.polygon.map(([x, y]) => `${x},${y}`).join(' '),
        fill: color,
        stroke: color,
      });
      poly.addEventListener('pointerenter', () => {
        setDamageHot(index, true);
        showDamageTooltip(tooltip, det, color);
      });
      poly.addEventListener('pointermove', (e) => moveTooltip(tooltip, stageBox, e));
      poly.addEventListener('pointerleave', () => {
        setDamageHot(index, false);
        tooltip.hidden = true;
      });
      overlay.append(poly);
      damagePolygons[index] = poly;
    }
  }
  if (analysis?.vehicle && state.showVehicle) {
    overlay.prepend(s('polygon', {
      class: 'vehicle',
      points: analysis.vehicle.polygon.map(([x, y]) => `${x},${y}`).join(' '),
    }));
  }
  if (analysis?.orientation && state.showOrientation) {
    const [[x1, y1], [x2, y2]] = analysis.orientation.arrow;
    const head = s('marker', {
      id: 'nose-head', viewBox: '0 0 10 10', refX: 6, refY: 5,
      markerWidth: 5, markerHeight: 5, orient: 'auto-start-reverse',
    });
    head.append(s('path', { d: 'M0,0 L10,5 L0,10 z' }));
    const defs = s('defs');
    defs.append(head);
    const arrow = s('g', { class: 'nose' });
    arrow.append(s('circle', { cx: x1, cy: y1, r: 4 }), s('line', { x1, y1, x2, y2, 'marker-end': 'url(#nose-head)' }));
    overlay.append(defs, arrow);
  }

  const toggle = (key, text) => h('label', {},
    h('input', {
      type: 'checkbox', checked: state[key],
      onchange: (e) => { state[key] = e.target.checked; drawResult(state); },
    }), ` ${text}`);

  const filmstrip = photos.length > 1 ? h('div', { class: 'filmstrip' },
    photos.map((p, index) => h('button', {
      type: 'button', class: index === state.photo ? 'is-active' : '', title: p.filename,
      onclick: () => { state.photo = index; drawResult(state); },
    }, h('img', { src: p.url, alt: p.filename, loading: 'lazy' })))) : null;

  let damageList = null;
  if (damage?.detections.length) {
    damageList = h('div', {},
      h('h3', { class: 'list-title' }, 'Damage'),
      h('ul', { class: 'part-list' }, damage.detections.map((det, index) => {
        damageRows[index] = h('li', {
          onpointerenter: () => setDamageHot(index, true),
          onpointerleave: () => setDamageHot(index, false),
        },
        h('span', { class: 'swatch is-damage', style: `background:${damageColor(det.label)}` }),
        h('span', { class: 'name', title: det.part ? `${damageLabel(det.label)} on ${det.part}` : damageLabel(det.label) },
          det.part ? `${damageLabel(det.label)} on ${det.part}` : damageLabel(det.label)),
        h('span', { class: 'conf' }, `${Math.round(det.confidence * 100)}%`));
        return damageRows[index];
      })));
  } else if (damage) {
    damageList = h('p', { class: 'muted' }, 'No damage found in this photo.');
  }

  let side;
  if (!analysis) {
    side = h('p', { class: 'muted' }, data.status === 'failed' ? 'Not analyzed.' : 'Analyzing…');
  } else if (analysis.detections.length === 0) {
    side = h('p', { class: 'muted' }, 'No parts found in this photo.');
  } else {
    side = h('div', {},
      h('ul', { class: 'part-list' }, analysis.detections.map((det, index) => {
        rows[index] = h('li', {
          onpointerenter: () => setHot(index, true),
          onpointerleave: () => setHot(index, false),
        },
        h('span', { class: 'swatch', style: `background:${reference.part_colors[det.label] || '#fff'}` }),
        h('span', { class: 'name', title: capitalise(det.name || det.label) }, capitalise(det.name || det.label)),
        det.conflict ? h('span', { class: 'doubt', title: 'The label disagrees with the orientation' }, '?') : null,
        h('span', { class: 'conf' }, `${Math.round(det.confidence * 100)}%`));
        return rows[index];
      })),
      damageList);
  }

  return h('section', { class: 'viewer' },
    h('div', { class: 'panel' },
      h('h2', { class: 'panel-title' }, `Photo ${state.photo + 1} of ${photos.length}`),
      stageBox,
      h('div', { class: 'viewer-controls' }, toggle('showParts', 'Parts'), toggle('showDamage', 'Damage'), toggle('showVehicle', 'Vehicle'), toggle('showOrientation', 'Orientation')),
      filmstrip),
    h('div', { class: 'panel' }, h('h2', { class: 'panel-title' }, 'Parts in this photo'), side));
}

// Scrolls only the row's own list, never the page
function showRow(row) {
  const list = row?.parentElement;
  if (!list) return;
  if (row.offsetTop < list.scrollTop) {
    list.scrollTop = row.offsetTop;
  } else if (row.offsetTop + row.offsetHeight > list.scrollTop + list.clientHeight) {
    list.scrollTop = row.offsetTop + row.offsetHeight - list.clientHeight;
  }
}

function polygonArea(points) {
  let area = 0;
  for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
    area += (points[j][0] + points[i][0]) * (points[j][1] - points[i][1]);
  }
  return Math.abs(area / 2);
}

const SIDE_TEXT = { left: 'Left', right: 'Right' };
const END_TEXT = { front: 'Front', rear: 'Rear' };

function showTooltip(tooltip, det, area, color) {
  const [x1, y1, x2, y2] = det.box;
  const rows = [
    // The title is the name; the model's own label only when it says something else
    ['Label', det.name && det.name !== det.label.toLowerCase() ? det.label : null],
    ['Side', SIDE_TEXT[det.side] ?? det.side],
    ['End', END_TEXT[det.end] ?? det.end],
    ['Check', det.conflict ? 'label disagrees with the orientation' : null],
    ['Confidence', `${(det.confidence * 100).toFixed(1)}%`],
    ['Size', `${Math.round(x2 - x1)} × ${Math.round(y2 - y1)} px`],
    ['Area', `${Math.round(area).toLocaleString()} px²`],
  ].filter(([, value]) => value !== null && value !== undefined && value !== '');

  tooltip.replaceChildren(
    h('div', { class: 'tooltip-title' },
      h('span', { class: 'swatch', style: `background:${color}` }),
      h('span', {}, capitalise(det.name || det.label))),
    ...rows.map(([label, value]) => h('div', { class: 'tooltip-row' }, h('span', {}, label), h('span', {}, value))));
  tooltip.hidden = false;
}

function damageType(code) {
  return (reference.damage_types || []).find((type) => type.value === code);
}

function damageColor(code) {
  return damageType(code)?.color || '#ff4040';
}

// The label of a damage type code; an unknown code is shown as it is
function damageLabel(code) {
  return damageType(code)?.label ?? code;
}

function showDamageTooltip(tooltip, det, color) {
  const [x1, y1, x2, y2] = det.box;
  const percent = (v) => `${(v * 100).toFixed(v < 0.1 ? 1 : 0)}%`;
  const rows = [
    ['Part', det.part || 'not on a detected part'],
    ['Covers', det.part ? `${percent(det.part_share)} of the part` : null],
    ['Confidence', `${(det.confidence * 100).toFixed(1)}%`],
    ['Size', `${Math.round(x2 - x1)} × ${Math.round(y2 - y1)} px`],
    ['Area', `${Math.round(det.area).toLocaleString()} px²`],
  ].filter(([, value]) => value !== null && value !== undefined && value !== '');

  tooltip.replaceChildren(
    h('div', { class: 'tooltip-title' },
      h('span', { class: 'swatch is-damage', style: `background:${color}` }),
      h('span', {}, damageLabel(det.label))),
    ...rows.map(([label, value]) => h('div', { class: 'tooltip-row' }, h('span', {}, label), h('span', {}, value))));
  tooltip.hidden = false;
}

// Follows the pointer inside the photo box without spilling over its edges
function moveTooltip(tooltip, box, event) {
  const frame = box.getBoundingClientRect();
  const size = tooltip.getBoundingClientRect();
  const margin = 8;
  const x = Math.min(event.clientX - frame.left + 14, frame.width - size.width - margin);
  const y = Math.min(event.clientY - frame.top + 14, frame.height - size.height - margin);
  tooltip.style.left = `${Math.max(margin, x)}px`;
  tooltip.style.top = `${Math.max(margin, y)}px`;
}

function stageCard(title, data, stage, busy) {
  const result = data.results[stage];
  let body;
  if (data.stages.find((s) => s.name === stage)?.status === 'skipped') body = h('p', { class: 'muted' }, 'Skipped.');
  else if (!result) body = h('p', { class: 'muted' }, busy ? 'Waiting…' : 'Not available.');
  else body = h('pre', {}, JSON.stringify(result, null, 2));
  return h('section', { class: 'panel' }, h('h2', { class: 'panel-title' }, title), body);
}

function damageCard(data, busy) {
  const result = data.results.damage;
  if (!result) return stageCard('Damage', data, 'damage', busy);

  const parts = result.damaged_parts;
  const body = parts.length === 0
    ? h('p', { class: 'muted' }, 'No damage found.')
    : h('ul', { class: 'damage-list' }, parts.map((entry) => h('li', {},
      h('div', { class: 'damage-part' },
        entry.part ? capitalise(entry.part) : 'Not on a detected part',
        h('span', { class: 'muted' }, entry.photos === 1 ? ' · 1 photo' : ` · ${entry.photos} photos`),
        entry.ambiguous ? h('span', { class: 'cost-flag', title: 'May be the same part as another entry, or one more of its kind' }, 'unsure') : null,
        !entry.ambiguous && entry.alike ? h('span', { class: 'cost-flag', title: 'Other photos may show the same part again; the estimate counts only as many as one photo shows' }, 'maybe repeated') : null),
      h('div', { class: 'damage-types' }, entry.damage.map((d) => h('span', { class: 'damage-tag' },
        h('span', { class: 'swatch is-damage', style: `background:${damageColor(d.type)}` }),
        `${damageLabel(d.type)} ${Math.round(d.confidence * 100)}%`))))));
  return h('section', { class: 'panel' }, h('h2', { class: 'panel-title' }, 'Damage'), body);
}

const VERDICT_TONES = { reasonable: 'is-ok', caution: 'is-warn', avoid: 'is-bad' };

function adviceList(title, items, render = (item) => item) {
  if (!items?.length) return null;
  return h('div', {},
    h('h3', { class: 'list-title' }, title),
    h('ul', { class: 'advice-list' }, items.map((item) => h('li', {}, render(item)))));
}

function adviceCard(data, busy) {
  const result = data.results.advice;
  if (!result) return stageCard('Recommendation', data, 'advice', busy);

  const verdict = VERDICTS[result.verdict];
  const summary = result.summary ?? (result.outline ? render(result.outline) : '');
  const all = result.rules || [];
  const rules = Object.fromEntries(all.map((rule) => [rule.id, rule]));
  // General rules apply to every car of the country; the others were given to the model
  const general = all.filter((rule) => rule.general);
  const given = all.filter((rule) => !rule.general);
  const country = data.lot.destination_country;

  return h('section', { class: 'panel' },
    h('h2', { class: 'panel-title' }, 'Recommendation'),
    verdict ? h('div', { class: `verdict ${VERDICT_TONES[result.verdict]}` }, verdict,
      result.confidence ? h('span', { class: 'verdict-confidence' }, `${result.confidence} confidence`) : null) : null,
    result.note ? h('p', { class: 'stub-note' }, render(result.note)) : null,
    h('p', { class: 'advice-summary' }, summary),
    adviceList('Reasons', result.reasons),
    adviceList('Risks', result.risks, (r) => [h('span', { class: `severity is-${r.severity}` }, r.severity), ` ${r.risk}`]),
    adviceList('Registration', result.registration_notes, (n) => [n.note, ' ', ruleLink(rules[n.rule_id], n.rule_id)]),
    adviceList('Likely hidden damage', result.likely_hidden_damage),
    adviceList('Check before bidding', result.checklist_before_bidding),
    given.length ? h('details', { class: 'advice-rules' },
      h('summary', {}, `Rules given (${given.length})`),
      h('ul', { class: 'advice-list' }, given.map((rule) => h('li', {}, rule.text, ' ', ruleLink(rule, rule.id))))) : null,
    general.length ? h('details', { class: 'advice-rules' },
      h('summary', {}, country ? `Importing to ${countryName(country)}` : 'Importing'),
      h('ul', { class: 'advice-list' }, general.map((rule) => h('li', {}, rule.text, ' ', ruleLink(rule, rule.id))))) : null);
}

function ruleLink(rule, id) {
  if (!rule) return h('span', { class: 'muted' }, `(${id})`);
  return h('span', { class: 'muted' }, '(',
    h('a', { href: rule.source_url, target: '_blank', rel: 'noopener noreferrer', title: rule.source }, rule.id),
    `, checked ${rule.verified_on})`);
}

function usd(value) {
  return `$${Math.round(value).toLocaleString('en-US')}`;
}

function uah(value, rate) {
  return `${Math.round(value * rate).toLocaleString('uk-UA')} ₴`;
}

function span(low, high, format = usd) {
  return low === high ? format(low) : `${format(low)}–${format(high)}`;
}

function costLine(line) {
  const [hoursLow, hoursHigh] = line.labour_hours;
  const detail = [
    line.parts_usd[1] ? `Parts ${span(...line.parts_usd)}` : null,
    hoursHigh ? `Labour ${span(hoursLow, hoursHigh, (v) => `${v} h`)} ${span(...line.labour_usd)}` : null,
    line.paint_usd[1] ? `Paint ${span(...line.paint_usd)}` : null,
  ].filter(Boolean).join(' · ');
  const where = [
    line.scope ? `Priced for ${line.scope.name}` : null,
    line.lead_time_days ? `parts in about ${line.lead_time_days} days` : null,
  ].filter(Boolean).join(' · ');
  const name = line.part ? capitalise(line.part) : line.assumed ? 'Not in the photos' : 'Not on a detected part';
  return h('tr', { class: line.uncertain ? 'is-uncertain' : null },
    h('td', {},
      h('div', {}, name,
        line.assumed ? h('span', { class: 'cost-flag', title: 'Implied by the lot details' }, 'assumed') : null,
        line.uncertain ? h('span', { class: 'cost-flag', title: 'Low-confidence damage, or a part that may be the same as another line or one more of its kind: counts toward the high total only' }, 'unsure') : null),
      h('div', { class: 'cost-detail' }, render(line.reason)),
      detail ? h('div', { class: 'cost-detail' }, detail) : null,
      where ? h('div', { class: 'cost-detail' }, where) : null,
      line.notes.length ? h('div', { class: 'cost-detail is-note' }, line.notes.map(render).join('; ')) : null),
    h('td', {}, ACTIONS[line.action] ?? line.action),
    h('td', { class: 'num' }, line.high_usd ? span(line.low_usd, line.high_usd) : '—'));
}

function costCard(data, busy) {
  const result = data.results.cost;
  if (!result) return stageCard('Repair cost', data, 'cost', busy);

  const rate = result.uah_per_usd;
  const total = h('div', { class: 'cost-total' },
    h('div', { class: 'cost-expected' }, usd(result.expected_usd)),
    rate ? h('div', { class: 'cost-uah' }, uah(result.expected_usd, rate)) : null,
    h('div', { class: 'muted' }, `range ${span(result.low_usd, result.high_usd)}`
      + (rate ? ` (${span(result.low_usd, result.high_usd, (v) => uah(v, rate))})` : '')),
    result.repair_ratio !== null
      ? h('div', { class: 'muted' }, `${Math.round(result.repair_ratio * 100)}% of the retail value`)
      : null,
    result.lead_time_days
      ? h('div', { class: 'muted' }, `parts in up to ${result.lead_time_days} days`)
      : null);

  const lines = result.lines.length === 0
    ? h('p', { class: 'muted' }, 'Nothing to price.')
    : h('div', { class: 'cost-scroll' }, h('table', { class: 'cost-table' },
      h('thead', {}, h('tr', {}, h('th', {}, 'Part'), h('th', {}, 'Work'), h('th', { class: 'num' }, 'Cost'))),
      h('tbody', {}, result.lines.map(costLine))));

  const basis = SEGMENT_BASIS[result.segment_basis] ?? result.segment_basis;
  const foot = [
    `Priced as ${result.segment} (${basis}), prices valid on ${result.priced_on}.`,
    rate ? `NBU rate ${rate.toFixed(2)} ₴/$ on ${result.rate_date}.` : 'No exchange rate: dollars only.',
    result.sources.length ? `Sources: ${result.sources.map((s) => s.title).join('; ')}.` : null,
  ].filter(Boolean).join(' ');

  return h('section', { class: 'panel cost-panel' },
    h('h2', { class: 'panel-title' }, 'Repair cost'),
    total,
    result.warnings.length ? h('ul', { class: 'cost-warnings' }, result.warnings.map((w) => h('li', {}, render(w)))) : null,
    lines,
    h('p', { class: 'cost-foot' }, foot));
}

function capitalise(text) {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

function drawFacts(lot) {
  const yesNo = (v) => (v === null || v === undefined ? null : v ? 'Yes' : 'No');
  const money = (v) => (v === null || v === undefined ? null : `$${v.toLocaleString()}`);
  const rows = [
    ['VIN', lot.vin],
    ['Fuel', labelOf(reference.fuel_types, lot.fuel_type)],
    ['Engine volume', lot.engine_volume != null ? `${lot.engine_volume} l` : null],
    ['Battery', lot.battery_kwh != null ? `${lot.battery_kwh} kWh` : null],
    ['Odometer', lot.odometer != null ? `${lot.odometer.toLocaleString()} ${lot.odometer_unit}` : null],
    ['Odometer status', labelOf(reference.odometer_statuses, lot.odometer_status)],
    ['Title', labelOf(reference.title_types, lot.title_type)],
    ['Primary damage', labelOf(reference.damage_zones, lot.primary_damage)],
    ['Secondary damage', lot.secondary_damage && labelOf(reference.damage_zones, lot.secondary_damage)],
    ['Runs', labelOf(reference.run_conditions, lot.run_condition)],
    ['Keys', yesNo(lot.keys_present)],
    ['Airbags deployed', yesNo(lot.airbags_deployed)],
    ['Est. retail value', money(lot.est_retail_value)],
    ['Current bid', money(lot.current_bid)],
    ['Auction', lot.auction && labelOf(reference.auctions, lot.auction)],
    ['Lot number', lot.lot_number],
    ['Register in', labelOf(reference.countries, lot.destination_country)],
  ].filter(([, value]) => value !== null && value !== undefined && value !== '');

  return h('section', { class: 'panel' },
    h('h2', { class: 'panel-title' }, 'Lot details'),
    h('dl', { class: 'facts' }, rows.map(([k, v]) => h('div', {}, h('dt', {}, k), h('dd', {}, String(v))))),
    lot.description ? h('p', { class: 'muted' }, lot.description) : null);
}

function recommendationCell(item) {
  const verdict = VERDICTS[item.verdict];
  if (verdict) return h('td', { class: `verdict-text ${VERDICT_TONES[item.verdict]}` }, verdict);
  const pending = { queued: 'In progress', running: 'In progress', failed: 'Failed' }[item.status];
  return h('td', { class: 'muted' }, pending || '—');
}

// "Delete this assessment?" under the trash icon; on <body>, so the table can
// be redrawn under it
let confirmBox = null;

function closeConfirm() {
  confirmBox?.remove();
  confirmBox = null;
}

document.addEventListener('click', closeConfirm);
window.addEventListener('hashchange', closeConfirm);

function confirmDelete(anchor, item) {
  closeConfirm();
  const errorSlot = h('p', { class: 'confirm-error' });
  const yes = h('button', {
    class: 'confirm-yes',
    type: 'button',
    onclick: async () => {
      yes.disabled = true;
      try {
        await api.remove(item.id);
        closeConfirm();
        await renderHistory();
      } catch (err) {
        if (err instanceof SignInRequired) { closeConfirm(); route(); return; }
        errorSlot.textContent = err.message;
        yes.disabled = false;
      }
    },
  }, 'Delete');
  const box = h('div', { class: 'confirm-box', onclick: (e) => e.stopPropagation() },
    h('p', { class: 'confirm-text' }, 'Delete this assessment with its photos?'),
    errorSlot,
    h('div', { class: 'confirm-actions' },
      h('button', { class: 'confirm-no', type: 'button', onclick: closeConfirm }, 'Cancel'),
      yes));
  document.body.append(box);

  const at = anchor.getBoundingClientRect();
  const size = box.getBoundingClientRect();
  const margin = 8;
  const left = Math.max(margin, Math.min(at.right - size.width, window.innerWidth - size.width - margin));
  box.style.left = `${left}px`;
  box.style.top = `${at.bottom + window.scrollY + 6}px`;
  confirmBox = box;
}

async function renderHistory() {
  const items = await api.list();
  const body = items.length === 0
    ? h('p', { class: 'muted' }, 'No assessments yet.')
    : h('table', { class: 'table' },
      h('thead', {}, h('tr', {},
        h('th', {}, 'Created'), h('th', {}, 'Vehicle'), h('th', { class: 'num' }, 'Bid'),
        h('th', { class: 'num' }, 'Repair estimate'), h('th', {}, 'Recommendation'), h('th'))),
      h('tbody', {}, items.map((item) => h('tr', {
        'data-href': `#/assessments/${item.id}`,
        onclick: () => { location.hash = `#/assessments/${item.id}`; },
      },
      h('td', {}, formatTime(item.created_at)),
      h('td', {}, item.title || '—'),
      h('td', { class: 'num' }, item.current_bid === null ? '—' : usd(item.current_bid)),
      h('td', { class: 'num' }, item.repair_low_usd === null ? '—' : span(item.repair_low_usd, item.repair_high_usd)),
      recommendationCell(item),
      h('td', { class: 'row-actions' }, h('button', {
        class: 'row-delete',
        type: 'button',
        title: 'Delete',
        'aria-label': 'Delete',
        onclick: (e) => { e.stopPropagation(); confirmDelete(e.currentTarget, item); },
      }, icon('trash')))))));

  view.replaceChildren(
    h('div', { class: 'page-head' }, h('h1', {}, 'History')),
    h('section', { class: 'panel' }, body));
}
