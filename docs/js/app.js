import { loadWeights, preprocess, forward } from './cnn.js';

const I18N = {
  en: {
    title: 'CIFAR-10 CNN Lab', subtitle: 'A compact PyTorch network, running live in your browser',
    code: 'Source code', kAcc: 'test accuracy', kF1: 'macro F1', kParams: 'parameters',
    kTest: 'test images, never used in training', loading: 'Loading model weights…',
    loadError: 'Could not load the model files. Please refresh the page.',
    labH: 'Classify an image', pxNote: '32 × 32 px input, shown 8× larger',
    upload: 'Upload your own image', random: 'Random test image',
    uploadHint: 'Uploaded photos are centre-cropped and shrunk to 32×32, like CIFAR-10. Nothing leaves your device.',
    galH: 'Real CIFAR-10 test images', fAll: 'All', fOk: 'Correct', fBad: 'Mistakes',
    galNote: (n, ok) => `${n} images sampled evenly from the test set. The network gets ${ok} of them right.`,
    cmH: 'Where the model gets confused',
    cmHint: "Rows are the true class, columns the prediction. Each cell shows the share of that class's 1,000 test images. Select a cell for details.",
    cmCell: (n, t, p, pct) => t === p
      ? `${n} of 1,000 ${t} images (${pct}%) were classified correctly.`
      : `${n} ${t} images (${pct}%) were predicted as ${p}.`,
    pcH: 'Recall per class', role: 'Data Analytics | Business Intelligence | Artificial Intelligence',
    correct: 'correct', wrong: (t) => `wrong · true: ${t}`, own: 'your image', truthIs: 'true label',
    timing: (ms) => `inference ${ms} ms on this device`, switchTo: 'عربي', switchLabel: 'التبديل إلى العربية',
    classes: ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck'],
  },
  ar: {
    title: 'مختبر CIFAR-10 للشبكات الالتفافية', subtitle: 'شبكة PyTorch مدمجة تعمل مباشرة داخل متصفحك',
    code: 'الكود المصدري', kAcc: 'دقة الاختبار', kF1: 'متوسط F1', kParams: 'عدد المعاملات',
    kTest: 'صورة اختبار لم تُستخدم في التدريب', loading: 'جارٍ تحميل أوزان النموذج…',
    loadError: 'تعذّر تحميل ملفات النموذج. حدّث الصفحة وحاول مرة أخرى.',
    labH: 'صنّف صورة', pxNote: 'المدخل 32×32 بكسل، معروض بتكبير 8 مرات',
    upload: 'ارفع صورتك', random: 'صورة اختبار عشوائية',
    uploadHint: 'تُقص الصورة المرفوعة من المنتصف وتُصغّر إلى 32×32 مثل صور CIFAR-10، ولا تغادر جهازك.',
    galH: 'صور اختبار حقيقية من CIFAR-10', fAll: 'الكل', fOk: 'صحيحة', fBad: 'أخطاء',
    galNote: (n, ok) => `${n} صورة مختارة بالتساوي من مجموعة الاختبار، صنّف النموذج ${ok} منها بشكل صحيح.`,
    cmH: 'أين يخلط النموذج بين الفئات',
    cmHint: 'الصفوف هي الفئة الحقيقية والأعمدة هي التوقع، وكل خلية تمثل نسبة من صور الفئة الألف في الاختبار. اختر خلية لعرض التفاصيل.',
    cmCell: (n, t, p, pct) => t === p
      ? `صُنّفت ${n} من 1,000 صورة (${pct}%) من فئة «${t}» بشكل صحيح.`
      : `${n} صورة من فئة «${t}» (${pct}%) توقعها النموذج «${p}».`,
    pcH: 'الاستدعاء لكل فئة', role: 'تحليل البيانات | ذكاء الأعمال | الذكاء الاصطناعي',
    correct: 'صحيح', wrong: (t) => `خطأ · الحقيقة: ${t}`, own: 'صورتك', truthIs: 'الفئة الحقيقية',
    timing: (ms) => `زمن الاستدلال ${ms} ملي ثانية على هذا الجهاز`, switchTo: 'English', switchLabel: 'Switch to English',
    classes: ['طائرة', 'سيارة', 'طائر', 'قطة', 'غزال', 'كلب', 'ضفدع', 'حصان', 'سفينة', 'شاحنة'],
  },
};

const $ = (id) => document.getElementById(id);
const state = { lang: 'en', weights: null, manifest: null, gallery: null, sprite: null,
  current: null, filter: 'all', cmPick: null };
const t = (k) => I18N[state.lang][k];
const fmtPct = (v, d = 1) => (100 * v).toFixed(d) + '%';

function applyLang() {
  const html = document.documentElement;
  html.lang = state.lang;
  html.dir = state.lang === 'ar' ? 'rtl' : 'ltr';
  document.querySelectorAll('[data-i18n]').forEach((el) => {
    const v = t(el.dataset.i18n);
    if (typeof v === 'string') el.textContent = v;
  });
  $('lang').textContent = t('switchTo');
  $('lang').setAttribute('aria-label', t('switchLabel'));
  document.title = `${t('title')} · ${state.lang === 'ar' ? 'أحمد الجابري' : 'Ahmed Aljabri'}`;
  if (state.manifest) { renderGalleryLabels(); renderAnalysis(); if (state.current) renderResult(); }
}

function drawTo(canvas, rgba) {
  const ctx = canvas.getContext('2d');
  const img = new ImageData(new Uint8ClampedArray(rgba), 32, 32);
  if (canvas.width === 32) { ctx.putImageData(img, 0, 0); return; }
  const tmp = document.createElement('canvas');
  tmp.width = tmp.height = 32;
  tmp.getContext('2d').putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(tmp, 0, 0, canvas.width, canvas.height);
}

function classify(rgba, label) {
  const t0 = performance.now();
  const probs = forward(state.weights, preprocess(rgba, state.manifest.mean, state.manifest.std));
  state.current = { rgba, label, probs, ms: performance.now() - t0 };
  drawTo($('big'), rgba);
  renderResult();
}

function renderResult() {
  const { probs, label, ms } = state.current;
  const names = t('classes');
  const order = probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]);
  const top = order[0][1];
  let badge;
  if (label == null) badge = `<span class="badge own">${t('own')}</span>`;
  else if (label === top) badge = `<span class="badge ok">${t('correct')}</span>`;
  else badge = `<span class="badge bad">${t('wrong')(names[label])}</span>`;
  $('verdict').innerHTML = `<span class="pred">${names[top]}</span><span class="val">${fmtPct(order[0][0])}</span>${badge}`;
  $('bars').innerHTML = order.map(([p, i]) => `
    <li class="${i === top ? 'lead' : ''} ${i === label ? 'truth' : ''}">
      <span class="name">${names[i]}</span>
      <span class="track"><span class="fill" style="width:${(100 * p).toFixed(2)}%"></span></span>
      <span class="val">${fmtPct(p)}</span>
    </li>`).join('');
  $('timing').textContent = t('timing')(ms.toFixed(1)) + (label != null ? ` · ● ${t('truthIs')}` : '');
}

function spriteRGBA(k) {
  const cols = state.gallery.columns;
  const r = Math.floor(k / cols), c = k % cols;
  return state.sprite.getImageData(c * 32, r * 32, 32, 32).data;
}

function buildGallery() {
  const g = $('gallery');
  g.innerHTML = '';
  state.gallery.items.forEach((item, k) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'thumb' + (item.pred === item.label ? '' : ' bad');
    b.dataset.k = k;
    const c = document.createElement('canvas');
    c.width = c.height = 32;
    drawTo(c, spriteRGBA(k));
    b.append(c);
    const row = document.createElement('span');
    row.className = 'lab-row';
    row.innerHTML = '<span class="dot"></span><span class="nm"></span>';
    b.append(row);
    b.addEventListener('click', () => selectThumb(k));
    g.append(b);
  });
  renderGalleryLabels();
}

function renderGalleryLabels() {
  const names = t('classes');
  const items = state.gallery.items;
  document.querySelectorAll('.thumb').forEach((b) => {
    const it = items[+b.dataset.k];
    b.querySelector('.nm').textContent = names[it.pred];
    b.setAttribute('aria-label', `${names[it.pred]} (${names[it.label]})`);
  });
  const ok = items.filter((i) => i.pred === i.label).length;
  $('gal-note').textContent = t('galNote')(items.length, ok);
}

function selectThumb(k) {
  document.querySelectorAll('.thumb').forEach((b) => b.classList.toggle('sel', +b.dataset.k === k));
  classify(spriteRGBA(k), state.gallery.items[k].label);
}

function applyFilter(f) {
  state.filter = f;
  document.querySelectorAll('.seg button').forEach((b) => b.classList.toggle('on', b.dataset.filter === f));
  document.querySelectorAll('.thumb').forEach((b) => {
    const bad = b.classList.contains('bad');
    b.hidden = (f === 'ok' && bad) || (f === 'bad' && !bad);
  });
}

function cellColor(v, diag) {
  // teal for the diagonal, coral for confusions; opacity carries the value
  const a = diag ? 0.12 + 0.88 * v : Math.min(1, 0.08 + 4 * v);
  return diag ? `rgba(60,200,180,${a.toFixed(3)})` : `rgba(255,107,107,${a.toFixed(3)})`;
}

function renderAnalysis() {
  const m = state.manifest.metrics;
  if (!m.confusion_matrix) return;
  const names = t('classes');
  const cm = m.confusion_matrix;
  let html = '<thead><tr><th></th>' + names.map((n) => `<th scope="col"><span>${n}</span></th>`).join('') + '</tr></thead><tbody>';
  cm.forEach((row, i) => {
    const total = row.reduce((a, b) => a + b, 0);
    html += `<tr><th scope="row">${names[i]}</th>` + row.map((n, j) => {
      const v = n / total;
      const txt = v >= 0.005 ? Math.round(100 * v) : '';
      const dark = i === j && v > 0.55;
      return `<td tabindex="0" data-i="${i}" data-j="${j}" style="background:${cellColor(v, i === j)};color:${dark ? '#06231f' : '#e8edf4'}" title="${n}">${txt}</td>`;
    }).join('') + '</tr>';
  });
  $('cm').innerHTML = html + '</tbody>';
  $('cm').querySelectorAll('td').forEach((td) => {
    const pick = () => { state.cmPick = [+td.dataset.i, +td.dataset.j]; showCell(); };
    td.addEventListener('click', pick);
    td.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(); } });
  });
  showCell();

  const rec = names.map((n, i) => [m.per_class[I18N.en.classes[i]].recall, i]).sort((a, b) => b[0] - a[0]);
  $('recall').innerHTML = rec.map(([r, i]) => `
    <li class="${r < m.accuracy ? 'low' : ''}"><span>${names[i]}</span>
    <span class="track"><span class="fill" style="width:${(100 * r).toFixed(1)}%"></span></span>
    <span class="val">${fmtPct(r)}</span></li>`).join('');
}

function showCell() {
  const m = state.manifest.metrics;
  if (!state.cmPick) {  // default: the most common confusion
    const top = m.top_confusions[0];
    state.cmPick = [I18N.en.classes.indexOf(top.true), I18N.en.classes.indexOf(top.predicted)];
  }
  const [i, j] = state.cmPick;
  const n = m.confusion_matrix[i][j];
  const total = m.confusion_matrix[i].reduce((a, b) => a + b, 0);
  const names = t('classes');
  $('cm').querySelectorAll('td').forEach((td) => td.classList.toggle('picked', +td.dataset.i === i && +td.dataset.j === j));
  $('cm-detail').textContent = t('cmCell')(n, names[i], names[j], (100 * n / total).toFixed(1));
}

function loadUpload(file) {
  if (!file || !file.type.startsWith('image/')) return;
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.onload = () => {
    const s = Math.min(img.width, img.height);
    const c = document.createElement('canvas');
    c.width = c.height = 32;
    const ctx = c.getContext('2d');
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(img, (img.width - s) / 2, (img.height - s) / 2, s, s, 0, 0, 32, 32);
    URL.revokeObjectURL(url);
    document.querySelectorAll('.thumb').forEach((b) => b.classList.remove('sel'));
    classify(ctx.getImageData(0, 0, 32, 32).data, null);
  };
  img.src = url;
}

async function init() {
  const params = new URLSearchParams(location.search);
  if (params.get('lang') === 'ar' || (!params.get('lang') && navigator.language?.startsWith('ar'))) state.lang = 'ar';
  applyLang();
  try {
    const [manifest, buf, gallery, spriteImg] = await Promise.all([
      fetch('model/model.json').then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }),
      fetch('model/weights.bin').then((r) => { if (!r.ok) throw new Error(r.status); return r.arrayBuffer(); }),
      fetch('model/gallery.json').then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }),
      new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = 'model/gallery.png'; }),
    ]);
    state.manifest = manifest;
    state.weights = loadWeights(manifest, buf);
    state.gallery = gallery;
    const sc = document.createElement('canvas');
    sc.width = spriteImg.width; sc.height = spriteImg.height;
    state.sprite = sc.getContext('2d', { willReadFrequently: true });
    state.sprite.drawImage(spriteImg, 0, 0);
  } catch (err) {
    console.error(err);
    $('status').textContent = t('loadError');
    $('status').classList.add('error');
    return;
  }
  const m = state.manifest.metrics;
  $('k-acc').textContent = m.accuracy != null ? fmtPct(m.accuracy) : '–';
  $('k-f1').textContent = m.macro_f1 != null ? m.macro_f1.toFixed(3) : '–';
  $('k-params').textContent = (state.manifest.total_floats / 1000).toFixed(0) + 'K';
  $('k-test').textContent = (m.test_images ?? 10000).toLocaleString('en-US');
  $('status').hidden = true;
  buildGallery();
  renderAnalysis();

  selectThumb(params.has('img') ? +params.get('img') : 0);

}

$('lang').addEventListener('click', () => { state.lang = state.lang === 'en' ? 'ar' : 'en'; applyLang(); });
$('random').addEventListener('click', () => {
  if (state.gallery) selectThumb(Math.floor(Math.random() * state.gallery.items.length));
});
$('file').addEventListener('change', (e) => loadUpload(e.target.files[0]));
document.querySelectorAll('.seg button').forEach((b) => b.addEventListener('click', () => applyFilter(b.dataset.filter)));
const drop = $('drop');
['dragenter', 'dragover'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('drag'); }));
['dragleave', 'drop'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove('drag'); }));
drop.addEventListener('drop', (e) => loadUpload(e.dataTransfer.files[0]));
init();
