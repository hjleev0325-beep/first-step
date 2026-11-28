// 첫 계단 진단기 — 파이썬(scikit-learn) 모델과 같은 계산을 하는 자바스크립트 엔진
// TfidfVectorizer(analyzer='char_wb', ngram_range=(2,3), sublinear_tf=True) + LogisticRegression + 코사인 유사도
(function (root) {
  const ORDER = [2, 1, 0];

  function charWbNgrams(text) {
    const doc = text.toLowerCase().replace(/\s\s+/g, ' ');
    const out = [];
    for (const word of doc.split(/\s+/)) {
      if (!word) continue;
      const w = Array.from(' ' + word + ' ');
      for (let n = 2; n <= 3; n++) {
        let off = 0;
        out.push(w.slice(off, off + n).join(''));
        while (off + n < w.length) { off++; out.push(w.slice(off, off + n).join('')); }
        if (off === 0) break; // 짧은 단어는 한 번만
      }
    }
    return out;
  }

  // 희소 벡터: Map(열 번호 → 값), L2 정규화
  function tfidf(text, vocab, idf) {
    const cnt = new Map();
    for (const g of charWbNgrams(text)) {
      const j = vocab[g];
      if (j !== undefined) cnt.set(j, (cnt.get(j) || 0) + 1);
    }
    let norm = 0;
    for (const [j, c] of cnt) { const v = (1 + Math.log(c)) * idf[j]; cnt.set(j, v); norm += v * v; }
    norm = Math.sqrt(norm) || 1;
    for (const [j, v] of cnt) cnt.set(j, v / norm);
    return cnt;
  }

  function dot(a, b) {
    if (a.size > b.size) [a, b] = [b, a];
    let s = 0;
    for (const [j, v] of a) { const w = b.get(j); if (w !== undefined) s += v * w; }
    return s;
  }

  function Engine(M) {
    this.M = M;
    this.occDocs = M.occ.map(o => tfidf((o.n + ' ').repeat(3) + o.t, M.search.vocab, M.search.idf));
    this.compVecs = M.comp.map(c => tfidf(c[0], M.search.vocab, M.search.idf));
  }

  // 업무 문장 → 협업 수준 (2 도구 활용, 1 AI 협업, 0 사람 주도)
  Engine.prototype.predict = function (sentence) {
    const { vocab, idf, coef, intercept, classes } = this.M.clf;
    const x = tfidf(sentence, vocab, idf);
    let best = -Infinity, arg = 0;
    for (let k = 0; k < classes.length; k++) {
      let z = intercept[k];
      for (const [j, v] of x) z += v * coef[k][j];
      if (z > best) { best = z; arg = k; }
    }
    return { label: classes[arg], known: x.size };
  };

  Engine.prototype.posting = function (lines) {
    const rows = lines.map(t => t.trim()).filter(Boolean).map(t => {
      const p = this.predict(t);
      return { text: t, label: p.label, known: p.known };
    });
    const mix = {};
    for (const e of ORDER) mix[e] = rows.length ? Math.round(100 * rows.filter(r => r.label === e).length / rows.length) : 0;
    return { rows, mix };
  };

  Engine.prototype.keyword = function (kw, nOcc = 3, nComp = 4, thr = 0.25) {
    const M = this.M;
    const kv = tfidf(kw, M.search.vocab, M.search.idf);
    if (!kv.size) return null;
    const s = this.occDocs.map(d => dot(kv, d));
    const idx = s.map((v, i) => i).sort((a, b) => s[b] - s[a]).slice(0, nOcc).filter(i => s[i] >= 0.12);
    if (!idx.length) return null;
    const tot = idx.reduce((a, i) => a + s[i], 0);
    const wt = idx.map(i => s[i] / tot);
    const mix = {};
    ORDER.forEach((e, k) => { mix[e] = idx.reduce((a, i, r) => a + M.occ[i].m[k] * wt[r], 0); });
    const cats = {};
    idx.forEach((i, r) => { for (const [c, v] of Object.entries(M.occ[i].c)) cats[c] = (cats[c] || 0) + v * wt[r]; });
    const ctot = Object.values(cats).reduce((a, b) => a + b, 0);
    const catList = Object.entries(cats).map(([c, v]) => [c, v / (ctot || 1)]).sort((a, b) => b[1] - a[1]).slice(0, 3).filter(x => x[1] > 0);
    const qv = tfidf(idx.map(i => M.occ[i].t).join(' '), M.search.vocab, M.search.idf);
    const sc = this.compVecs.map(c => 0.5 * dot(kv, c) + 0.5 * dot(qv, c));
    const order = sc.map((v, i) => i).sort((a, b) => sc[b] - sc[a]);
    const picks = {};
    for (const e of ORDER) {
      const top = [];
      for (const i of order) { if (M.comp[i][1] === e) { top.push(i); if (top.length === nComp) break; } }
      picks[e] = top.filter(i => sc[i] >= thr).map(i => M.comp[i][0]);
    }
    const main = ORDER.reduce((a, e) => (mix[e] > mix[a] ? e : a), ORDER[0]);
    return {
      keyword: kw,
      occ: idx.map((i, r) => ({ name: M.occ[i].n, sim: s[i], type: M.occ[i].y, score: M.occ[i].s })),
      mix, main, cats: catList, picks,
    };
  };

  root.FirstStep = { Engine, charWbNgrams, tfidf, ORDER };
})(typeof window !== 'undefined' ? window : globalThis);
