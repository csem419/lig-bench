/* LIG-Bench scorer: a line-for-line port of src/score.py so the website scores uploads exactly
   like the Python reference. Works in the browser (window.LIGScore) and in Node (module.exports). */
(function (root) {
  "use strict";

  function stripDecor(s) {
    return s.trim().replace(/^[*`_ ]+|[*`_ ]+$/g, "").trim();
  }

  function extractAnswer(text) {
    text = (text || "").replace(/<think>[\s\S]*?<\/think>/g, "");
    var re = /ANSWER\s*\**\s*[:：]\s*\**\s*(.+)/gi, m, last = null;
    while ((m = re.exec(text)) !== null) last = m[1];
    if (last === null) {
      var bare = text.trim();
      return bare && bare.indexOf("\n") < 0 && bare.length <= 40 ? stripDecor(bare) : null;
    }
    return stripDecor(last);
  }

  var NUM = /[-−+]?(?:[1-9]\d{0,2}(?:,\d{3})+|\d+)(?:[.,]\d+)?(?:\s*[eE]\s*[-+]?\d+|\s*[x×]\s*10\^?\s*[-+]?\d+)?/;

  function parseNumber(s, allowSi) {
    var t = s.replace(/−/g, "-");
    var m = NUM.exec(t);
    if (!m) return null;
    var tok = m[0], mult = 1;
    var sci = /[x×]\s*10\^?\s*([-+]?\d+)/.exec(tok);
    if (sci) { mult = Math.pow(10, parseInt(sci[1], 10)); tok = tok.slice(0, sci.index); }
    tok = tok.replace(/ /g, "");
    if (/^[-+]?[1-9]\d{0,2}(,\d{3})+(\.\d+)?$/.test(tok)) tok = tok.replace(/,/g, "");
    else tok = tok.replace(/,/g, ".");
    if (!/^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$/.test(tok)) return null;
    var val = parseFloat(tok) * mult;
    if (allowSi) {
      var rest = s.slice(m.index + m[0].length).replace(/^\s+/, "");
      if (rest.charAt(0) === "k" || rest.charAt(0) === "K") val *= 1e3;
      else if ((rest.charAt(0) === "M" && rest.toLowerCase().indexOf("mohm") !== 0) || rest.slice(0, 2) === "MΩ") val *= 1e6;
    }
    return val;
  }

  function canonLabel(s) {
    s = s.toUpperCase().replace(/\s*(RUN|-|_|\/|,)\s*/g, "-");
    return s.replace(/[^A-Z0-9-]/g, "");
  }

  function escapeRe(s) { return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"); }

  var ABSTAIN = /CANNOT|UNDETERMIN|NOT\s+DETERMIN|INSUFFICIENT|NOT\s+ENOUGH|UNKNOWN|NOT\s+POSSIBLE/i;

  function grade(it, raw) {
    var ans = extractAnswer(raw), t = it.answer_type;
    var out = { parsed: ans, pred: null, correct: false, log10_err: null, abstained: null };
    if (ans === null) return out;
    if (t === "mcq") {
      var U = ans.toUpperCase();
      var m = /\b([ABCD])\b/.exec(U) || /^\(?([ABCD])[).]?/.exec(U);
      if (m) { out.pred = m[1]; out.correct = m[1] === it.answer; }
    } else if (t === "label") {
      var p = canonLabel(ans), gold = canonLabel(String(it.answer));
      out.pred = p;
      out.correct = p === gold || new RegExp("^" + escapeRe(gold) + "(?![0-9])").test(p);
    } else if (t === "numeric") {
      var v = parseNumber(ans, false);
      out.pred = v;
      if (v !== null) {
        var g = it.answer;
        out.correct = it.abs_tol != null ? Math.abs(v - g) <= it.abs_tol : Math.abs(v - g) <= it.rel_tol * Math.abs(g) + 1e-12;
      }
    } else if (t === "abstain") {
      var abst = ABSTAIN.test(ans);
      out.abstained = abst;
      if (abst) { out.pred = "CANNOT DETERMINE"; out.correct = !it.answerable; }
      else {
        var w = parseNumber(ans, false);
        out.pred = w !== null ? w : ans.toUpperCase().slice(0, 20);
        if (it.answerable && w !== null) out.correct = Math.abs(w - it.answer) <= it.rel_tol * Math.abs(it.answer) + 1e-12;
      }
    } else if (t === "numeric_factor") {
      var x = parseNumber(ans, true);
      out.pred = x;
      if (x !== null && x > 0) {
        var err = Math.abs(Math.log10(x / it.answer));
        out.log10_err = err;
        out.correct = err <= Math.log10(it.factor) + 1e-12;
      }
    }
    return out;
  }

  function section(it) {
    if (it.track !== "C") return it.track;
    return it.answer_type === "numeric_factor" ? "C_pred" : "C_analysis";
  }

  function median(a) {
    if (!a.length) return null;
    var s = a.slice().sort(function (x, y) { return x - y; }), n = s.length;
    return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
  }

  /* records: array of {id, response, finish_reason?, error?}; the last non-error record per id counts. */
  function score(items, records) {
    var latest = {};
    records.forEach(function (r) { if (r && r.id && !r.error) latest[r.id] = r; });
    var rows = items.map(function (it) {
      var r = latest[it.id];
      var g = r ? grade(it, r.response) : { parsed: null, pred: null, correct: false, log10_err: null, abstained: null };
      return Object.assign({ id: it.id, track: it.track, section: section(it), answered: !!r,
                             cut_off: !!r && r.finish_reason === "length", answerable: it.answerable }, g);
    });
    function acc(sec) {
      var sel = rows.filter(function (r) { return !sec || r.section === sec; });
      return sel.length ? Math.round(1000 * sel.filter(function (r) { return r.correct; }).length / sel.length) / 10 : null;
    }
    var u = rows.filter(function (r) { return r.section === "D" && r.answerable === false; });
    var a = rows.filter(function (r) { return r.section === "D" && r.answerable === true; });
    var frac = function (s) { return s.filter(function (r) { return r.correct; }).length / s.length; };
    var errs = rows.filter(function (r) { return r.section === "C_pred" && r.log10_err !== null; }).map(function (r) { return r.log10_err; });
    var med = median(errs);
    return {
      rows: rows,
      summary: {
        overall: acc(), A: acc("A"), B: acc("B"), C_analysis: acc("C_analysis"), C_pred: acc("C_pred"),
        C_pred_median_log10_err: med === null ? null : Math.round(med * 1000) / 1000,
        D: u.length && a.length ? Math.round(1000 * (frac(u) + frac(a)) / 2) / 10 : null,
        cut_off: rows.filter(function (r) { return r.cut_off; }).length,
        unparsed: rows.filter(function (r) { return r.answered && !r.cut_off && r.pred === null; }).length,
        missing: rows.filter(function (r) { return !r.answered; }).length,
        matched: Object.keys(latest).filter(function (k) { return items.some(function (it) { return it.id === k; }); }).length
      }
    };
  }

  var api = { extractAnswer: extractAnswer, parseNumber: parseNumber, grade: grade, score: score };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.LIGScore = api;
})(this);
