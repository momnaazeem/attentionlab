/* API wrappers for AttentionLab. All calls return parsed JSON or throw
   an Error whose .code carries the backend error code. */
async function apiFetch(url, options) {
  const resp = await fetch(url, options || {});
  let data = null;
  try { data = await resp.json(); } catch (e) { data = null; }
  if (!resp.ok) {
    const err = new Error((data && data.message) || "Request failed");
    err.code = (data && data.error) || "ANALYSIS_FAILED";
    err.status = resp.status;
    throw err;
  }
  return data;
}

const API = {
  config: () => apiFetch("/api/config"),
  samples: () => apiFetch("/api/samples"),
  history: () => apiFetch("/api/history"),
  analysis: (id) => apiFetch("/api/analysis/" + encodeURIComponent(id)),
  job: (jobId) => apiFetch("/api/jobs/" + encodeURIComponent(jobId)),

  analyze: (file, goal, lang) => {
    const fd = new FormData();
    fd.append("image", file);
    fd.append("goal", goal);
    fd.append("lang", lang);
    return apiFetch("/api/analyze", { method: "POST", body: fd });
  },

  analyzeSample: (sampleId, lang) => {
    const fd = new FormData();
    fd.append("lang", lang);
    return apiFetch("/api/samples/" + encodeURIComponent(sampleId) + "/analyze",
                    { method: "POST", body: fd });
  },

  compare: (fileA, fileB, lang) => {
    const fd = new FormData();
    fd.append("image_a", fileA);
    fd.append("image_b", fileB);
    fd.append("lang", lang);
    return apiFetch("/api/compare", { method: "POST", body: fd });
  },

  compareSamples: async (lang) => {
    // Demo story: fetch both sample PNGs, then run the normal compare.
    const [ra, rb] = await Promise.all([
      fetch("/samples/bakery-confusing.png"),
      fetch("/samples/bakery-fixed.png"),
    ]);
    const ba = await ra.blob();
    const bb = await rb.blob();
    const fa = new File([ba], "bakery-confusing.png", { type: "image/png" });
    const fb = new File([bb], "bakery-fixed.png", { type: "image/png" });
    return API.compare(fa, fb, lang);
  },

  // Poll a job every ~500ms until done/error; onStage(stage) reports progress.
  pollJob: async (jobId, onStage) => {
    for (let i = 0; i < 240; i++) {
      const data = await API.job(jobId);
      if (data.stage) onStage(data.stage);
      if (data.stage === "done") return data.result;
      if (data.stage === "error") {
        const err = new Error(data.message || "Analysis failed");
        err.code = data.error || "ANALYSIS_FAILED";
        throw err;
      }
      await new Promise((r) => setTimeout(r, 500));
    }
    const err = new Error("Timed out");
    err.code = "ANALYSIS_FAILED";
    throw err;
  },
};

function friendlyError(err) {
  switch (err && err.code) {
    case "BAD_FORMAT": return t("error_bad_format");
    case "FILE_TOO_LARGE": return t("error_too_large");
    case "RATE_LIMITED": return t("error_rate");
    default: return t("error_failed");
  }
}
