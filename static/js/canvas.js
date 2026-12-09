/* Canvas rendering for AttentionLab: layered result view.
   Layers: heatmap overlay (opacity), gaze path (numbered, animated),
   ignored zones (dashed), confusion points (pulsing), fix suggestion
   (green dashed), and a Before/After split mode. The canvas content
   itself is never mirrored in RTL — the holder is forced dir=ltr. */

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = src;
  });
}

class AttentionCanvas {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.result = null;
    this.img = null;
    this.heat = null;
    this.state = {
      heatmap: true, opacity: 0.65, gaze: true,
      ignored: false, confusion: false,
      fixBox: null, split: null,
    };
    this.raf = null;
    this.startTime = performance.now();
  }

  async load(result) {
    this.result = result;
    this.startTime = performance.now();
    const [img, heat] = await Promise.all([
      loadImage(result.image_url),
      loadImage(result.heatmap_url),
    ]);
    this.img = img;
    this.heat = heat;
    const maxW = 1000;
    const scale = Math.min(1, maxW / img.naturalWidth);
    this.canvas.width = Math.round(img.naturalWidth * scale);
    this.canvas.height = Math.round(img.naturalHeight * scale);
    this.start();
  }

  setState(partial) {
    Object.assign(this.state, partial);
  }

  start() {
    if (this.raf) cancelAnimationFrame(this.raf);
    const loop = (now) => {
      this.draw(now);
      this.raf = requestAnimationFrame(loop);
    };
    this.raf = requestAnimationFrame(loop);
  }

  stop() {
    if (this.raf) cancelAnimationFrame(this.raf);
    this.raf = null;
  }

  _box(bbox) {
    const W = this.canvas.width, H = this.canvas.height;
    return [bbox[0] * W, bbox[1] * H, bbox[2] * W, bbox[3] * H];
  }

  _elementBbox(elementId) {
    const el = (this.result.elements || []).find((e) => e.id === elementId);
    return el ? el.bbox : null;
  }

  draw(now) {
    const { ctx, canvas } = this;
    if (!this.img) return;
    const W = canvas.width, H = canvas.height;
    const s = this.state;
    ctx.clearRect(0, 0, W, H);

    // Base design
    ctx.drawImage(this.img, 0, 0, W, H);

    // Heatmap: full overlay, or only right of the Before/After divider.
    if (s.heatmap && this.heat) {
      ctx.save();
      if (s.split !== null && s.split !== undefined) {
        const sx = s.split * W;
        ctx.beginPath();
        ctx.rect(sx, 0, W - sx, H);
        ctx.clip();
      }
      ctx.globalAlpha = s.opacity;
      ctx.drawImage(this.heat, 0, 0, W, H);
      ctx.restore();
      ctx.globalAlpha = 1;
    }

    // Before/After divider
    if (s.split !== null && s.split !== undefined) {
      const sx = s.split * W;
      ctx.strokeStyle = "#14B8A6";
      ctx.lineWidth = 3;
      ctx.beginPath(); ctx.moveTo(sx, 0); ctx.lineTo(sx, H); ctx.stroke();
      ctx.fillStyle = "#14B8A6";
      ctx.beginPath(); ctx.arc(sx, H / 2, 16, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "#ffffff";
      ctx.font = "bold 16px system-ui";
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText("↔", sx, H / 2);
    }

    // Ignored zones
    if (s.ignored) {
      ctx.font = "bold 13px system-ui";
      (this.result.ignored || []).forEach((ig) => {
        const bbox = this._elementBbox(ig.element_id);
        if (!bbox) return;
        const [x, y, w, h] = this._box(bbox);
        ctx.strokeStyle = ig.critical ? "#EF4444" : "#F59E0B";
        ctx.lineWidth = 2.5;
        ctx.setLineDash([8, 6]);
        ctx.strokeRect(x, y, w, h);
        ctx.setLineDash([]);
        const label = t("ignored_zone");
        const tw = ctx.measureText(label).width + 14;
        ctx.fillStyle = ig.critical ? "#EF4444" : "#F59E0B";
        ctx.fillRect(x, Math.max(0, y - 22), tw, 22);
        ctx.fillStyle = "#ffffff";
        ctx.textAlign = "left"; ctx.textBaseline = "middle";
        ctx.fillText(label, x + 7, Math.max(11, y - 11));
      });
    }

    // Confusion points (pulsing)
    if (s.confusion) {
      const pulse = 0.55 + 0.45 * Math.sin(now / 280);
      (this.result.confusion_points || []).forEach((cp) => {
        const [x, y, w, h] = this._box(cp.bbox);
        ctx.strokeStyle = `rgba(239,68,68,${0.45 + 0.55 * pulse})`;
        ctx.lineWidth = 3;
        ctx.strokeRect(x, y, w, h);
        ctx.fillStyle = "#EF4444";
        ctx.beginPath(); ctx.arc(x + w, y, 12, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = "#fff";
        ctx.font = "bold 15px system-ui";
        ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText("!", x + w, y + 1);
      });
    }

    // Fix suggestion box
    if (s.fixBox) {
      const [x, y, w, h] = this._box(s.fixBox);
      ctx.strokeStyle = "#22C55E";
      ctx.lineWidth = 3;
      ctx.setLineDash([10, 6]);
      ctx.strokeRect(x, y, w, h);
      ctx.setLineDash([]);
      ctx.fillStyle = "rgba(34,197,94,0.12)";
      ctx.fillRect(x, y, w, h);
    }

    // Gaze path (animated)
    if (s.gaze) this._drawGaze(now);
  }

  _drawGaze(now) {
    const { ctx, canvas } = this;
    const pts = (this.result.gaze_order || []).map((g) => ({
      x: g.x * canvas.width, y: g.y * canvas.height, order: g.order,
    }));
    if (!pts.length) return;
    const elapsed = now - this.startTime;
    const perSegment = 420;
    const totalDuration = perSegment * (pts.length - 1) + 500;
    const cycle = elapsed % (totalDuration + 2200); // pause, then replay
    const progress = Math.min(1, cycle / totalDuration);

    ctx.lineWidth = 3;
    ctx.strokeStyle = "rgba(245,158,11,0.9)";
    const segments = progress * (pts.length - 1);
    for (let i = 0; i < pts.length - 1; i++) {
      const segProgress = Math.max(0, Math.min(1, segments - i));
      if (segProgress <= 0) break;
      const a = pts[i], b = pts[i + 1];
      const ex = a.x + (b.x - a.x) * segProgress;
      const ey = a.y + (b.y - a.y) * segProgress;
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(ex, ey); ctx.stroke();
      if (segProgress >= 1) {
        // Arrowhead at b
        const ang = Math.atan2(b.y - a.y, b.x - a.x);
        ctx.fillStyle = "rgba(245,158,11,0.95)";
        ctx.beginPath();
        ctx.moveTo(b.x, b.y);
        ctx.lineTo(b.x - 11 * Math.cos(ang - 0.42), b.y - 11 * Math.sin(ang - 0.42));
        ctx.lineTo(b.x - 11 * Math.cos(ang + 0.42), b.y - 11 * Math.sin(ang + 0.42));
        ctx.closePath(); ctx.fill();
      }
    }
    // Numbered circles appear as the path reaches them
    pts.forEach((p, i) => {
      if (segments < i - 0.001 && i > 0) return;
      ctx.fillStyle = "#F59E0B";
      ctx.beginPath(); ctx.arc(p.x, p.y, 15, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.arc(p.x, p.y, 15, 0, Math.PI * 2); ctx.stroke();
      ctx.fillStyle = "#0F172A";
      ctx.font = "bold 15px system-ui";
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillText(String(p.order), p.x, p.y + 1);
    });
  }

  // Convert a pointer event to normalized image coords + confusion hit test.
  pointerInfo(event) {
    const rect = this.canvas.getBoundingClientRect();
    const nx = (event.clientX - rect.left) / rect.width;
    const ny = (event.clientY - rect.top) / rect.height;
    return { nx, ny };
  }

  confusionAt(nx, ny) {
    for (const cp of this.result.confusion_points || []) {
      const [x, y, w, h] = cp.bbox;
      if (nx >= x && nx <= x + w && ny >= y && ny <= y + h) return cp;
    }
    return null;
  }
}

/* Static blended render for the compare screen. */
async function drawMiniCompare(canvas, result) {
  const [img, heat] = await Promise.all([
    loadImage(result.image_url), loadImage(result.heatmap_url),
  ]);
  const scale = Math.min(1, 700 / img.naturalWidth);
  canvas.width = Math.round(img.naturalWidth * scale);
  canvas.height = Math.round(img.naturalHeight * scale);
  const ctx = canvas.getContext("2d");
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  ctx.globalAlpha = 0.6;
  ctx.drawImage(heat, 0, 0, canvas.width, canvas.height);
  ctx.globalAlpha = 1;
  // Gaze dots
  (result.gaze_order || []).forEach((g) => {
    const x = g.x * canvas.width, y = g.y * canvas.height;
    ctx.fillStyle = "#F59E0B";
    ctx.beginPath(); ctx.arc(x, y, 13, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#0F172A";
    ctx.font = "bold 13px system-ui";
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(String(g.order), x, y + 1);
  });
}
