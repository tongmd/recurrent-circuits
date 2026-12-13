(() => {
  const DATA = window.RC_DATA;
  if (!DATA) return;

  const SVG_NS = "http://www.w3.org/2000/svg";
  const el = (tag, attrs = {}, text) => {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      node.setAttribute(k, String(v));
    }
    if (text !== undefined) node.textContent = text;
    return node;
  };

  const getLang = () => (document.documentElement.dataset.lang === "zh" ? "zh" : "en");
  const tr = (en, zh) => (getLang() === "zh" ? zh : en);

  // Perceptually smooth scientific ramps
  function accColor(v) {
    const t = Math.max(0, Math.min(1, v));
    // Warm parchment (#f4f1ea) -> soft sky (#c4d8ec) -> steel (#4f7cac) -> deep Prussian (#1d3557)
    const stops = [
      [0.0, [244, 241, 234]],
      [0.35, [205, 222, 238]],
      [0.7, [86, 128, 174]],
      [1.0, [29, 53, 87]],
    ];
    for (let i = 0; i < stops.length - 1; i++) {
      const [t0, c0] = stops[i];
      const [t1, c1] = stops[i + 1];
      if (t <= t1) {
        const u = (t - t0) / (t1 - t0);
        const r = Math.round(c0[0] + u * (c1[0] - c0[0]));
        const g = Math.round(c0[1] + u * (c1[1] - c0[1]));
        const b = Math.round(c0[2] + u * (c1[2] - c0[2]));
        return `rgb(${r},${g},${b})`;
      }
    }
    return "rgb(29,53,87)";
  }

  function dmgColor(val, maxVal) {
    const t = maxVal > 0 ? Math.max(0, Math.min(1, val / maxVal)) : 0;
    if (t <= 0.005) return "#f7f4ed";
    // Soft apricot -> vermilion -> deep crimson
    const stops = [
      [0.0, [248, 230, 218]],
      [0.25, [238, 166, 134]],
      [0.6, [209, 77, 50]],
      [1.0, [132, 24, 20]],
    ];
    for (let i = 0; i < stops.length - 1; i++) {
      const [t0, c0] = stops[i];
      const [t1, c1] = stops[i + 1];
      if (t <= t1) {
        const u = (t - t0) / (t1 - t0);
        const r = Math.round(c0[0] + u * (c1[0] - c0[0]));
        const g = Math.round(c0[1] + u * (c1[1] - c0[1]));
        const b = Math.round(c0[2] + u * (c1[2] - c0[2]));
        return `rgb(${r},${g},${b})`;
      }
    }
    return "rgb(132,24,20)";
  }

  // =========================================================================
  // 1. Language Switcher (syncs html[data-lang] and html[lang] -> presentation.js)
  // =========================================================================
  function setLanguage(lang) {
    const next = lang === "zh" ? "zh" : "en";
    document.documentElement.dataset.lang = next;
    document.documentElement.lang = next === "zh" ? "zh-CN" : "en";
    try {
      localStorage.setItem("rc_lang", next);
    } catch (_) {}
    document.querySelectorAll("[data-set-lang]").forEach((btn) => {
      btn.setAttribute("aria-pressed", btn.dataset.setLang === next ? "true" : "false");
    });
    document.title =
      next === "zh"
        ? "循环何时成为算法？权重共享循环 Transformer 中的收敛选择"
        : "When Does Recurrence Become an Algorithm?";
    renderAllCharts();
  }

  document.querySelectorAll("[data-set-lang]").forEach((btn) => {
    btn.addEventListener("click", () => setLanguage(btn.dataset.setLang));
  });

  // =========================================================================
  // 2. Hero Interactive Recurrence & Computation Frontier Diagram (Native SVG)
  // =========================================================================
  const heroState = { regime: "s4_tmul05", t: 8, playing: false, timer: null };

  function renderHeroDiagram() {
    const svg = document.getElementById("hero-frontier-svg");
    if (!svg) return;
    svg.innerHTML = "";
    const hm = DATA.heatmaps[heroState.regime];
    const maxT = hm.T - 1;
    const tIdx = Math.min(heroState.t, maxT);
    const row = hm.matrix[tIdx];
    const front = hm.front[tIdx];

    const slider = document.getElementById("hero-loop-slider");
    if (slider) {
      slider.max = String(maxT);
      slider.value = String(tIdx);
    }
    const readout = document.getElementById("hero-loop-readout");
    if (readout) {
      readout.textContent = tr(`Step ${tIdx} · ${front}/32`, `第 ${tIdx} 步 · ${front}/32`);
    }

    const W = 540;
    const H = 318;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

    // Top architecture strip: Input e -> Shared Block F_theta (loop arrow) -> Intermediate readout
    // Input box
    svg.appendChild(
      el("rect", {
        x: 12, y: 20, width: 112, height: 64, rx: 10,
        fill: "#f7f5f0", stroke: "#cfc7b6", "stroke-width": 1.2,
      })
    );
    svg.appendChild(el("text", { x: 68, y: 45, "text-anchor": "middle", fill: "#646c77", "font-family": "var(--mono)", "font-size": 9.5 }, tr("INPUT SEQUENCE", "输入序列")));
    svg.appendChild(el("text", { x: 68, y: 66, "text-anchor": "middle", fill: "#14181f", "font-family": "var(--serif)", "font-size": 14.5, "font-style": "italic" }, "e = (g₁, …, g₃₂)"));

    // Arrow Input -> Shared Block
    svg.appendChild(el("line", { x1: 124, y1: 52, x2: 158, y2: 52, stroke: "#1d3557", "stroke-width": 1.6 }));
    svg.appendChild(el("polygon", { points: "158,48 166,52 158,56", fill: "#1d3557" }));

    // Shared weight-tied block F_theta
    svg.appendChild(
      el("rect", {
        x: 168, y: 14, width: 198, height: 76, rx: 12,
        fill: "#ebf0f6", stroke: "#1d3557", "stroke-width": 1.6,
      })
    );
    svg.appendChild(el("text", { x: 267, y: 37, "text-anchor": "middle", fill: "#1d3557", "font-family": "var(--mono)", "font-size": 9.5, "font-weight": 600 }, tr("WEIGHT-TIED BLOCK", "权重共享模块")));
    svg.appendChild(el("text", { x: 267, y: 59, "text-anchor": "middle", fill: "#14181f", "font-family": "var(--mono)", "font-size": 13, "font-weight": 600 }, "h⁽ᵗ⁾ = Fθ(h⁽ᵗ⁻¹⁾, e)"));
    svg.appendChild(el("text", { x: 267, y: 78, "text-anchor": "middle", fill: "#5a6b82", "font-family": "var(--mono)", "font-size": 9.2 }, tr(`Step ${tIdx} · ${hm.v.toFixed(2)} pos/loop`, `第 ${tIdx} 步 · ${hm.v.toFixed(2)} 位/步`)));

    // Recurrent feedback loop arc over F_theta
    svg.appendChild(
      el("path", {
        d: "M 332 14 C 332 -2, 202 -2, 202 14",
        fill: "none", stroke: "#c83e2b", "stroke-width": 1.6, "stroke-dasharray": "4 3",
      })
    );
    svg.appendChild(el("polygon", { points: "198,10 202,17 206,10", fill: "#c83e2b" }));

    // Arrow Shared Block -> Decode
    svg.appendChild(el("line", { x1: 366, y1: 52, x2: 400, y2: 52, stroke: "#1d3557", "stroke-width": 1.6 }));
    svg.appendChild(el("polygon", { points: "400,48 408,52 400,56", fill: "#1d3557" }));

    // Intermediate decode readout box
    svg.appendChild(
      el("rect", {
        x: 410, y: 20, width: 118, height: 64, rx: 10,
        fill: "#fcf0ee", stroke: "#ecc0b9", "stroke-width": 1.2,
      })
    );
    svg.appendChild(el("text", { x: 469, y: 44, "text-anchor": "middle", fill: "#c83e2b", "font-family": "var(--mono)", "font-size": 9.5, "font-weight": 600 }, tr("FRONTIER READOUT", "前沿读出")));
    svg.appendChild(el("text", { x: 469, y: 67, "text-anchor": "middle", fill: "#14181f", "font-family": "var(--serif)", "font-size": 18, "font-weight": 600 }, `${front} / 32`));

    // Section divider label
    svg.appendChild(
      el("text", { x: 18, y: 116, fill: "#646c77", "font-family": "var(--mono)", "font-size": 10, "font-weight": 600 },
        tr(`PER-POSITION ACCURACY AT STEP ${tIdx}  (${hm.label})`, `第 ${tIdx} 步各位置准确率（${hm.label}）`))
    );

    // Live 32-position strip at loop t
    const stripX = 18;
    const stripY = 126;
    const stripW = W - 36;
    const cellW = stripW / 32;
    const cellH = 26;

    row.forEach((acc, idx) => {
      svg.appendChild(
        el("rect", {
          x: (stripX + idx * cellW).toFixed(2),
          y: stripY,
          width: (cellW - 1.5).toFixed(2),
          height: cellH,
          rx: 2.5,
          fill: accColor(acc),
          stroke: idx < front ? "rgba(29,53,87,0.2)" : "rgba(207,199,182,0.5)",
          "stroke-width": 0.6,
        })
      );
    });

    // Moving crimson frontier indicator on the strip
    const fx = stripX + front * cellW;
    svg.appendChild(el("line", { x1: fx, y1: stripY - 5, x2: fx, y2: stripY + cellH + 6, stroke: "#c83e2b", "stroke-width": 2.4 }));
    svg.appendChild(el("circle", { cx: fx, cy: stripY - 5, r: 3.5, fill: "#c83e2b" }));

    // Mini full trajectory space-time preview underneath
    const mapX = 48;
    const mapY = 178;
    const mapW = W - 68;
    const mapH = 110;
    const cw = mapW / 32;
    const ch = mapH / hm.T;

    // Axes labels
    svg.appendChild(el("text", { x: 16, y: mapY + mapH / 2, fill: "#646c77", "font-family": "var(--mono)", "font-size": 9.5, transform: `rotate(-90 16 ${mapY + mapH / 2})`, "text-anchor": "middle" }, tr("loop t", "循环步 t")));
    svg.appendChild(el("text", { x: mapX + mapW / 2, y: H - 6, fill: "#646c77", "font-family": "var(--mono)", "font-size": 9.5, "text-anchor": "middle" }, tr("sequence position i  (1 → 32)", "序列位置 i (1 → 32)")));

    for (let r = 0; r < hm.T; r++) {
      for (let c = 0; c < 32; c++) {
        svg.appendChild(
          el("rect", {
            x: (mapX + c * cw).toFixed(2),
            y: (mapY + r * ch).toFixed(2),
            width: (cw + 0.35).toFixed(2),
            height: (ch + 0.35).toFixed(2),
            fill: accColor(hm.matrix[r][c]),
            opacity: r <= tIdx ? 1 : 0.32,
          })
        );
      }
    }

    // Current loop highlight band
    svg.appendChild(
      el("rect", {
        x: mapX,
        y: mapY + tIdx * ch,
        width: mapW,
        height: Math.max(ch, 3),
        fill: "none",
        stroke: "#c83e2b",
        "stroke-width": 1.4,
      })
    );

    // Exact frontier polyline
    const pts = hm.front
      .map((f, r) => `${(mapX + f * cw).toFixed(1)},${(mapY + (r + 0.5) * ch).toFixed(1)}`)
      .join(" ");
    svg.appendChild(
      el("polyline", {
        points: pts,
        fill: "none",
        stroke: "#c83e2b",
        "stroke-width": 2.0,
        "stroke-linecap": "round",
        "stroke-linejoin": "round",
      })
    );

    // Frame around mini heatmap
    svg.appendChild(el("rect", { x: mapX, y: mapY, width: mapW, height: mapH, fill: "none", stroke: "#cfc7b6", "stroke-width": 1 }));

    // Small tick labels
    [0, Math.floor(hm.T / 2), hm.T - 1].forEach((tick) => {
      svg.appendChild(el("text", { x: mapX - 6, y: mapY + (tick + 0.5) * ch + 3, "text-anchor": "end", fill: "#78808b", "font-family": "var(--mono)", "font-size": 9 }, String(tick)));
    });
    [1, 8, 16, 24, 32].forEach((pos) => {
      svg.appendChild(el("text", { x: mapX + (pos - 0.5) * cw, y: mapY + mapH + 12, "text-anchor": "middle", fill: "#78808b", "font-family": "var(--mono)", "font-size": 9 }, String(pos)));
    });
  }

  document.querySelectorAll("[data-hero-regime]").forEach((btn) => {
    btn.addEventListener("click", () => {
      heroState.regime = btn.dataset.heroRegime;
      const maxT = DATA.heatmaps[heroState.regime].T - 1;
      heroState.t = Math.min(heroState.t, maxT);
      document.querySelectorAll("[data-hero-regime]").forEach((b) => {
        b.setAttribute("aria-pressed", b === btn ? "true" : "false");
      });
      renderHeroDiagram();
    });
  });

  const heroSlider = document.getElementById("hero-loop-slider");
  if (heroSlider) {
    heroSlider.addEventListener("input", () => {
      heroState.t = Number(heroSlider.value);
      renderHeroDiagram();
    });
  }

  const playBtn = document.getElementById("hero-play-btn");
  if (playBtn) {
    playBtn.addEventListener("click", () => {
      heroState.playing = !heroState.playing;
      playBtn.setAttribute("aria-pressed", heroState.playing ? "true" : "false");
      playBtn.innerHTML = heroState.playing
        ? '<svg width="10" height="10" viewBox="0 0 10 10"><rect x="1.5" y="1" width="2.5" height="8" fill="currentColor"/><rect x="6" y="1" width="2.5" height="8" fill="currentColor"/></svg>'
        : '<svg width="10" height="10" viewBox="0 0 10 10"><path d="M2 1.2v7.6L8.8 5z" fill="currentColor"/></svg>';
      if (heroState.playing) {
        heroState.timer = setInterval(() => {
          const maxT = DATA.heatmaps[heroState.regime].T - 1;
          heroState.t = heroState.t >= maxT ? 0 : heroState.t + 1;
          renderHeroDiagram();
        }, 320);
      } else {
        clearInterval(heroState.timer);
      }
    });
  }

  // =========================================================================
  // 3. Frontier Heatmap Explorer (Compare 3 Regimes OR Inspect Single Model)
  // =========================================================================
  const frontierState = { mode: "compare" };

  function renderFrontierExplorer() {
    const svg = document.getElementById("frontier-explorer-svg");
    const inspector = document.getElementById("frontier-inspector");
    if (!svg) return;
    svg.innerHTML = "";

    const keys =
      frontierState.mode === "compare"
        ? ["s4_tmul2", "s4_prop", "s4_tmul05", "s4_log"]
        : [frontierState.mode];

    const isMulti = keys.length > 1;
    const W = 980;
    const H = isMulti ? 310 : 380;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

    const padL = 52;
    const padR = 20;
    const padT = 38;
    const padB = 46;
    const gap = 24;
    const panelW = (W - padL - padR - gap * (keys.length - 1)) / keys.length;
    const panelH = H - padT - padB;

    keys.forEach((key, pIdx) => {
      const hm = DATA.heatmaps[key];
      const ox = padL + pIdx * (panelW + gap);
      const oy = padT;
      const cw = panelW / hm.n;
      const ch = panelH / hm.T;

      // Panel title
      svg.appendChild(
        el("text", { x: ox, y: oy - 16, fill: "#14181f", "font-family": "var(--mono)", "font-size": 12.5, "font-weight": 650 }, hm.label)
      );
      svg.appendChild(
        el("text", { x: ox + panelW, y: oy - 16, "text-anchor": "end", fill: "#c83e2b", "font-family": "var(--mono)", "font-size": 11, "font-weight": 600 }, tr(`${hm.v.toFixed(2)} pos/loop`, `${hm.v.toFixed(2)} 位/步`))
      );

      // Cells
      for (let r = 0; r < hm.T; r++) {
        for (let c = 0; c < hm.n; c++) {
          const acc = hm.matrix[r][c];
          const rect = el("rect", {
            x: (ox + c * cw).toFixed(2),
            y: (oy + r * ch).toFixed(2),
            width: (cw + 0.3).toFixed(2),
            height: (ch + 0.3).toFixed(2),
            fill: accColor(acc),
            class: "hm-cell",
          });
          rect.addEventListener("mouseenter", () => {
            if (!inspector) return;
            const inside = c < hm.front[r];
            inspector.textContent = tr(
              `${hm.label} · loop t=${r}, pos i=${c + 1} · batch acc ${(acc * 100).toFixed(0)}% · frontier=${hm.front[r]} (${inside ? "solved prefix" : "ahead of frontier"})`,
              `${hm.label} · 第 t=${r} 步，位置 i=${c + 1} · 准确率 ${(acc * 100).toFixed(0)}% · 前沿=${hm.front[r]}（${inside ? "已解前缀内" : "前沿之外"}）`
            );
          });
          svg.appendChild(rect);
        }
      }

      // Frontier polyline
      const pts = hm.front
        .map((f, r) => `${(ox + f * cw).toFixed(1)},${(oy + (r + 0.5) * ch).toFixed(1)}`)
        .join(" ");
      svg.appendChild(
        el("polyline", {
          points: pts,
          fill: "none",
          stroke: "#c83e2b",
          "stroke-width": isMulti ? 2.2 : 2.8,
          "stroke-linecap": "round",
          "stroke-linejoin": "round",
          "pointer-events": "none",
        })
      );

      // Frame
      svg.appendChild(el("rect", { x: ox, y: oy, width: panelW, height: panelH, fill: "none", stroke: "#bfb6a4", "stroke-width": 1 }));

      // Y ticks
      const ySteps = [0, Math.round(hm.T / 3), Math.round((2 * hm.T) / 3), hm.T - 1];
      ySteps.forEach((tick) => {
        svg.appendChild(
          el("text", { x: ox - 6, y: oy + (tick + 0.5) * ch + 3.5, "text-anchor": "end", fill: "#78808b", "font-family": "var(--mono)", "font-size": 10 }, String(tick))
        );
      });

      // X ticks
      [1, 8, 16, 24, 32].forEach((pos) => {
        svg.appendChild(
          el("text", { x: ox + (pos - 0.5) * cw, y: oy + panelH + 15, "text-anchor": "middle", fill: "#78808b", "font-family": "var(--mono)", "font-size": 10 }, String(pos))
        );
      });

      svg.appendChild(
        el("text", { x: ox + panelW / 2, y: oy + panelH + 34, "text-anchor": "middle", fill: "#646c77", "font-family": "var(--sans)", "font-size": 11 },
          tr(`position (${hm.subEn.replace(/\s*\([^)]*\)/g, "")})`, `序列位置（${hm.subZh.replace(/\s*\([^)]*\)/g, "")}）`))
      );
    });

    // Shared Y axis label
    svg.appendChild(
      el("text", {
        x: 16,
        y: padT + panelH / 2,
        "text-anchor": "middle",
        fill: "#646c77",
        "font-family": "var(--sans)",
        "font-size": 11.5,
        transform: `rotate(-90 16 ${padT + panelH / 2})`,
      }, tr("recurrent loop t", "循环步数 t"))
    );
  }

  document.querySelectorAll("[data-frontier-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      frontierState.mode = btn.dataset.frontierMode;
      document.querySelectorAll("[data-frontier-mode]").forEach((b) => {
        b.setAttribute("aria-selected", b === btn ? "true" : "false");
      });
      renderFrontierExplorer();
    });
  });

  // =========================================================================
  // 4. Training-Budget Scaling Law Log-Log SVG (23 real S4 models)
  // =========================================================================
  function renderBudgetLaw() {
    const svg = document.getElementById("budget-law-svg");
    const inspector = document.getElementById("budget-inspector");
    if (!svg) return;
    svg.innerHTML = "";

    const B = DATA.budget;
    const W = 540;
    const H = 410;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

    const padL = 68;
    const padR = 26;
    const padT = 28;
    const padB = 58;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const minV = 0.36;
    const maxV = 5.0;
    const xMap = (d) => padL + ((Math.log(d) - Math.log(minV)) / (Math.log(maxV) - Math.log(minV))) * plotW;
    const yMap = (v) => padT + plotH - ((Math.log(v) - Math.log(minV)) / (Math.log(maxV) - Math.log(minV))) * plotH;

    // Background plot area
    svg.appendChild(el("rect", { x: padL, y: padT, width: plotW, height: plotH, fill: "#fdfcfa", stroke: "#dfd9cc", "stroke-width": 1 }));

    // Log gridlines & ticks
    const ticks = [0.5, 1, 2, 4];
    ticks.forEach((tk) => {
      const gx = xMap(tk);
      const gy = yMap(tk);
      svg.appendChild(el("line", { x1: gx, y1: padT, x2: gx, y2: padT + plotH, stroke: "#ece7dc", "stroke-width": 1 }));
      svg.appendChild(el("line", { x1: padL, y1: gy, x2: padL + plotW, y2: gy, stroke: "#ece7dc", "stroke-width": 1 }));
      svg.appendChild(el("text", { x: gx, y: padT + plotH + 18, "text-anchor": "middle", fill: "#646c77", "font-family": "var(--mono)", "font-size": 11 }, String(tk)));
      svg.appendChild(el("text", { x: padL - 10, y: gy + 4, "text-anchor": "end", fill: "#646c77", "font-family": "var(--mono)", "font-size": 11 }, String(tk)));
    });

    // Identity reference line v = d (dashed ochre)
    svg.appendChild(
      el("line", {
        x1: xMap(0.42),
        y1: yMap(0.42),
        x2: xMap(4.5),
        y2: yMap(4.5),
        stroke: "#c83e2b",
        "stroke-width": 1.6,
        "stroke-dasharray": "6 4",
      })
    );

    // Fitted power-law line v = intercept * d^exponent
    const d0 = 0.42;
    const d1 = 4.5;
    const v0 = B.intercept * Math.pow(d0, B.exponent);
    const v1 = B.intercept * Math.pow(d1, B.exponent);
    svg.appendChild(
      el("line", {
        x1: xMap(d0),
        y1: yMap(v0),
        x2: xMap(d1),
        y2: yMap(v1),
        stroke: "#1d3557",
        "stroke-width": 2.4,
      })
    );

    // Subtle jitter per identical demand value so overlapping seeds are all visible
    const counts = {};
    B.points.forEach((pt) => {
      const k = String(pt.d);
      counts[k] = (counts[k] || 0) + 1;
    });
    const seenIdx = {};

    B.points.forEach((pt) => {
      const k = String(pt.d);
      const idx = seenIdx[k] || 0;
      seenIdx[k] = idx + 1;
      const total = counts[k];
      const offsetPx = total > 1 ? (idx - (total - 1) / 2) * 5.2 : 0;
      const cx = xMap(pt.d) + offsetPx;
      const cy = yMap(pt.v);

      const dot = el("circle", {
        cx: cx.toFixed(1),
        cy: cy.toFixed(1),
        r: 5.5,
        fill: "#1d3557",
        "fill-opacity": 0.78,
        stroke: "#ffffff",
        "stroke-width": 1.4,
        class: "scatter-pt",
      });
      dot.addEventListener("mouseenter", () => {
        dot.setAttribute("r", "7.5");
        dot.setAttribute("fill", "#c83e2b");
        if (inspector) {
          inspector.textContent = tr(
            `${pt.schedule} · ${pt.d.toFixed(2)} pos/loop demanded → ${pt.v.toFixed(2)} pos/loop measured`,
            `${pt.schedule} · 每步需求 ${pt.d.toFixed(2)} 位 → 实测推进 ${pt.v.toFixed(2)} 位/步`
          );
        }
      });
      dot.addEventListener("mouseleave", () => {
        dot.setAttribute("r", "5.5");
        dot.setAttribute("fill", "#1d3557");
      });
      svg.appendChild(dot);
    });

    // Legend box inside plot (top-left)
    const legX = padL + 12;
    const legY = padT + 12;
    svg.appendChild(el("rect", { x: legX, y: legY, width: 248, height: 58, rx: 8, fill: "rgba(255,255,255,0.94)", stroke: "#dfd9cc", "stroke-width": 1 }));
    svg.appendChild(el("line", { x1: legX + 12, y1: legY + 20, x2: legX + 34, y2: legY + 20, stroke: "#1d3557", "stroke-width": 2.4 }));
    svg.appendChild(el("text", { x: legX + 42, y: legY + 24, fill: "#14181f", "font-family": "var(--sans)", "font-size": 11, "font-weight": 600 }, tr("Power-law fit (slope 0.98)", "幂律拟合（斜率 0.98）")));
    svg.appendChild(el("line", { x1: legX + 12, y1: legY + 42, x2: legX + 34, y2: legY + 42, stroke: "#c83e2b", "stroke-width": 1.6, "stroke-dasharray": "5 3" }));
    svg.appendChild(el("text", { x: legX + 42, y: legY + 46, fill: "#646c77", "font-family": "var(--sans)", "font-size": 11 }, tr("One-to-one budget parity", "1:1 预算一致参考线")));

    // Axes titles
    svg.appendChild(
      el("text", { x: padL + plotW / 2, y: H - 14, "text-anchor": "middle", fill: "#3e4550", "font-family": "var(--sans)", "font-size": 12, "font-weight": 500 },
        tr("nominal training demand  d = n / T  (log scale)", "名义训练需求 d = n / T（对数坐标）"))
    );
    svg.appendChild(
      el("text", { x: 18, y: padT + plotH / 2, "text-anchor": "middle", fill: "#3e4550", "font-family": "var(--sans)", "font-size": 12, "font-weight": 500, transform: `rotate(-90 18 ${padT + plotH / 2})` },
        tr("measured frontier speed  v  (pos / loop)", "实测前沿推进速度 v（位置/步）"))
    );
  }

  // =========================================================================
  // 5. Causal Cone State-Replacement Maps (Native SVG)
  // =========================================================================
  const coneState = { pair: "primary" };

  function renderConePanel(svg, cone, inspector) {
    svg.innerHTML = "";
    const W = 450;
    const H = 290;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

    const padL = 50;
    const padR = 16;
    const padT = 14;
    const padB = 44;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const rows = cone.t_grid.length;
    const cols = cone.i_grid.length;
    const cw = plotW / cols;
    const ch = plotH / rows;

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const val = cone.matrix[r][c];
        const cell = el("rect", {
          x: (padL + c * cw + 1).toFixed(1),
          y: (padT + r * ch + 1).toFixed(1),
          width: (cw - 2).toFixed(1),
          height: (ch - 2).toFixed(1),
          rx: 3,
          fill: dmgColor(val, cone.max),
          class: "cone-cell",
        });
        cell.addEventListener("mouseenter", () => {
          if (!inspector) return;
          inspector.textContent = tr(
            `${cone.label} · patched (t=${cone.t_grid[r]}, i=${cone.i_grid[c]}) → total downstream damage = ${val.toFixed(2)} positions`,
            `${cone.label} · 干预状态 (t=${cone.t_grid[r]}, i=${cone.i_grid[c]}) → 下游累积损伤 = ${val.toFixed(2)} 个位置`
          );
        });
        svg.appendChild(cell);

        if (val >= cone.max * 0.22) {
          svg.appendChild(
            el("text", {
              x: (padL + (c + 0.5) * cw).toFixed(1),
              y: (padT + (r + 0.5) * ch + 3.5).toFixed(1),
              "text-anchor": "middle",
              fill: val > cone.max * 0.5 ? "#ffffff" : "#4a1b14",
              "font-family": "var(--mono)",
              "font-size": 9.5,
              "font-weight": 600,
              "pointer-events": "none",
            }, val.toFixed(1))
          );
        }
      }
    }

    // Y ticks (loop t)
    cone.t_grid.forEach((t, r) => {
      svg.appendChild(
        el("text", { x: padL - 8, y: padT + (r + 0.5) * ch + 3.5, "text-anchor": "end", fill: "#646c77", "font-family": "var(--mono)", "font-size": 10 }, `t=${t}`)
      );
    });

    // X ticks (position i)
    cone.i_grid.forEach((pos, c) => {
      svg.appendChild(
        el("text", { x: padL + (c + 0.5) * cw, y: padT + plotH + 16, "text-anchor": "middle", fill: "#646c77", "font-family": "var(--mono)", "font-size": 10 }, String(pos))
      );
    });

    svg.appendChild(
      el("text", { x: padL + plotW / 2, y: H - 6, "text-anchor": "middle", fill: "#646c77", "font-family": "var(--sans)", "font-size": 11 }, tr("patched position i", "干预位置 i"))
    );
    svg.appendChild(
      el("text", { x: 14, y: padT + plotH / 2, "text-anchor": "middle", fill: "#646c77", "font-family": "var(--sans)", "font-size": 11, transform: `rotate(-90 14 ${padT + plotH / 2})` }, tr("patched loop t", "干预循环步 t"))
    );
  }

  function renderCausalCones() {
    const leftSvg = document.getElementById("cone-svg-left");
    const rightSvg = document.getElementById("cone-svg-right");
    const leftTitle = document.getElementById("cone-title-left");
    const rightTitle = document.getElementById("cone-title-right");
    const leftSpeed = document.getElementById("cone-speed-left");
    const rightSpeed = document.getElementById("cone-speed-right");
    const inspector = document.getElementById("cone-inspector");
    if (!leftSvg || !rightSvg) return;

    const [kL, kR] = coneState.pair === "primary" ? ["s4_tmul05", "a5_prop"] : ["s4_log", "s5_of"];
    const cL = DATA.cones[kL];
    const cR = DATA.cones[kR];

    if (leftTitle) leftTitle.textContent = cL.label;
    if (rightTitle) rightTitle.textContent = cR.label;
    if (leftSpeed) leftSpeed.textContent = tr(`${cL.v.toFixed(2)} pos/loop`, `${cL.v.toFixed(2)} 位/步`);
    if (rightSpeed) rightSpeed.textContent = tr(`${cR.v.toFixed(2)} pos/loop`, `${cR.v.toFixed(2)} 位/步`);

    renderConePanel(leftSvg, cL, inspector);
    renderConePanel(rightSvg, cR, inspector);
  }

  document.querySelectorAll("[data-cone-pair]").forEach((btn) => {
    btn.addEventListener("click", () => {
      coneState.pair = btn.dataset.conePair;
      document.querySelectorAll("[data-cone-pair]").forEach((b) => {
        b.setAttribute("aria-selected", b === btn ? "true" : "false");
      });
      renderCausalCones();
    });
  });

  // =========================================================================
  // 6. Test-Time Overthinking & Frontier-Speed Halting Explorer (Native SVG)
  // =========================================================================
  const haltState = { tab: "overthink", seqLen: "n32", haltLen: 64 };

  function renderHaltingViz() {
    const svg = document.getElementById("halting-svg");
    const inspector = document.getElementById("halting-inspector");
    const seqGroup = document.getElementById("overthink-len-controls");
    const haltGroup = document.getElementById("halting-len-controls");
    if (!svg) return;
    svg.innerHTML = "";

    if (seqGroup) seqGroup.style.display = haltState.tab === "overthink" ? "inline-flex" : "none";
    if (haltGroup) haltGroup.style.display = haltState.tab === "rule" ? "inline-flex" : "none";

    const W = 940;
    const H = 370;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

    if (haltState.tab === "overthink") {
      const padL = 66;
      const padR = 175;
      const padT = 26;
      const padB = 54;
      const plotW = W - padL - padR;
      const plotH = H - padT - padB;

      const Ts = DATA.rescue.Ts; // [4, 8, 12, 16, 24, 32, 48]
      const xMap = (t) => padL + ((t - 2) / 48) * plotW;
      const yMap = (acc) => padT + plotH - acc * plotH;

      svg.appendChild(el("rect", { x: padL, y: padT, width: plotW, height: plotH, fill: "#fdfcfa", stroke: "#dfd9cc", "stroke-width": 1 }));

      // Horizontal gridlines
      [0, 0.25, 0.5, 0.75, 1.0].forEach((a) => {
        const y = yMap(a);
        svg.appendChild(el("line", { x1: padL, y1: y, x2: padL + plotW, y2: y, stroke: "#ece7dc", "stroke-width": 1 }));
        svg.appendChild(el("text", { x: padL - 10, y: y + 4, "text-anchor": "end", fill: "#646c77", "font-family": "var(--mono)", "font-size": 10.5 }, `${Math.round(a * 100)}%`));
      });

      // Vertical gridlines
      Ts.forEach((t) => {
        const x = xMap(t);
        svg.appendChild(el("line", { x1: x, y1: padT, x2: x, y2: padT + plotH, stroke: "#f1ede4", "stroke-width": 1 }));
        svg.appendChild(el("text", { x, y: padT + plotH + 18, "text-anchor": "middle", fill: "#646c77", "font-family": "var(--mono)", "font-size": 10.5 }, `T=${t}`));
      });

      const entries = Object.entries(DATA.rescue.models);
      entries.forEach(([key, model], mIdx) => {
        const vals = model[haltState.seqLen];
        if (!vals) return;
        const pts = Ts.map((t, i) => `${xMap(t).toFixed(1)},${yMap(vals[i]).toFixed(1)}`).join(" ");
        svg.appendChild(
          el("polyline", {
            points: pts,
            fill: "none",
            stroke: model.color,
            "stroke-width": 2.4,
            "stroke-linecap": "round",
            "stroke-linejoin": "round",
          })
        );

        // Peak marker
        const maxVal = Math.max(...vals);
        const peakIdx = vals.indexOf(maxVal);

        Ts.forEach((t, i) => {
          const val = vals[i];
          const isPeak = i === peakIdx;
          const dot = el("circle", {
            cx: xMap(t).toFixed(1),
            cy: yMap(val).toFixed(1),
            r: isPeak ? 5.2 : 3.8,
            fill: isPeak ? model.color : "#ffffff",
            stroke: model.color,
            "stroke-width": 2,
            class: "scatter-pt",
          });
          dot.addEventListener("mouseenter", () => {
            if (!inspector) return;
            const nNum = haltState.seqLen.slice(1);
            inspector.textContent = tr(
              `${model.label} (n=${nNum}) · T=${t} loops → ${(val * 100).toFixed(1)}% accuracy${isPeak ? " (peak before overthinking)" : ""}`,
              `${model.label} (n=${nNum}) · 测试循环 T=${t} → 准确率 ${(val * 100).toFixed(1)}%${isPeak ? "（过思考前峰值）" : ""}`
            );
          });
          svg.appendChild(dot);
        });

        // Right-hand clean legend
        const ly = padT + 22 + mIdx * 34;
        const lx = padL + plotW + 18;
        svg.appendChild(el("line", { x1: lx, y1: ly, x2: lx + 18, y2: ly, stroke: model.color, "stroke-width": 2.5 }));
        svg.appendChild(el("circle", { cx: lx + 9, cy: ly, r: 3.5, fill: model.color }));
        svg.appendChild(el("text", { x: lx + 26, y: ly + 4, fill: "#14181f", "font-family": "var(--mono)", "font-size": 11, "font-weight": 600 }, model.label));
        svg.appendChild(el("text", { x: lx + 26, y: ly + 17, fill: "#78808b", "font-family": "var(--mono)", "font-size": 9.5 }, `peak ${(maxVal * 100).toFixed(1)}% @ T=${Ts[peakIdx]}`));
      });

      // Axis labels
      svg.appendChild(
        el("text", { x: padL + plotW / 2, y: H - 10, "text-anchor": "middle", fill: "#3e4550", "font-family": "var(--sans)", "font-size": 12, "font-weight": 500 },
          tr("test-time recurrent loops T", "测试时循环步数 T"))
      );
      svg.appendChild(
        el("text", { x: 18, y: padT + plotH / 2, "text-anchor": "middle", fill: "#3e4550", "font-family": "var(--sans)", "font-size": 12, "font-weight": 500, transform: `rotate(-90 18 ${padT + plotH / 2})` },
          tr("per-token accuracy", "逐位置准确率"))
      );
    } else {
      // Tab 2: Frontier-Speed Halting Rule grouped bar comparison at n = 48 / 64 / 96
      const rows = DATA.halting.filter((r) => r.n === haltState.haltLen);
      const padL = 66;
      const padR = 24;
      const padT = 34;
      const padB = 64;
      const plotW = W - padL - padR;
      const plotH = H - padT - padB;

      const yMap = (acc) => padT + plotH - acc * plotH;
      svg.appendChild(el("rect", { x: padL, y: padT, width: plotW, height: plotH, fill: "#fdfcfa", stroke: "#dfd9cc", "stroke-width": 1 }));

      [0, 0.25, 0.5, 0.75, 1.0].forEach((a) => {
        const y = yMap(a);
        svg.appendChild(el("line", { x1: padL, y1: y, x2: padL + plotW, y2: y, stroke: "#ece7dc", "stroke-width": 1 }));
        svg.appendChild(el("text", { x: padL - 10, y: y + 4, "text-anchor": "end", fill: "#646c77", "font-family": "var(--mono)", "font-size": 10.5 }, `${Math.round(a * 100)}%`));
      });

      const groupW = plotW / rows.length;
      const barW = Math.min(28, (groupW - 28) / 3);
      const series = [
        { key: "fixed", labelEn: "Stored schedule", labelZh: "默认训练预算", color: "#9aa3ae" },
        { key: "rule", labelEn: "Frontier stopping rule", labelZh: "前沿停机规则", color: "#1d3557" },
        { key: "oracle", labelEn: "Oracle sweep", labelZh: "最优搜索上界", color: "#236f63" },
      ];

      rows.forEach((item, gIdx) => {
        const gx = padL + gIdx * groupW + (groupW - barW * 3 - 8) / 2;
        series.forEach((s, sIdx) => {
          const d = item[s.key];
          const bh = d.ptok * plotH;
          const bx = gx + sIdx * (barW + 4);
          const by = yMap(d.ptok);
          const rect = el("rect", {
            x: bx.toFixed(1),
            y: by.toFixed(1),
            width: barW.toFixed(1),
            height: bh.toFixed(1),
            rx: 3,
            fill: s.color,
            class: "hm-cell",
          });
          rect.addEventListener("mouseenter", () => {
            if (!inspector) return;
            inspector.textContent = tr(
              `${item.model} (n=${item.n}, v̂=${item.v_hat}) · ${s.labelEn}: ${(d.ptok * 100).toFixed(1)}% at T=${d.T} loops`,
              `${item.model} (n=${item.n}, v̂=${item.v_hat}) · ${s.labelZh}：准确率 ${(d.ptok * 100).toFixed(1)}%（T=${d.T} 步）`
            );
          });
          svg.appendChild(rect);

          // Loop count tag above bar
          svg.appendChild(
            el("text", {
              x: (bx + barW / 2).toFixed(1),
              y: (by - 5).toFixed(1),
              "text-anchor": "middle",
              fill: sIdx === 1 ? "#1d3557" : "#646c77",
              "font-family": "var(--mono)",
              "font-size": 9,
              "font-weight": sIdx === 1 ? 650 : 500,
            }, `T${d.T}`)
          );
        });

        svg.appendChild(
          el("text", {
            x: (padL + (gIdx + 0.5) * groupW).toFixed(1),
            y: padT + plotH + 20,
            "text-anchor": "middle",
            fill: "#14181f",
            "font-family": "var(--mono)",
            "font-size": 10.5,
            "font-weight": 600,
          }, item.model)
        );
        svg.appendChild(
          el("text", {
            x: (padL + (gIdx + 0.5) * groupW).toFixed(1),
            y: padT + plotH + 35,
            "text-anchor": "middle",
            fill: "#78808b",
            "font-family": "var(--mono)",
            "font-size": 9.5,
          }, tr(`${item.v_hat.toFixed(2)} pos/loop`, `${item.v_hat.toFixed(2)} 位/步`))
        );
      });

      // Top inline legend
      let lx = padL;
      series.forEach((s) => {
        svg.appendChild(el("rect", { x: lx, y: 10, width: 11, height: 11, rx: 2.5, fill: s.color }));
        const lbl = tr(s.labelEn, s.labelZh);
        svg.appendChild(el("text", { x: lx + 16, y: 19, fill: "#3e4550", "font-family": "var(--sans)", "font-size": 11 }, lbl));
        lx += lbl.length * 7.2 + 44;
      });

      svg.appendChild(
        el("text", { x: 18, y: padT + plotH / 2, "text-anchor": "middle", fill: "#3e4550", "font-family": "var(--sans)", "font-size": 12, "font-weight": 500, transform: `rotate(-90 18 ${padT + plotH / 2})` },
          tr("per-token accuracy", "逐位置准确率"))
      );
    }
  }

  document.querySelectorAll("[data-halt-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      haltState.tab = btn.dataset.haltTab;
      document.querySelectorAll("[data-halt-tab]").forEach((b) => {
        b.setAttribute("aria-selected", b === btn ? "true" : "false");
      });
      renderHaltingViz();
    });
  });

  document.querySelectorAll("[data-overthink-len]").forEach((btn) => {
    btn.addEventListener("click", () => {
      haltState.seqLen = btn.dataset.overthinkLen;
      document.querySelectorAll("[data-overthink-len]").forEach((b) => {
        b.setAttribute("aria-pressed", b === btn ? "true" : "false");
      });
      renderHaltingViz();
    });
  });

  document.querySelectorAll("[data-halt-len]").forEach((btn) => {
    btn.addEventListener("click", () => {
      haltState.haltLen = Number(btn.dataset.haltLen);
      document.querySelectorAll("[data-halt-len]").forEach((b) => {
        b.setAttribute("aria-pressed", b === btn ? "true" : "false");
      });
      renderHaltingViz();
    });
  });

  // =========================================================================
  // 7. Copy BibTeX
  // =========================================================================
  const copyBtn = document.getElementById("copy-bibtex-btn");
  if (copyBtn) {
    copyBtn.addEventListener("click", async () => {
      const pre = document.getElementById("bibtex-code");
      if (!pre) return;
      try {
        await navigator.clipboard.writeText(pre.textContent.trim());
        const prev = copyBtn.innerHTML;
        copyBtn.textContent = tr("Copied", "已复制");
        setTimeout(() => {
          copyBtn.innerHTML = prev;
        }, 1600);
      } catch (_) {}
    });
  }

  function renderAllCharts() {
    renderHeroDiagram();
    renderFrontierExplorer();
    renderBudgetLaw();
    renderCausalCones();
    renderHaltingViz();
  }

  // Initial language detection
  const urlLang = new URLSearchParams(location.search).get("lang");
  let saved = null;
  try {
    saved = localStorage.getItem("rc_lang");
  } catch (_) {}
  if (urlLang === "zh" || urlLang === "en") {
    setLanguage(urlLang);
  } else if (saved === "zh" || saved === "en") {
    setLanguage(saved);
  } else {
    setLanguage("en");
  }
})();
