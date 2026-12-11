// Управление презентацией: масштаб сцены, мягкое листание, параллакс фото, витрина 17 графиков.
(() => {
  const stage = document.getElementById("stage");
  const slides = [...document.querySelectorAll(".slide")];
  const pager = document.getElementById("pager");
  const modal = document.getElementById("cmodal");
  let cur = -1, lock = false;

  // Масштаб 1920×1080 под любое окно
  const fit = () => { stage.style.transform = `translate(-50%, -50%) scale(${Math.min(innerWidth / 1920, innerHeight / 1080)})`; };
  addEventListener("resize", fit); fit();

  // Шум внутри каждого слайда
  slides.forEach(sl => { const g = document.createElement("div"); g.className = "sgrain"; sl.prepend(g); });

  // Ярлыки «→ слайд N» на слайде задач
  document.querySelectorAll("[data-go]").forEach(el => el.addEventListener("click", e => { e.stopPropagation(); go(+el.dataset.go - 1); }));

  // Фото, которых ещё нет, показываем заглушкой с подписью
  document.querySelectorAll(".photo img").forEach(img => {
    const mark = () => img.closest(".photo").classList.add("empty");
    if (img.complete && !img.naturalWidth) mark();
    img.addEventListener("error", mark);
  });

  slides.forEach((_, i) => {
    const d = document.createElement("span");
    d.addEventListener("click", e => { e.stopPropagation(); go(i); });
    pager.appendChild(d);
  });

  function go(i) {
    i = Math.max(0, Math.min(slides.length - 1, i));
    if (i === cur || lock) return;
    lock = true; setTimeout(() => (lock = false), 450);
    const prev = slides[cur];
    if (prev) {
      prev.classList.add("is-leaving");
      prev.classList.remove("is-active");
      setTimeout(() => prev.classList.remove("is-leaving"), 900);
    }
    cur = i;
    const next = slides[cur];
    next.classList.remove("is-leaving");
    void next.offsetWidth;
    next.classList.add("is-active");
    countUp(next);
    document.body.classList.toggle("dark", next.classList.contains("s-end"));
    if (window.__resetPos && next.classList.contains("s-case")) window.__resetPos();
    [...pager.children].forEach((d, k) => d.classList.toggle("on", k === cur));
    history.replaceState(null, "", "#" + (cur + 1));
  }

  // ===== Полный реестр всех 17 извлечённых графиков для полноэкранного просмотра =====
  const allCharts = [
    { src: "../../research/test/neural/charts/exp1_01_training_dynamics.png", code: "Рис. 1.1", cap: "Эксперимент 1: train loss (май–август), сентябрьские Hit@3 и MRR@3 по 25 эпохам" },
    { src: "../../research/test/neural/charts/exp1_02_metrics_coverage.png", code: "Рис. 1.2", cap: "Эксперимент 1: сравнение Hit@1, Hit@3 и охвата каталога @3 на октябре (n = 386)" },
    { src: "../../research/test/neural/charts/exp1_03_bootstrap_ci.png", code: "Рис. 1.3", cap: "Эксперимент 1: парные 95% бутстрэп-интервалы ΔHit@3 относительно Popularity (3 000 выборок)" },
    { src: "../../research/test/neural/charts/exp1_04_tsne_embeddings.png", code: "Рис. 1.4", cap: "Эксперимент 1: проекции t-SNE исходных текстовых и обученных кандидатных представлений" },
    { src: "../../research/test/neural/charts/exp1_05_segments_catalog.png", code: "Рис. 1.5", cap: "Эксперимент 1: сегменты по размеру корзины и сравнение исторического / полного каталога" },
    { src: "../../research/test/neural/charts/exp1_06_attention_cases.png", code: "Рис. 1.6", cap: "Эксперимент 1: веса Set-Attention и примеры рекомендаций в синтетических корзинах" },
    { src: "../../research/test/neural/charts/exp2_01_curves_bge_m3.png", code: "Рис. 2.1", cap: "Эксперимент 2 (BGE-M3, d=256, с ID): обучение на двух срезах (август, сентябрь) и трёх seed" },
    { src: "../../research/test/neural/charts/exp2_02_curves_e5_base.png", code: "Рис. 2.2", cap: "Эксперимент 2 (E5-base, d=256, с ID): обучение на двух срезах и трёх seed" },
    { src: "../../research/test/neural/charts/exp2_03_curves_e5_small.png", code: "Рис. 2.3", cap: "Эксперимент 2 (E5-small, d=128, с ID): обучение на двух срезах и трёх seed" },
    { src: "../../research/test/neural/charts/exp2_04_curves_rosberta.png", code: "Рис. 2.4", cap: "Эксперимент 2 (RoSBERTa, d=128, с ID): обучение на двух срезах и трёх seed" },
    { src: "../../research/test/neural/charts/exp2_05_curves_rubert_tiny2.png", code: "Рис. 2.5", cap: "Эксперимент 2 (ruBERT-tiny2, CLS, d=128, без ID): обучение на двух срезах и трёх seed" },
    { src: "../../research/test/neural/charts/exp2_06_all_methods_metrics.png", code: "Рис. 2.6", cap: "Эксперимент 2: итоговые Hit@1, Hit@3 и охват каталога @3 всех 13 методов на октябре (n = 386)" },
    { src: "../../research/test/neural/charts/exp2_07_bootstrap_ci.png", code: "Рис. 2.7", cap: "Эксперимент 2: парные 95% бутстрэп-интервалы ΔHit@3 относительно Popularity" },
    { src: "../../research/test/neural/charts/exp2_08_known_vs_cold.png", code: "Рис. 2.8", cap: "Эксперимент 2: известные цели (n = 340) против новых целей холодного старта (n = 46)" },
    { src: "../../research/test/neural/charts/exp2_09_tsne_rosberta.png", code: "Рис. 2.9", cap: "Эксперимент 2: t-SNE исходных и обученных эмбеддингов RoSBERTa (seed = 35)" },
    { src: "../../research/test/neural/charts/exp2_10_attention_hit_miss.png", code: "Рис. 2.10", cap: "Эксперимент 2: веса attention RoSBERTa на 3 успешных (HIT) и 3 ошибочных (MISS) случаях" },
    { src: "../../research/test/neural/charts/exp2_11_segments_frequency.png", code: "Рис. 2.11", cap: "Эксперимент 2: Hit@3 по размеру корзины, частоте цели в обучении и новому контексту" }
  ];

  let mIdx = 0;
  const cmImg = document.getElementById("cm-img");
  const cmCode = document.getElementById("cm-code");
  const cmTitle = document.getElementById("cm-title");
  const cmIdx = document.getElementById("cm-idx");
  const cmBody = document.getElementById("cm-body");

  function isModalOpen() {
    return modal && modal.classList.contains("open");
  }

  function renderModal(idx) {
    mIdx = (idx + allCharts.length) % allCharts.length;
    const item = allCharts[mIdx];
    cmImg.src = item.src;
    cmImg.alt = item.cap;
    cmCode.textContent = item.code;
    cmTitle.textContent = item.cap;
    cmIdx.textContent = `${mIdx + 1} / ${allCharts.length}`;
    if (cmBody) cmBody.scrollTop = 0;
  }

  function openModalBySrc(src) {
    if (!modal) return;
    const found = allCharts.findIndex(c => c.src === src);
    renderModal(found >= 0 ? found : 0);
    modal.classList.add("open");
    modal.setAttribute("aria-hidden", "false");
  }

  function closeModal() {
    if (!modal) return;
    modal.classList.remove("open");
    modal.setAttribute("aria-hidden", "true");
  }

  if (modal) {
    modal.addEventListener("click", e => {
      e.stopPropagation();
      if (e.target === modal) closeModal();
    });
    document.getElementById("cm-close").addEventListener("click", e => { e.stopPropagation(); closeModal(); });
    document.getElementById("cm-prev").addEventListener("click", e => { e.stopPropagation(); renderModal(mIdx - 1); });
    document.getElementById("cm-next").addEventListener("click", e => { e.stopPropagation(); renderModal(mIdx + 1); });
  }

  // ===== Интерактивные витрины графиков (.cshow) =====
  document.querySelectorAll(".cshow").forEach(box => {
    box.addEventListener("click", e => e.stopPropagation());
    const img = box.querySelector(".cstage img");
    const cstage = box.querySelector(".cstage");
    const codeEl = box.querySelector(".fig-tag");
    const capEl = box.querySelector(".ccap p");
    const tabs = [...box.querySelectorAll(".ctabs button[data-src]")];

    tabs.forEach(btn => {
      btn.addEventListener("click", e => {
        e.stopPropagation();
        tabs.forEach(b => b.classList.toggle("on", b === btn));
        img.style.opacity = "0.2";
        setTimeout(() => {
          img.src = btn.dataset.src;
          codeEl.textContent = btn.dataset.code;
          capEl.textContent = btn.dataset.cap;
          cstage.classList.toggle("is-tall", btn.dataset.tall === "1");
          cstage.scrollTop = 0;
          img.style.opacity = "1";
        }, 120);
      });
    });

    const galleryBtn = box.querySelector("[data-gallery]");
    if (galleryBtn) {
      galleryBtn.addEventListener("click", e => {
        e.stopPropagation();
        openModalBySrc(allCharts[0].src);
      });
    }

    const openCurrent = e => {
      e.stopPropagation();
      const active = box.querySelector(".ctabs button.on[data-src]");
      openModalBySrc(active ? active.dataset.src : img.getAttribute("src"));
    };
    cstage.addEventListener("click", openCurrent);
    const zoomBtn = box.querySelector(".zoom-btn");
    if (zoomBtn) zoomBtn.addEventListener("click", openCurrent);
  });

  addEventListener("keydown", e => {
    if (isModalOpen()) {
      if (e.key === "Escape") { e.preventDefault(); closeModal(); }
      if (["ArrowRight", "ArrowDown"].includes(e.key)) { e.preventDefault(); renderModal(mIdx + 1); }
      if (["ArrowLeft", "ArrowUp"].includes(e.key)) { e.preventDefault(); renderModal(mIdx - 1); }
      return;
    }
    if (["ArrowRight", "ArrowDown", "PageDown", " ", "Enter"].includes(e.key)) { e.preventDefault(); go(cur + 1); }
    if (["ArrowLeft", "ArrowUp", "PageUp", "Backspace"].includes(e.key)) { e.preventDefault(); go(cur - 1); }
    if (e.key === "Home") go(0);
    if (e.key === "End") go(slides.length - 1);
    if (["f", "F", "а", "А"].includes(e.key)) {
      document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
    }
  });
  addEventListener("click", e => {
    if (isModalOpen() || e.target.closest("a,button,input,select")) return;
    go(e.clientX > innerWidth * 0.3 ? cur + 1 : cur - 1);
  });

  // Параллакс: фото чуть-чуть плывут за курсором
  let mx = 0, my = 0, tx = 0, ty = 0, raf = 0;
  addEventListener("mousemove", e => {
    mx = e.clientX / innerWidth - .5; my = e.clientY / innerHeight - .5;
    if (!raf) raf = requestAnimationFrame(tick);
  });
  function tick() {
    tx += (mx - tx) * .06; ty += (my - ty) * .06;
    if (slides[cur]) {
      slides[cur].querySelectorAll(".photo").forEach(p => {
        const d = +p.dataset.depth || 1;
        p.firstElementChild.style.transform = `translate3d(${(-tx * d * 14).toFixed(2)}px, ${(-ty * d * 10).toFixed(2)}px, 0)`;
      });
    }
    raf = Math.abs(mx - tx) + Math.abs(my - ty) > .001 ? requestAnimationFrame(tick) : 0;
  }

  // ===== Живые числа: считают от 0 при входе на слайд =====
  const isStatic = location.search.includes("static");
  if (isStatic) {
    const st = document.createElement("style");
    st.textContent = "*, *::before, *::after { transition-duration: 0s !important; transition-delay: 0s !important; animation-duration: 0s !important; animation-delay: 0s !important; }";
    document.head.appendChild(st);
  }
  const fmtInt = n => Math.round(n).toLocaleString("ru-RU").replace(/\u00a0/g, "\u2009");
  function countUp(slide) {
    slide.querySelectorAll("[data-count]").forEach(el => {
      const to = +el.dataset.count, dec = +(el.dataset.decimals || 0), suf = el.dataset.suffix || "";
      const formatVal = v => dec > 0 ? v.toFixed(dec).replace(".", ",") : fmtInt(v);
      if (el.__raf) cancelAnimationFrame(el.__raf);
      if (isStatic) { el.textContent = formatVal(to) + suf; return; }
      let t0 = null;
      const dur = 1400;
      const step = now => {
        if (t0 === null) t0 = now + 350;
        const k = Math.min(1, Math.max(0, (now - t0) / dur)), e = 1 - Math.pow(1 - k, 4);
        el.textContent = formatVal(to * e) + suf;
        if (k < 1) el.__raf = requestAnimationFrame(step);
      };
      el.textContent = formatVal(0) + suf;
      el.__raf = requestAnimationFrame(step);
    });
  }

  // ===== Наклон карточек за курсором =====
  document.querySelectorAll(".tilt").forEach(c => {
    c.addEventListener("mousemove", e => {
      const r = c.getBoundingClientRect(), x = (e.clientX - r.left) / r.width - .5, y = (e.clientY - r.top) / r.height - .5;
      c.style.transform = `rotateX(${(-y * 8).toFixed(2)}deg) rotateY(${(x * 10).toFixed(2)}deg) translateZ(10px)`;
    });
    c.addEventListener("mouseleave", () => { c.style.transform = ""; });
  });

  // ===== Касса (слайд 8): кнопка «Предложить» добавляет товар в чек =====
  const pos = document.querySelector(".s-case .pos");
  if (pos) {
    const yes = pos.querySelector(".yes"), no = pos.querySelector(".no"), count = pos.querySelector(".bar-top .mono");
    const lab = pos.querySelector(".sugg .label");
    const reset = () => { pos.classList.remove("added", "skipped"); yes.textContent = "Предложить"; count.textContent = "1 позиция"; lab.textContent = "С этим букетом часто берут"; };
    yes.addEventListener("click", e => {
      e.stopPropagation();
      if (pos.classList.contains("added")) return reset();
      pos.classList.add("added"); yes.textContent = "Добавлено ✓"; count.textContent = "2 позиции"; lab.textContent = "Добавлено в чек · допродажа";
    });
    no.addEventListener("click", e => { e.stopPropagation(); pos.classList.toggle("skipped"); });
    pos.addEventListener("click", e => e.stopPropagation());
    window.__resetPos = reset;
  }

  addEventListener("hashchange", () => { const n = parseInt(location.hash.slice(1)) - 1; if (n >= 0) go(n); });
  const start = parseInt(location.hash.slice(1)) - 1;
  go(Number.isFinite(start) && start >= 0 ? start : 0);
})();
