/* ==========================================================================
   filters.js · /jobs 客户端筛选 (multiselect dropdown + 文本搜索)
   - 顶部全局搜索框 → 模糊匹配 data-search
   - 每个维度一个 dropdown, 多选 + 内部搜索过滤选项
   - URL hash 持久化筛选条件
   - 点击外面关闭打开的 dropdown
   ========================================================================== */
(function () {
    const bar    = document.querySelector('.filter-bar');
    const table  = document.querySelector('table.jobs');
    const empty  = document.querySelector('.filter-empty');
    if (!bar || !table) return;

    const searchInput = bar.querySelector('.filter-search input');
    const dropdowns   = Array.from(bar.querySelectorAll('.filter-dd'));
    const allOptions  = Array.from(bar.querySelectorAll('.filter-dd-option'));
    const clearBtn    = bar.querySelector('.filter-clear');
    const countNode   = bar.querySelector('.filter-meta .count');
    const tbody       = table.tBodies[0];
    const rows        = Array.from(tbody.rows);

    // ----- URL hash hydration -----
    const initState = (() => {
        const s = { q: '', f: {} };
        if (!location.hash) return s;
        try {
            const params = new URLSearchParams(location.hash.slice(1));
            s.q = params.get('q') || '';
            for (const [k, v] of params) {
                if (k === 'q' || !v) continue;
                s.f[k] = new Set(v.split(','));
            }
        } catch (e) { /* ignore */ }
        return s;
    })();
    if (initState.q) searchInput.value = initState.q;
    allOptions.forEach(o => {
        const k = o.dataset.filterKey;
        const v = o.dataset.filterValue;
        if (initState.f[k] && initState.f[k].has(v)) o.classList.add('is-active');
    });

    // ----- per-dropdown trigger label/count update -----
    function updateTrigger(dd) {
        const opts = dd.querySelectorAll('.filter-dd-option.is-active');
        const cnt  = dd.querySelector('.filter-dd-count');
        const n = opts.length;
        if (n > 0) {
            cnt.textContent = n;
            cnt.hidden = false;
            dd.classList.add('has-selection');
        } else {
            cnt.hidden = true;
            dd.classList.remove('has-selection');
        }
    }

    // ----- core: apply filters to table rows -----
    function applyFilters() {
        const q = (searchInput.value || '').trim().toLowerCase();
        // gather active selections per key
        const active = {};
        allOptions.forEach(o => {
            if (!o.classList.contains('is-active')) return;
            const k = o.dataset.filterKey;
            const v = o.dataset.filterValue;
            (active[k] = active[k] || new Set()).add(v);
        });

        let visible = 0;
        rows.forEach(row => {
            const hay = (row.dataset.search || '').toLowerCase();
            let ok = !q || hay.includes(q);
            if (ok) {
                for (const k in active) {
                    const rowVal = row.dataset[k] || '';
                    if (!active[k].has(rowVal)) { ok = false; break; }
                }
            }
            row.classList.toggle('row-hidden', !ok);
            if (ok) visible++;
        });

        // count + empty state
        if (countNode) {
            countNode.innerHTML = '<strong>' + visible + '</strong> / ' + rows.length + ' 显示中';
        }
        if (empty) empty.classList.toggle('is-visible', visible === 0 && rows.length > 0);

        const anyFilter = q || Object.keys(active).length > 0;
        if (clearBtn) clearBtn.disabled = !anyFilter;

        dropdowns.forEach(updateTrigger);

        // sync URL hash
        const params = new URLSearchParams();
        if (q) params.set('q', q);
        for (const k in active) params.set(k, Array.from(active[k]).join(','));
        const newHash = params.toString();
        if (newHash) history.replaceState(null, '', '#' + newHash);
        else if (location.hash) history.replaceState(null, '', location.pathname);
    }

    // ----- dropdown open/close -----
    function closeAll() {
        dropdowns.forEach(dd => {
            dd.classList.remove('is-open');
            const p = dd.querySelector('.filter-dd-panel');
            if (p) p.hidden = true;
        });
    }
    function openDD(dd) {
        const wasOpen = dd.classList.contains('is-open');
        closeAll();
        if (!wasOpen) {
            dd.classList.add('is-open');
            const p = dd.querySelector('.filter-dd-panel');
            if (p) {
                p.hidden = false;
                const s = p.querySelector('.filter-dd-search input');
                if (s) { s.value = ''; filterDDOptions(dd, ''); setTimeout(() => s.focus(), 10); }
            }
        }
    }

    // ----- per-dropdown option search filter -----
    function filterDDOptions(dd, q) {
        q = (q || '').trim().toLowerCase();
        const opts = dd.querySelectorAll('.filter-dd-option');
        let shown = 0;
        opts.forEach(o => {
            const label = (o.dataset.label || o.textContent || '').toLowerCase();
            const match = !q || label.includes(q);
            o.classList.toggle('is-hidden', !match);
            if (match) shown++;
        });
        const empty = dd.querySelector('.filter-dd-empty');
        if (empty) empty.hidden = shown > 0;
    }

    // ----- wire events -----
    searchInput.addEventListener('input', applyFilters);

    dropdowns.forEach(dd => {
        const trigger = dd.querySelector('.filter-dd-trigger');
        const search  = dd.querySelector('.filter-dd-search input');
        const ddClear = dd.querySelector('.filter-dd-clear');
        trigger.addEventListener('click', (e) => {
            e.stopPropagation();
            openDD(dd);
        });
        if (search) {
            search.addEventListener('input', () => filterDDOptions(dd, search.value));
            search.addEventListener('click', e => e.stopPropagation());
        }
        if (ddClear) {
            ddClear.addEventListener('click', (e) => {
                e.stopPropagation();
                dd.querySelectorAll('.filter-dd-option.is-active').forEach(o => o.classList.remove('is-active'));
                applyFilters();
            });
        }
        dd.querySelectorAll('.filter-dd-option').forEach(o => {
            o.addEventListener('click', (e) => {
                e.stopPropagation();
                o.classList.toggle('is-active');
                applyFilters();
            });
        });
    });

    if (clearBtn) clearBtn.addEventListener('click', () => {
        searchInput.value = '';
        allOptions.forEach(o => o.classList.remove('is-active'));
        applyFilters();
    });

    // click outside → close all dropdowns
    document.addEventListener('click', (e) => {
        if (!e.target.closest('.filter-dd')) closeAll();
    });
    // Esc → close
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') closeAll();
    });

    // initial render
    applyFilters();
})();
