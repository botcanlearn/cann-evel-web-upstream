/* ==========================================================================
   filters.js · client-side table filter for /jobs and /jobs (agent)
   - reads filterable values from row data-* attrs
   - chip-toggle multi-select + free-text search
   - state syncs to URL hash for sharing/bookmark
   - updates filter-meta count and shows empty state
   ========================================================================== */
(function () {
    const bar    = document.querySelector('.filter-bar');
    const table  = document.querySelector('table.jobs');
    const empty  = document.querySelector('.filter-empty');
    if (!bar || !table) return;

    const searchInput = bar.querySelector('input[type="text"]');
    const chips       = bar.querySelectorAll('.chip');
    const clearBtn    = bar.querySelector('.filter-clear');
    const countNode   = bar.querySelector('.filter-meta .count');
    const tbody       = table.tBodies[0];
    const rows        = Array.from(tbody.rows);

    // ----- state hydration from URL hash -----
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
    chips.forEach(c => {
        const k = c.dataset.filterKey;
        const v = c.dataset.filterValue;
        if (initState.f[k] && initState.f[k].has(v)) c.classList.add('is-active');
    });

    // ----- core filter loop -----
    function applyFilters() {
        const q = (searchInput.value || '').trim().toLowerCase();

        // active chips → {key: Set(values)}
        const active = {};
        chips.forEach(c => {
            if (!c.classList.contains('is-active')) return;
            const k = c.dataset.filterKey;
            const v = c.dataset.filterValue;
            (active[k] = active[k] || new Set()).add(v);
        });

        let visible = 0;
        rows.forEach(row => {
            const hay = (row.dataset.search || '').toLowerCase();
            let ok = !q || hay.includes(q);

            if (ok) {
                for (const k in active) {
                    const rowVal = row.dataset[k] || '';
                    // chip groups are OR within group, AND between groups
                    if (!active[k].has(rowVal)) { ok = false; break; }
                }
            }
            row.classList.toggle('row-hidden', !ok);
            if (ok) visible++;
        });

        if (countNode) {
            countNode.innerHTML = '<strong>' + visible + '</strong> / ' + rows.length + ' 显示中';
        }
        if (empty) empty.classList.toggle('is-visible', visible === 0 && rows.length > 0);

        const anyFilter = q || Object.keys(active).length > 0;
        if (clearBtn) clearBtn.disabled = !anyFilter;

        // sync URL hash (no scroll)
        const params = new URLSearchParams();
        if (q) params.set('q', q);
        for (const k in active) {
            params.set(k, Array.from(active[k]).join(','));
        }
        const newHash = params.toString();
        if (newHash) {
            history.replaceState(null, '', '#' + newHash);
        } else if (location.hash) {
            history.replaceState(null, '', location.pathname);
        }
    }

    // ----- wire events -----
    searchInput.addEventListener('input', applyFilters);
    chips.forEach(c => c.addEventListener('click', () => {
        c.classList.toggle('is-active');
        applyFilters();
    }));
    if (clearBtn) clearBtn.addEventListener('click', () => {
        searchInput.value = '';
        chips.forEach(c => c.classList.remove('is-active'));
        applyFilters();
    });

    // initial pass to set count + apply hydrated filters
    applyFilters();
})();
