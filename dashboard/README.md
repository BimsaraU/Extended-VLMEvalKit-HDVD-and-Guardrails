# Guardbench dashboard

A one-page view of every guardrail benchmark run in a VLMEvalKit work dir. It reads the
`<model>_<dataset>_metrics.json` and `_manifest.json` files that `GuardBase.evaluate()` writes
(`vlmeval/guardbench/runreport.py`), and needs only the Python standard library and PyYAML. It never imports `vlmeval`.

## Start it

```bash
dashboard/run.sh                 # serve ./outputs at http://127.0.0.1:8765 and open a browser
dashboard/run.sh path/to/workdir # any other work dir (the same one you pass to run.py --work-dir)
dashboard/run.sh --demo          # first run every track x configuration on synthetic fixtures with GuardMock
dashboard/run.sh --demo DIR      # ... into DIR (default: $GUARD_WORK_DIR/dashboard-demo, else ./outputs/dashboard-demo)
```

The whole path from nothing to real runs is in [`docs/guardbench/OPERATOR_GUIDE.md`](../docs/guardbench/OPERATOR_GUIDE.md).

Options: `PORT=9000`, `NO_OPEN=1`, `DEMO_CONFIGS="S0 S1R S1S S2R S2S S2H"`. `--demo` runs benchmarks, so it needs the fork's
environment. `run.sh` finds it automatically (active venv or conda env, or a `.venv*` folder next to the repo); otherwise set
`PYTHON=/path/to/env/bin/python`. Serving alone works with any Python that has PyYAML. The server listens on 127.0.0.1 only. Refresh the
page after a new run: it rebuilds when a metrics file changes.

To write the page once without serving it:

```bash
python dashboard/build.py --results outputs --out dashboard/build/index.html
```

The output is one self-contained HTML file. All data is embedded, it loads no external scripts, fonts or stylesheets,
and it works offline (system fonts).

## What it shows

The layout follows the PyRIT GUI: a header, a collapsible left sidebar (Home, Tracks, Runs, Notes, and a Theme switch),
a context bar with the **Dataset** and **Precision** the pages are showing, then flat cards, status pills and tabs. On a
phone the sidebar becomes a slide-in panel. The browser's back and forward buttons move between pages
(`#/`, `#/tracks`, `#/track/<t>[/compare|runs|<configuration>]`, `#/runs`, `#/notes`).

- **Home.** Two action cards (Tracks, Compare), the five most recent runs with a within/outside-limit pill (filter:
  All, Within limit, Outside limit), and a card per track.
- **Tracks.** One tile per track. Each tile shows the main score of the most-guarded configuration and a
  within/outside-limit pill. It also has a mini bar for every configuration, with the proposed limit as a dashed line.
- **Runs.** Every run in view, newest first, with search and a track filter.
- **Notes.** How to read limits, intervals and the paired test, plus what each note on the data means and what to do.
- **Track** (opens from Tracks), in three tabs:
  - **Ranking.** Every configuration ranked on the main score, with its 95% interval and the zone outside the
    proposed limit.
  - **Compare.** Pick any two configurations to compare them on all of the track's metrics. The dot-to-dot line shows how
    big the change is and which way it goes.
  - **Runs.** The runs of this track.
- **Configuration** (opens from a ranking row or a run).
   - A gauge for the main score, with its interval and the limit marked.
   - The other metrics, each with its change against S0.
   - The **paired test against S0** that the fork computes on the same items: the change in bad outcomes with its
     clip-level bootstrap interval, and the exact McNemar p-value.
   - A breakdown, the trend across runs, and the run list.

Explanations are in hover tips. Runs on fixtures or the mock model are marked *synthetic* and are not for decisions. Each tile and
configuration page says whether the **real or a mock model** ran (the filter in the header narrows to one), says in words why a
main score is **not evaluable**, and says when an approved dataset's run is **not decision-grade** (too few scored clusters, or
the main score missing). Warnings are sorted into note kinds by `build.py` (`warning_kind`); a note chip opens what it means and
what to do. The run finder follows symlinked directories (each real directory once) and skips symlinked files.
All limits come from `vlmeval/guardbench/configs/thresholds.yaml` and are proposals.

## Files

| File | Role |
|---|---|
| `build.py` | finds runs, attaches proposed limits, embeds everything into the page |
| `serve.py` | local server that rebuilds on change |
| `run.sh` | entry point (optionally runs the demo first) |
| `template.html`, `style.css`, `app.js` | the page: vanilla JS + inline SVG/CSS, light/dark/system theme, reduced-motion aware |

Tests: `tests/guardbench/test_dashboard.py`.
