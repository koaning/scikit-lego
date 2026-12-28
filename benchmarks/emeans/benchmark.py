# ruff: noqa: T201
"""Benchmark `EMeans` and `EGaussianMixture` against scikit-learn: a marimo notebook that also runs as a script.

Every method is fitted with a range of budgets (Lloyd/EM iterations or epochs), timed from start to finish
(initialisation included), and scored on held-out rows. scikit-learn's defaults, which iterate until they converge,
are the reference.

```
marimo edit benchmarks/emeans/benchmark.py                 # browse the results, rerun from the notebook
python benchmarks/emeans/benchmark.py                      # charts + tables.md from results/{kmeans,gmm}.csv
python benchmarks/emeans/benchmark.py --run kmeans gmm     # run both benchmarks first (~70 min on an M4 Pro)
python benchmarks/emeans/benchmark.py --run kmeans --quick # small data, one seed: a smoke test in about a minute
python benchmarks/emeans/benchmark.py --run kmeans --methods "EMeans (random)" --append   # rerun one method
```

The `backend="rust"` methods need `uv pip install ./rust` and are skipped without it. To add an implementation, add
a `Method` to `KMEANS_METHODS` or `GMM_METHODS`.
"""

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")

with app.setup:
    import argparse
    import importlib.util
    import platform
    import subprocess
    import sys
    import time
    import warnings
    from dataclasses import dataclass, field
    from pathlib import Path
    from typing import Callable

    import altair as alt
    import marimo as mo
    import numpy as np
    import polars as pl
    from sklearn.cluster import KMeans, MiniBatchKMeans
    from sklearn.datasets import fetch_covtype, make_blobs
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import adjusted_rand_score, pairwise_distances_argmin_min, roc_auc_score
    from sklearn.mixture import GaussianMixture
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    from sklego.cluster import EMeans
    from sklego.mixture import EGaussianMixture

    RESULTS = Path(__file__).parent / "results"
    CONVERGED = "converged"
    ITERATIONS = (1, 2, 5, 10, 20, 50, 100)
    EPOCHS = (1, 2, 5, 10, 20, 50)
    TASKS = {"kmeans": "k-means", "gmm": "Gaussian mixtures"}
    DATA_ORDER = ["embedding-like", "covtype", "blobs"]  # blobs is in the tables only: it adds little to the charts

    # Categorical palette in fixed order (colour follows the algorithm, in the order the registries list them).
    PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
    INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
    SYMLOG_TICKS = [-5, -2, -1, -0.5, -0.2, -0.1, 0, 0.5, 1, 2, 5, 10, 20, 50, 100]


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # EMeans and EGaussianMixture against scikit-learn

    Every method is fitted over its full budget range (1–100 Lloyd or EM iterations, 1–50 epochs), timed from start
    to finish (initialisation included), and scored on held-out rows. The reference is scikit-learn's estimator with
    its defaults, which iterates until it converges.

    This notebook shows the results in `results/`. It runs as a script too: `python benchmark.py --help`.
    """)
    return


# ---------------------------------------------------------------------------------------------------------------------
# The notebook: command line arguments (as a script) or controls (in marimo), then run, report and save.
# marimo runs cells in dependency order, so the helpers they use are defined further down.
# ---------------------------------------------------------------------------------------------------------------------


@app.cell
def _(METHODS):
    is_script = mo.app_meta().mode == "script"
    args = parse_cli(sys.argv[1:] if is_script else [])
    if args.methods:
        _known = {m.name for methods in METHODS.values() for m in methods}
        _unknown = set(args.methods) - _known
        if _unknown:
            raise SystemExit(f"Unknown methods: {sorted(_unknown)}. Known: {sorted(_known)}")
    return args, is_script


@app.cell(hide_code=True)
def _(args):
    quick = mo.ui.switch(value=args.quick, label="quick results (25k rows, one seed)")
    kmeans_tolerance = mo.ui.number(value=args.kmeans_tolerance, step=0.1, label="k-means tolerance (% of MSE)")
    gmm_tolerance = mo.ui.number(value=args.gmm_tolerance, step=0.01, label="GMM tolerance (nats/row)")
    tasks = mo.ui.multiselect(options={v: k for k, v in TASKS.items()}, label="rerun")
    run_button = mo.ui.run_button(label="Run", tooltip="Full: ~30 min for k-means, ~40 min for GMM. Quick: minutes.")
    save_button = mo.ui.run_button(label="Save charts and tables.md")
    mo.vstack(
        [
            mo.hstack([quick, kmeans_tolerance, gmm_tolerance], justify="start", gap=2),
            mo.hstack([tasks, run_button, save_button], justify="start", gap=1),
        ]
    )
    return gmm_tolerance, kmeans_tolerance, quick, run_button, save_button, tasks


@app.cell
def _(METHODS, args, is_script, quick, run_button, tasks):
    to_run = args.run if is_script else (tasks.value if run_button.value else [])
    for _task in to_run:
        run_benchmark(
            _task,
            METHODS[_task],
            args.data,
            method_names=args.methods,
            seeds=args.seeds,
            quick=quick.value,
            append=args.append,
        )
    ran = tuple(to_run)
    return (ran,)


@app.cell
def _(METHODS, gmm_tolerance, kmeans_tolerance, quick, ran):
    ran  # noqa: B018 (rebuild the report after a run)
    reports = {}
    for _task, _report, _tolerance in [
        ("kmeans", kmeans_report, kmeans_tolerance.value),
        ("gmm", gmm_report, gmm_tolerance.value),
    ]:
        _path = results_path(_task, quick.value, "csv")
        if _path.exists():
            _df = pl.read_csv(_path, infer_schema_length=None)
            reports[_task] = (_df, *_report(_df, METHODS[_task], _tolerance))
    return (reports,)


@app.cell(hide_code=True)
def _(quick, reports):
    _sections = []
    for _task, (_df, _chart, _text) in reports.items():
        _sections += [
            mo.md(f"## {TASKS[_task]}\n\n{results_header(_df)}"),
            _chart,
            mo.md(_text),
            mo.accordion({f"All {_df.height} rows of `{results_path(_task, quick.value, 'csv').name}`": _df}),
        ]
    mo.vstack(_sections) if _sections else mo.md("No results yet: run a benchmark above.")
    return


@app.cell
def _(is_script, quick, reports, save_button):
    if reports and (is_script or save_button.value):
        write_report(reports, quick.value)
    return


# ---------------------------------------------------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------------------------------------------------


@app.class_definition
@dataclass
class Dataset:
    name: str
    X_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray | None
    n_clusters: int  # used by the k-means benchmark
    n_components: int  # used by the mixture benchmark


@app.function
def split_dataset(name, X, y, n_clusters, n_components, quick):
    order = np.random.default_rng(0).permutation(len(X))
    if quick:
        order = order[:25_000]
        n_clusters, n_components = min(n_clusters, 64), min(n_components, 32)
    X, y = X[order], None if y is None else y[order]
    n_train = int(0.8 * len(X))
    return Dataset(name, X[:n_train], X[n_train:], None if y is None else y[n_train:], n_clusters, n_components)


@app.function
def embedding_like(n_samples):
    """Many overlapping clusters on the unit sphere: structure like text embeddings, without a few clean clusters."""
    X, _ = make_blobs(n_samples=n_samples, n_features=100, centers=2_000, cluster_std=6.0, random_state=2)
    return X / np.linalg.norm(X, axis=1, keepdims=True), None


@app.function
def covtype():
    """The 10 numeric columns of covtype, standardised (581k rows). Downloaded and cached by scikit-learn."""
    X = fetch_covtype().data[:, :10].astype(np.float64)
    return (X - X.mean(axis=0)) / X.std(axis=0), None


@app.function
def blobs():
    """64 anisotropic Gaussian blobs of different widths, with true labels to measure cluster recovery."""
    rng = np.random.default_rng(1)
    X, y = make_blobs(
        n_samples=125_000, n_features=16, centers=64, cluster_std=rng.uniform(0.5, 2.5, 64), random_state=0
    )
    return X * rng.uniform(0.5, 2.0, 16), y


@app.function
def load_datasets(task, names, quick):
    # k-means gets twice as many embedding rows as the mixtures, whose EM baselines are much slower.
    specs = {
        "embedding-like": lambda: (*embedding_like(250_000 if task == "kmeans" else 125_000), 256, 64),
        "covtype": lambda: (*covtype(), 256, 32),
        "blobs": lambda: (*blobs(), 64, 64),
    }
    for name in names:
        X, y, n_clusters, n_components = specs[name]()
        yield split_dataset(name, X, y, n_clusters, n_components, quick)


# ---------------------------------------------------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------------------------------------------------


@app.class_definition
@dataclass(frozen=True)
class Method:
    name: str  # unique, shown in tables and legends
    algorithm: str  # colour group in the charts
    init: str  # line style in the charts: "k-means++" is solid, anything else dashed
    unit: str  # "it" or "ep", shown next to budgets
    budgets: tuple  # iterations or epochs; (CONVERGED,) for a reference that stops by itself
    make: Callable  # k-means: make(n_clusters, budget, seed); mixtures: make(n_components, budget, seed, covariance)
    reference: bool = False
    covariances: tuple = ("diag", "spherical")  # mixtures only
    realism: tuple = ()  # mixtures only: budgets for which sample realism is measured (slow)
    max_seeds: int | None = None
    available: Callable = field(default=lambda: True)


@app.class_definition
class EmeansCrate:
    """Adapter for the third-party Rust `emeans` package (`pip install emeans`), included as a reference."""

    def __init__(self, n_clusters, n_epochs, seed):
        self.n_clusters, self.n_epochs, self.seed = n_clusters, n_epochs, seed

    def fit(self, X):
        import emeans

        X32 = np.ascontiguousarray(X, dtype=np.float32)
        centers, _ = emeans.Emeans(X.shape[1], self.n_clusters, nepochs=float(self.n_epochs), seed=self.seed).train(X32)
        self.cluster_centers_ = np.asarray(centers, dtype=np.float64)
        return self


@app.function
def installed(module):
    return lambda: importlib.util.find_spec(module) is not None


@app.cell
def _():
    # `make` returns an unfitted estimator with `fit(X)`. k-means estimators must set `cluster_centers_` (and may set
    # `n_iter_`); mixtures must provide `score`, `predict` and `sample`. Methods whose `available()` is False are
    # skipped.
    KMEANS_METHODS = [
        Method(
            "KMeans() defaults (runs until converged)",
            "KMeans",
            "k-means++",
            "it",
            (CONVERGED,),
            lambda k, b, s: KMeans(k, random_state=s),
            reference=True,
        ),
        Method(
            "EMeans (random)", "EMeans", "random", "ep", EPOCHS, lambda k, b, s: EMeans(k, n_epochs=b, random_state=s)
        ),
        Method(
            "EMeans (k-means++)",
            "EMeans",
            "k-means++",
            "ep",
            EPOCHS,
            lambda k, b, s: EMeans(k, n_epochs=b, init="k-means++", random_state=s),
        ),
        Method(
            "EMeans (Rust, random)",
            "EMeans (Rust)",
            "random",
            "ep",
            EPOCHS,
            lambda k, b, s: EMeans(k, n_epochs=b, random_state=s, backend="rust"),
            available=installed("sklego_rust"),
        ),
        Method(
            "EMeans (Rust, k-means++)",
            "EMeans (Rust)",
            "k-means++",
            "ep",
            EPOCHS,
            lambda k, b, s: EMeans(k, n_epochs=b, init="k-means++", random_state=s, backend="rust"),
            available=installed("sklego_rust"),
        ),
        Method(
            "KMeans (random), stopped after N iterations",
            "KMeans",
            "random",
            "it",
            ITERATIONS,
            lambda k, b, s: KMeans(k, init="random", n_init=1, max_iter=b, tol=0, random_state=s),
        ),
        Method(
            "KMeans (k-means++), stopped after N iterations",
            "KMeans",
            "k-means++",
            "it",
            ITERATIONS,
            lambda k, b, s: KMeans(k, n_init=1, max_iter=b, tol=0, random_state=s),
        ),
        Method(
            "MiniBatchKMeans, stopped after N epochs",
            "MiniBatchKMeans",
            "k-means++",
            "ep",
            (1, 2, 5, 10, 20),
            lambda k, b, s: MiniBatchKMeans(k, max_iter=b, max_no_improvement=None, tol=0, random_state=s),
        ),
        Method(
            "emeans crate (Rust, random)",
            "emeans crate (Rust)",
            "random",
            "ep",
            EPOCHS,
            lambda k, b, s: EmeansCrate(k, b, s),
            available=installed("emeans"),
        ),
    ]

    GMM_METHODS = [
        Method(
            "GaussianMixture() defaults (runs until converged)",
            "GaussianMixture",
            "k-means",
            "it",
            (CONVERGED,),
            lambda k, b, s, c: GaussianMixture(k, covariance_type=c, random_state=s),
            reference=True,
            realism=(CONVERGED,),
        ),
        Method(
            "EGaussianMixture",
            "EGaussianMixture",
            "e-means",
            "ep",
            EPOCHS,
            lambda k, b, s, c: EGaussianMixture(k, covariance_type=c, n_epochs=b, random_state=s),
            realism=(5, 50),
        ),
        Method(
            "EGaussianMixture (Rust)",
            "EGaussianMixture (Rust)",
            "e-means",
            "ep",
            EPOCHS,
            lambda k, b, s, c: EGaussianMixture(k, covariance_type=c, n_epochs=b, random_state=s, backend="rust"),
            realism=(5, 50),
            available=installed("sklego_rust"),
        ),
        Method(
            "GaussianMixture, stopped after N EM iterations",
            "GaussianMixture",
            "k-means",
            "it",
            ITERATIONS,
            lambda k, b, s, c: GaussianMixture(k, covariance_type=c, max_iter=b, tol=0, random_state=s),
        ),
        # Not a competitor (EGaussianMixture has no full covariances): shows how much a full covariance would add.
        Method(
            "GaussianMixture() defaults, full covariance",
            "GaussianMixture (full)",
            "k-means",
            "it",
            (CONVERGED,),
            lambda k, b, s, c: GaussianMixture(k, covariance_type=c, random_state=s),
            covariances=("full",),
            realism=(CONVERGED,),
            max_seeds=1,
        ),
    ]
    METHODS = {"kmeans": KMEANS_METHODS, "gmm": GMM_METHODS}
    return (METHODS,)


# ---------------------------------------------------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------------------------------------------------


@app.function
def results_path(name, quick, ext):
    return RESULTS / f"{name}{'_quick' if quick else ''}.{ext}"


@app.function
def machine():
    try:
        cpu = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        ).stdout.strip()
    except OSError:
        cpu = ""
    return cpu or platform.processor() or platform.machine()


@app.function
def sample_realism(samples, real, seed):
    """AUC of a classifier telling `samples` from real held-out rows: 0.5 means indistinguishable."""
    Z, target = np.vstack([real, samples]), np.r_[np.zeros(len(real)), np.ones(len(samples))]
    # sample() returns rows grouped by component, so the folds must be shuffled.
    folds = StratifiedKFold(2, shuffle=True, random_state=seed)
    proba = cross_val_predict(
        HistGradientBoostingClassifier(random_state=seed), Z, target, cv=folds, method="predict_proba"
    )
    return float(roc_auc_score(target, proba[:, 1]))


@app.function
def timed_fit(estimator, X):
    tic = time.perf_counter()
    estimator.fit(X)
    return estimator, time.perf_counter() - tic


@app.function
def run_kmeans(data, method, budget, seed):
    model, seconds = timed_fit(method.make(data.n_clusters, budget, seed), data.X_train)
    labels, distances = pairwise_distances_argmin_min(data.X_test, model.cluster_centers_)
    yield dict(
        k=data.n_clusters,
        seconds=seconds,
        passes=float(getattr(model, "n_iter_", budget if budget != CONVERGED else np.nan)),
        test_mse=float(np.mean(distances**2)),
        ari=None if data.y_test is None else adjusted_rand_score(data.y_test, labels),
    )


@app.function
def run_gmm(data, method, budget, seed, real):
    for covariance in method.covariances:
        model, seconds = timed_fit(method.make(data.n_components, budget, seed, covariance), data.X_train)
        yield dict(
            k=data.n_components,
            covariance=covariance,
            seconds=seconds,
            passes=float(getattr(model, "n_iter_", np.nan)),
            test_ll=float(model.score(data.X_test)),
            ari=None if data.y_test is None else adjusted_rand_score(data.y_test, model.predict(data.X_test)),
            realism=sample_realism(model.sample(len(real))[0], real, seed) if budget in method.realism else None,
        )


@app.function
def run_benchmark(task, methods, data_names, method_names=None, seeds=None, quick=False, append=False):
    """Fit every available method over its budgets and write `results/{task}[_quick].csv`, one row at a time.

    With `method_names`, only those methods run. With `append`, only the rows of the methods (and datasets) that are
    rerun are replaced.
    """
    warnings.filterwarnings("ignore")
    out = results_path(task, quick, "csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    seeds = seeds or ([0] if quick else [0, 1, 2])
    methods = [m for m in methods if m.available() and (not method_names or m.name in method_names)]
    if not methods:
        return out

    keep = pl.read_csv(out, infer_schema_length=None) if append and out.exists() else None
    if keep is not None:
        names = [m.name for m in methods] + ["real rows (floor)"]
        keep = keep.filter(~(pl.col("method").is_in(names) & pl.col("data").is_in(data_names)))
    rows, cpu = [], machine()

    def record(**row):
        rows.append({"task": task, "seed": 0, "machine": cpu, **row})
        frame = pl.DataFrame(rows, infer_schema_length=None)
        (frame if keep is None else pl.concat([keep, frame], how="diagonal_relaxed")).write_csv(out)

    for data in load_datasets(task, data_names, quick):
        real = data.X_test[
            np.random.default_rng(0).choice(len(data.X_test), min(20_000, len(data.X_test)), replace=False)
        ]
        for method in methods:
            budgets = method.budgets
            if quick and len(budgets) > 2:
                budgets = tuple(dict.fromkeys(budgets[::2] + budgets[-1:]))
            for budget in budgets:
                for seed in seeds[: method.max_seeds]:
                    if task == "kmeans":
                        results = run_kmeans(data, method, budget, seed)
                    else:
                        results = run_gmm(data, method, budget, seed, real)
                    for result in results:
                        record(
                            data=data.name,
                            method=method.name,
                            algorithm=method.algorithm,
                            init=method.init,
                            unit=method.unit,
                            reference=method.reference,
                            budget=str(budget),
                            seed=seed,
                            **result,
                        )
                        print(
                            f"{data.name:>15} | {method.name:<45} {result.get('covariance', ''):>9} {budget!s:>9} "
                            f"{method.unit} seed={seed} {result['seconds']:7.2f}s",
                            flush=True,
                        )
        if task == "gmm":
            # How well a classifier separates real training rows from real test rows: the best any model can do.
            floor = data.X_train[np.random.default_rng(1).choice(len(data.X_train), len(real), replace=False)]
            record(
                data=data.name,
                method="real rows (floor)",
                algorithm="floor",
                seconds=0.0,
                realism=sample_realism(floor, real, 0),
            )
    print(f"wrote {out}")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------------------------------------------------


@app.function
def algorithm_colors(methods):
    algorithms = list(dict.fromkeys(m.algorithm for m in methods if not m.reference))
    return {a: PALETTE[i % len(PALETTE)] for i, a in enumerate(algorithms)}


@app.function
def mean_curve(df, keys, quality):
    """One row per (keys, method, budget): mean time and quality over seeds."""
    return df.group_by([*keys, "method", "algorithm", "init", "unit", "reference", "budget"], maintain_order=True).agg(
        seconds=pl.col("seconds").mean(),
        quality=pl.col(quality).mean(),
        passes=pl.col("passes").mean(),
        ari=pl.col("ari").cast(pl.Float64, strict=False).mean(),
        seeds=pl.len(),
    )


@app.function
def markdown(df):
    header = "| " + " | ".join(df.columns) + " |\n|" + "|".join(["---"] + ["--:"] * (df.width - 1)) + "|\n"
    return header + "".join(
        "| " + " | ".join("–" if v is None else str(v) for v in row) + " |\n" for row in df.iter_rows()
    )


@app.function
def summary_tables(curve, group, columns, higher_is_better, tolerance, gap):
    """Two tables, methods as rows and `columns` as columns.

    `reach`: seconds until the fit first gets within `tolerance` of the reference. `best`: the best quality reached
    at any budget, relative to the reference.
    """
    reach, best = [], []
    for column in columns:
        g = curve.filter(pl.col(group) == column)
        reference = g.filter(pl.col("reference")).row(0, named=True)
        within = (
            pl.col("quality") >= reference["quality"] - tolerance
            if higher_is_better
            else pl.col("quality") <= reference["quality"] * (1 + tolerance / 100)
        )
        for method in g.filter(~pl.col("reference"))["method"].unique(maintain_order=True):
            m = g.filter(pl.col("method") == method)
            hit = m.filter(within)
            reach.append(
                {"method": method, group: column, "v": f"{hit['seconds'].min():.2f}s" if hit.height else "never"}
            )
            top = m.sort("quality", descending=higher_is_better).row(0, named=True)
            best.append({"method": method, group: column, "v": gap(top["quality"], reference["quality"])})
        reach.append(
            {
                "method": f"{reference['method']} (reference)",
                group: column,
                "v": f"{reference['seconds']:.2f}s, {reference['passes']:.0f} it",
            }
        )

    def pivot(rows):
        return pl.DataFrame(rows).pivot(on=group, index="method", values="v").select(["method", *columns])

    return pivot(reach), pivot(best)


@app.function
def reference_dot(reference):
    """The reference is a single fit: one training time, zero gap. So one black dot, not a line across all times."""
    return (
        alt.Chart(pl.DataFrame({"seconds": [reference["seconds"]], "gap": [0.0]}))
        .mark_point(filled=True, size=220, color=INK, opacity=1, stroke=SURFACE, strokeWidth=1.5)
        .encode(x="seconds:Q", y="gap:Q")
    )


@app.function
def panel(points, reference, title, y_title, y_scale, colors, y_values=None):
    # Short legend names: the budget unit is already in the subtitle.
    points = points.with_columns(label=pl.col("method").str.replace(r", stopped after .*$", ""))
    labels = points["label"].unique(maintain_order=True).to_list()
    by_label = points.unique("label", maintain_order=True)
    color = alt.Color(
        "label:N",
        scale=alt.Scale(domain=labels, range=[colors[a] for a in by_label["algorithm"]]),
        legend=alt.Legend(title=None, orient="bottom", columns=4, symbolType="stroke", symbolSize=400),
    )
    dash = alt.StrokeDash(
        "label:N",
        scale=alt.Scale(
            domain=labels,
            range=[[1, 0] if i in ("k-means++", "e-means", "k-means") else [5, 3] for i in by_label["init"]],
        ),
        legend=None,
    )
    seconds = [*points["seconds"].to_list(), reference["seconds"]]
    x_domain = [min(seconds) / 1.3, max(seconds) * 1.3]
    x_ticks = [10.0**e for e in range(-3, 4) if x_domain[0] <= 10.0**e <= x_domain[1]]
    base = alt.Chart(points).encode(
        x=alt.X(
            "seconds:Q",
            scale=alt.Scale(type="log", domain=x_domain, nice=False),
            axis=alt.Axis(values=x_ticks, format="~g"),
            title="training time (s)",
        ),
        y=alt.Y(
            "gap:Q",
            scale=y_scale,
            axis=alt.Axis() if y_values is None else alt.Axis(values=y_values, format="~g"),
            title=y_title,
        ),
        color=color,
    )
    marks = base.mark_line(strokeWidth=2).encode(strokeDash=dash, detail="label:N") + base.mark_point(
        filled=True, size=28, opacity=1
    )
    return (marks + reference_dot(reference)).properties(width=380, height=260, title=title)


@app.function
def style(chart, title, subtitle):
    return (
        chart.properties(title=alt.Title(title, subtitle=subtitle))
        .configure_view(stroke=None)
        .configure_axis(
            gridColor="#ecebe8", domainColor="#c9c8c3", labelColor=MUTED, titleColor=MUTED, titleFontWeight="normal"
        )
        .configure_title(color=INK, subtitleColor=MUTED, anchor="start")
        .configure_legend(labelColor=INK, symbolStrokeWidth=2.5, labelLimit=300)
    )


@app.function
def kmeans_report(df, methods, tolerance):
    """The k-means chart and the markdown tables below it."""
    curve = mean_curve(df, ["data"], "test_mse")
    data = [d for d in DATA_ORDER if d in curve["data"].to_list()]
    colors = algorithm_colors(methods)
    panels = []
    for i, d in enumerate(d for d in data if d != "blobs"):
        g = curve.filter(pl.col("data") == d)
        reference = g.filter(pl.col("reference")).row(0, named=True)
        points = g.filter(~pl.col("reference")).with_columns(gap=(pl.col("quality") / reference["quality"] - 1) * 100)
        k = df.filter(pl.col("data") == d)["k"][0]
        lo, hi = min(points["gap"].min(), 0), max(points["gap"].max(), 0)
        panels.append(
            panel(
                points,
                reference,
                f"{d} (k={k})",
                "test MSE vs KMeans() (%)" if i == 0 else None,
                alt.Scale(type="symlog", constant=0.1),
                colors,
                [v for v in SYMLOG_TICKS if lo <= v <= hi * 1.05],
            )
        )
    chart = style(
        alt.hconcat(*panels).resolve_scale(y="independent"),
        "k-means: held-out MSE against training time",
        "One line per method over a range of iteration or epoch budgets, mean over seeds. "
        "● KMeans() defaults, run to convergence. Lower left is better.",
    )
    reach, best = summary_tables(curve, "data", data, False, tolerance, lambda q, r: f"{(q / r - 1) * 100:+.2f}%")
    text = f"### Time to get within ±{tolerance}% of the test MSE of `KMeans()`\n\n{markdown(reach)}\n"
    text += f"### Best test MSE at any budget, relative to `KMeans()` (lower is better)\n\n{markdown(best)}\n"
    if "blobs" in data:
        ari = (
            curve.filter(pl.col("data") == "blobs").sort("quality").unique("method", keep="first", maintain_order=True)
        )
        text += "### Cluster recovery on blobs: ARI of each method's best fit against the true labels\n\n"
        text += markdown(ari.select("method", pl.col("ari").round(3).alias("ARI"))) + "\n"
    return chart, text


@app.function
def gmm_report(df, methods, tolerance):
    """The Gaussian mixture chart and the markdown tables below it."""
    mixtures = df.filter(pl.col("covariance").is_in(["diag", "spherical"]))
    curve = mean_curve(
        mixtures.with_columns(column=pl.col("data") + " / " + pl.col("covariance")),
        ["column", "data", "covariance"],
        "test_ll",
    )
    data = [d for d in DATA_ORDER if d in curve["data"].to_list()]
    columns = [f"{d} / {c}" for c in ["diag", "spherical"] for d in data]
    colors = algorithm_colors(methods)
    rows = []
    for covariance in ["diag", "spherical"]:
        panels = []
        for i, d in enumerate(d for d in data if d != "blobs"):
            g = curve.filter(pl.col("column") == f"{d} / {covariance}")
            reference = g.filter(pl.col("reference")).row(0, named=True)
            points = (
                g.filter(~pl.col("reference"))
                .with_columns(gap=pl.col("quality") - reference["quality"])
                .filter(pl.col("gap") >= -0.5)
            )
            lo, hi = min(points["gap"].min(), 0), max(points["gap"].max(), 0)
            pad = 0.1 * (hi - lo)
            panels.append(
                panel(
                    points,
                    reference,
                    f"{d} / {covariance}",
                    "test log-lik. vs GaussianMixture() (nats/row)" if i == 0 else None,
                    alt.Scale(domain=[lo - pad, hi + pad], nice=False),
                    colors,
                )
            )
        rows.append(alt.hconcat(*panels).resolve_scale(y="independent"))
    chart = style(
        alt.vconcat(*rows),
        "Gaussian mixtures: held-out log-likelihood against training time",
        "One line per method over a range of EM iteration or epoch budgets, mean over seeds. "
        "● GaussianMixture() defaults, run to convergence. Upper left is better.",
    )

    reach, best = summary_tables(curve, "column", columns, True, tolerance, lambda q, r: f"{q - r:+.3f}")
    text = f"### Time to get within {tolerance} nats/row of the test log-likelihood of `GaussianMixture()`\n\n{markdown(reach)}\n"
    text += f"### Best test log-likelihood at any budget, nats/row relative to `GaussianMixture()` (higher is better)\n\n{markdown(best)}\n"

    full = df.filter(pl.col("covariance") == "full")
    if full.height:
        diag = curve.filter(pl.col("covariance") == "diag", pl.col("reference")).select("data", diag=pl.col("quality"))
        full = full.group_by("data").agg(pl.col("test_ll").mean(), pl.col("seconds").mean()).join(diag, on="data")
        text += '### Full covariance, for comparison: `GaussianMixture(covariance_type="full")` defaults\n\n'
        text += "EGaussianMixture does not support full covariances. This is what one would add over the diagonal default.\n\n"
        text += (
            markdown(
                full.select(
                    "data",
                    (pl.col("test_ll") - pl.col("diag")).round(2).alias("nats/row over diag"),
                    pl.col("seconds").round(1).alias("seconds"),
                )
            )
            + "\n"
        )

    realism = df.filter(pl.col("realism").is_not_null())
    if realism.height:
        label = (
            pl.when(pl.col("method") == "real rows (floor)")
            .then(pl.lit("real rows (floor)"))
            .otherwise(
                pl.col("method")
                + " / "
                + pl.col("covariance")
                + pl.when(pl.col("budget") == CONVERGED).then(pl.lit("")).otherwise(", " + pl.col("budget") + " ep")
            )
        )
        table = (
            realism.with_columns(model=label)
            .group_by("model", "data", maintain_order=True)
            .agg(pl.col("realism").mean().round(3))
        )
        table = table.pivot(on="data", index="model", values="realism").select(
            ["model", *[d for d in DATA_ORDER if d in table["data"].to_list()]]
        )
        text += "### Sample realism: AUC of a classifier telling 20k samples from 20k real held-out rows (0.5 = indistinguishable)\n\n"
        text += (
            "covtype's columns are integer-valued, so Gaussian samples are always easy to spot there.\n\n"
            + markdown(table)
            + "\n"
        )

    if "blobs" in data:
        ari = (
            curve.filter(pl.col("data") == "blobs")
            .sort("quality", descending=True)
            .unique(["covariance", "method"], keep="first", maintain_order=True)
        )
        text += "### Cluster recovery on blobs: ARI of each method's best fit against the true labels\n\n"
        text += (
            markdown(
                ari.sort("covariance", "method").select("covariance", "method", pl.col("ari").round(3).alias("ARI"))
            )
            + "\n"
        )
    return chart, text


@app.function
def results_header(df):
    seeds = df["seed"].n_unique()
    return f"Machine: {df['machine'][0]}. Mean over {seeds} seed{'s' if seeds > 1 else ''}."


@app.function
def write_report(reports, quick):
    """Save `{task}.png` for every task with results, and all tables in `tables.md`, next to the CSVs."""
    parts = []
    for task, (df, chart, text) in reports.items():
        png = results_path(task, quick, "png")
        chart.save(png, scale_factor=2)
        parts.append(f"## {TASKS[task]}\n\n{results_header(df)} ![{task}]({png.name})\n\n{text}")
    path = results_path("tables", quick, "md")
    path.write_text("# Benchmark results\n\nGenerated by `benchmark.py`, do not edit.\n\n" + "\n".join(parts))
    print(f"wrote {path}")


@app.function
def parse_cli(argv):
    parser = argparse.ArgumentParser(description="Benchmark EMeans and EGaussianMixture against scikit-learn.")
    parser.add_argument("--run", nargs="+", choices=list(TASKS), default=[], help="benchmarks to run before the report")
    parser.add_argument("--data", nargs="+", choices=DATA_ORDER, default=DATA_ORDER)
    parser.add_argument("--methods", nargs="+", default=None, help="method names to run (default: all available)")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="default: 0 1 2, or 0 with --quick")
    parser.add_argument("--quick", action="store_true", help="25k rows, fewer budgets and one seed")
    parser.add_argument("--append", action="store_true", help="replace only the rows of the methods that are rerun")
    parser.add_argument("--kmeans-tolerance", type=float, default=0.5, help="in %% of the reference test MSE")
    parser.add_argument("--gmm-tolerance", type=float, default=0.02, help="in nats/row of test log-likelihood")
    return parser.parse_args(argv)


if __name__ == "__main__":
    app.run()
