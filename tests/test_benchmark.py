"""The archive has repeated splits, two models and repeated pc4 records."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import analyze  # noqa: E402


def archive():
    return pd.concat(
        pd.read_csv(REPO / "tabs" / model / "results.csv")
        for model in ("mlp", "logreg")
    )


def test_archive_design_and_targets():
    raw = archive()
    assert raw.loc[raw.duplicated(), "dataset"].value_counts().to_dict() == {
        "pc4": 660
    }
    df = analyze.prepare_results(raw)
    assert df.groupby(["unit", "split"]).size().eq(33).all()
    assert len(df) == 81 * 2 * 10 * 33
    zero = df[df.target_nfr == 0]
    counts = zero.achieved_nfr.eq(0).groupby(zero.method).sum()
    assert counts.to_dict() == {"bcwi": 589, "projected_gd": 513}


def test_eligibility_and_common_pairs():
    ranks = analyze.compute_method_rankings(archive())
    best = ranks.pivot(index="unit", columns="method", values="best_nfr")
    assert len(best) == 162
    assert best.projected_gd.count() == 120
    assert best.fixed_anchor.count() == 156
    assert best.fixed_anchor.median() == pytest.approx(0.0217, abs=5e-5)
    assert len(best.dropna()) == 98
    assert best.dropna().projected_gd.median() == pytest.approx(
        0.00572, abs=5e-6
    )


def sample():
    rows = [
        ("mlp", "baseline", None, 0.2, 0.80),
        ("mlp", "fixed_anchor", 1, 0.1, 0.79),
        ("mlp", "fixed_anchor", 2, 0.15, 0.85),
        ("logreg", "baseline", None, 0.0, 0.80),
        ("logreg", "fixed_anchor", 1, 0.0, 0.80),
        ("logreg", "fixed_anchor", 2, 0.0, 0.75),
    ]
    cols = ["model_type", "method", "lambda", "achieved_nfr", "accuracy"]
    return pd.DataFrame(rows, columns=cols).assign(
        dataset="test", split=0, target_nfr=np.nan
    )


def test_keep_models_separate_and_ties_invariant():
    raw = sample()
    for data in [raw, raw.iloc[::-1]]:
        r = analyze.compute_method_rankings(data)
        assert len(r) == 4
        assert r[r.unit == "test::logreg"]["rank"].eq(1.5).all()
        assert r[r.unit == "test::logreg"]["first"].all()
        metrics = analyze.compute_pareto_metrics(data)
        assert metrics["frontier_membership"]["baseline"] == 1
        assert metrics["free_wins"]["fixed_anchor"] == 1
        assert metrics["avg_nfr_improvement"]["fixed_anchor"] == 0.5


def test_conflicts_and_missing_cells():
    raw = sample()
    with pytest.raises(ValueError, match="Conflicting"):
        analyze.prepare_results(pd.concat([raw, raw.assign(accuracy=0.6)]))
    with pytest.raises(ValueError, match="Incomplete"):
        analyze.prepare_results(raw.iloc[:-1])
    with pytest.raises(ValueError, match="Invalid"):
        analyze.prepare_results(raw.assign(accuracy=np.nan))


def test_paper_tables_regenerate(tmp_path):
    df = analyze.prepare_results(archive())
    for render in [
        analyze.generate_summary_table_latex,
        analyze.generate_rankings_table_latex,
        analyze.generate_pareto_table_latex,
        analyze.write_matched_table,
        analyze.generate_head_to_head_latex,
        analyze.generate_hypervolume_table_latex,
    ]:
        render(df, tmp_path)
    files = list(tmp_path.glob("*.tex"))
    assert len(files) == 7
    for output in files:
        assert (
            output.read_bytes() == (REPO / "tabs" / output.name).read_bytes()
        )


def test_head_to_head_typesets(tmp_path):
    # This standalone table is not included in the manuscript build.
    analyze.generate_head_to_head_latex(sample(), tmp_path)
    (tmp_path / "check.tex").write_text(
        r"""\documentclass{article}
\usepackage{booktabs,graphicx}
\begin{document}
\input{head_to_head.tex}
\end{document}
"""
    )
    subprocess.run(
        ["pdflatex", "-halt-on-error", "-interaction=batchmode", "check.tex"],
        cwd=tmp_path,
        check=True,
    )
    assert "Overfull" not in (tmp_path / "check.log").read_text()


def test_incumbent_accuracy_on_each_archived_split():
    df = archive()
    bounds = analyze.incumbent_comparison(df)
    assert bounds.status.value_counts().to_dict() == {
        "meets": 34,
        "misses": 126,
        "unknown": 2,
    }
    assert bounds.loc[
        bounds.status == "unknown", "unknown_splits"
    ].to_dict() == {
        "mushroom::mlp": 5,
        "steel-plates-fault::mlp": 6,
    }
    ranks = analyze.compute_method_rankings(df)
    common = ranks.pivot(
        index="unit", columns="method", values="best_nfr"
    ).dropna()
    required = common.loc[bounds.status.reindex(common.index) == "misses"]
    assert len(required) == 62
    assert required.projected_gd.median() == pytest.approx(0.007303, abs=1e-6)


def test_recover_incumbent_even_if_one_setting_is_uninformative():
    # Of 100 cases the incumbent gets 80 right. The baseline loses eight
    # of these and corrects nine others, leaving it at 81% accuracy.
    df = sample().iloc[:3].copy()
    df["accuracy"] = [0.81, 1.0, 0.8]
    df["achieved_nfr"] = [0.1, 0.0, 0.0]
    df["pfr"] = [9 / 20, 1.0, 0.0]
    row = analyze.incumbent_comparison(df).iloc[0]
    assert row.lower == row.upper == row.floor == 0.8
    assert row.status == "meets"

    df.loc[1, "accuracy"] = 0.99
    with pytest.raises(ValueError, match="Inconsistent"):
        analyze.incumbent_comparison(df)
    with pytest.raises(ValueError, match="Positive flip"):
        analyze.incumbent_comparison(df.drop(columns="pfr"))


def test_unidentified_splits_still_count_toward_the_mean():
    # One split with a perfect update contains no information on old accuracy.
    x = sample().iloc[:1].assign(accuracy=0.5, achieved_nfr=0.0, pfr=0.0)
    y = x.assign(split=1, accuracy=1.0, pfr=1.0)
    row = analyze.incumbent_comparison(pd.concat([x, y])).iloc[0]
    assert row.lower == 0.25
    assert row.upper == 0.75
    assert row.status == "unknown"
