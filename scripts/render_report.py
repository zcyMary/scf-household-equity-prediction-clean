"""Build the concise, reproducible project report from generated result files."""

# ruff: noqa: E501

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
)

from scf_equity.paths import reports_dir


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _number(value: str, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def _figure(path: Path, width: float = 165 * mm) -> Image:
    source = Image(str(path))
    ratio = width / source.imageWidth
    image = Image(str(path), width=width, height=source.imageHeight * ratio)
    image.hAlign = "CENTER"
    return image


def main() -> None:
    """Render an English report using the exact generated audit and test outputs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--bgn", default="practice", help="Optional report identifier")
    args = parser.parse_args()

    reports = reports_dir()
    output = reports / f"scf_equity_report_{args.bgn}.pdf"
    metrics = {row["model"]: row for row in _rows(reports / "metrics.csv")}
    cv = {row["model"]: row for row in _rows(reports / "cv_metrics.csv")}
    extension = _rows(reports / "knowledge_extension_metrics.csv")
    metadata_path = reports / "data_metadata.json"
    import json

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    evaluation_metadata = json.loads(
        (reports / "evaluation_metadata.json").read_text(encoding="utf-8")
    )
    comparison = _rows(reports / "model_comparison_bootstrap.csv")[0]
    feature_rows = _rows(reports / "feature_dictionary.csv")
    glm, lgbm = metrics["GLM"], metrics["LGBM"]
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="CoverTitle",
            parent=styles["Title"],
            alignment=TA_CENTER,
            fontSize=20,
            leading=25,
            textColor=colors.HexColor("#17324D"),
            spaceAfter=8 * mm,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Section",
            parent=styles["Heading2"],
            textColor=colors.HexColor("#17324D"),
            spaceBefore=5 * mm,
            spaceAfter=2 * mm,
        )
    )
    styles.add(
        ParagraphStyle(name="Small", parent=styles["BodyText"], fontSize=8, leading=10)
    )
    doc = SimpleDocTemplate(
        str(output),
        pagesize=A4,
        rightMargin=20 * mm,
        leftMargin=20 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title="Household Equity Allocation in the SCF",
        author="SCF project practice report",
    )
    story: list[object] = []

    def para(text: str, style: str = "BodyText") -> None:
        story.append(Paragraph(text, styles[style]))
        story.append(Spacer(1, 2.2 * mm))

    def section(title: str, text: str) -> None:
        para(title, "Section")
        para(text)

    story.extend(
        [
            Spacer(1, 12 * mm),
            Paragraph(
                "Household Equity Allocation in the Survey of Consumer Finances",
                styles["CoverTitle"],
            ),
        ]
    )
    para(
        "A reproducible predictive comparison using the public SCF summary extract",
        "Heading2",
    )
    para(
        "Practice project report | Model and data details are generated from the checked project outputs."
    )

    section(
        "Question and target",
        "This project predicts a household's equity share of financial assets from observed demographic, "
        "economic, housing, work, credit and risk-tolerance characteristics. The response is EQUITY divided "
        "by FIN for records where FIN is positive and the ratio is between zero and one. Records with no "
        "financial assets have no defined share and are excluded from model fitting. The task is predictive; "
        "the fitted relationships are not causal effects and should not be interpreted as investment advice.",
    )
    section(
        "Data and construction",
        f"The analysis uses the Federal Reserve Board's public SCF annual summary-extract archives for "
        f"1989 through 2022 (12 survey waves). The local course-guide snapshot contains "
        f"{metadata['raw_rows']:,} implicate rows for {metadata['raw_households']:,} families. After "
        f"applying the target rule and documented cleaning, {metadata['model_rows']:,} rows from "
        f"{metadata['model_households']:,} family groups remain. Each family has five implicates; a "
        "year-prefixed family identifier keeps groups distinct across waves. The supplied WGT is used "
        "without a second five-way division. The 1989 weighted median income is "
        f"${metadata['1989_weighted_median_income']:,.0f}, matching the guide's scale check. Raw archive "
        "hashes are recorded in the audit file so the downloaded inputs can be checked for change.",
    )
    section(
        "Features and leakage safeguards",
        "The main feature set uses age, household sex, education, marital status, children, race, work "
        "and occupation categories, income, net worth, debt, assets, housing, business ownership, risk "
        "tolerance, credit experience and survey year. Financial literacy and self-rated knowledge are "
        "examined only in a separate 2016-2022 extension, when those fields are available. Target "
        "components and direct equity-ownership, trading and equity-income proxies are excluded. "
        "Categorical nonresponse codes are treated as missing; valid negative wealth values are retained. "
        "Signed-log transformation, missing-value imputation, scaling, GLM spline bases, and "
        "0.5th/99.5th percentile clipping "
        "are learned inside each training fold to avoid preprocessing leakage.",
    )
    feature_groups = {
        role: [row["variable"] for row in feature_rows if row["role"] == role]
        for role in (
            "main feature",
            "extension only",
            "excluded partial-wave feature",
            "target leakage excluded",
        )
    }
    section(
        "Feature eligibility",
        "Main-model features: "
        + ", ".join(feature_groups["main feature"])
        + ". Extension-only fields: "
        + ", ".join(feature_groups["extension only"])
        + ", because earlier waves do not provide comparable observations. Partial-wave "
        "fields kept out of the main model: "
        + ", ".join(feature_groups["excluded partial-wave feature"])
        + ". Target-leakage exclusions: "
        + ", ".join(feature_groups["target leakage excluded"])
        + ".",
    )
    section(
        "Validation and models",
        "The split is made by family group, so all five implicates for a family stay together. Twenty "
        "percent of family groups are held out for the final evaluation. The 2016-2022 knowledge "
        "extension reuses the same training and test household groups as the main analysis. Model "
        "choices use only the remaining groups, with five-fold shuffled GroupKFold. The GLM is a "
        "regularized fractional "
        "binomial model with a logit link. LightGBM uses cross-entropy and early stopping; each stopping "
        "set is drawn from the relevant training fold and never from the final holdout. The fixed seed is "
        "42. A row-wise split comparison is reported as a training-only diagnostic, not as the final score.",
    )
    section(
        "Results",
        f"On the untouched holdout ({int(lgbm['n_rows']):,} implicate rows from "
        f"{int(lgbm['n_households']):,} families), LightGBM has weighted binomial deviance "
        f"{_number(lgbm['weighted_binomial_deviance'])}, weighted MAE "
        f"{_number(lgbm['weighted_mae'])}, and weighted RMSE {_number(lgbm['weighted_rmse'])}. "
        f"The fractional-logit GLM scores {_number(glm['weighted_binomial_deviance'])} deviance, "
        f"{_number(glm['weighted_mae'])} MAE, and {_number(glm['weighted_rmse'])} RMSE. The "
        f"training-mean baseline has deviance "
        f"{_number(metrics['Training weighted mean']['weighted_binomial_deviance'])}; the "
        f"training year-specific-mean baseline has "
        f"{_number(metrics['Training year-specific mean']['weighted_binomial_deviance'])}. "
        f"Training-only grouped cross-validation deviance is "
        f"{_number(cv['GLM']['weighted_cv_deviance'])} for the GLM and "
        f"{_number(cv['LGBM']['weighted_cv_deviance'])} for LightGBM. Lower deviance and error "
        "indicate better predictive performance. The holdout results favour LightGBM modestly over the "
        "GLM, and both models improve on the simple baselines.",
    )
    ci_spans_zero = float(comparison["ci_2_5"]) <= 0 <= float(comparison["ci_97_5"])
    ci_interpretation = (
        "The interval spans zero, so this bootstrap does not show a clear difference."
        if ci_spans_zero
        else "The interval excludes zero and favours LightGBM on this holdout."
    )
    section(
        "Zero outcomes and uncertainty in the model comparison",
        f"{evaluation_metadata['weighted_zero_share_full_sample']:.1%} of the weighted modelling "
        "sample has an observed equity share of zero. This reflects an extensive-margin participation "
        "decision as well as the intensive-margin allocation among participants. The current comparison "
        "uses a single fractional-response model; a two-part participation-and-share model is a useful "
        "extension, not a result claimed here. A paired household-cluster bootstrap estimates the "
        f"holdout deviance difference (LightGBM minus GLM) as "
        f"{_number(comparison['point_difference'], 4)}, with a 95% interval "
        f"[{_number(comparison['ci_2_5'], 4)}, {_number(comparison['ci_97_5'], 4)}]. "
        f"{ci_interpretation} This is a holdout household bootstrap, not SCF replicate-weight "
        "design-based inference.",
    )
    regularization_figure = reports / "figures" / "glm_regularization_search.png"
    if regularization_figure.exists():
        story.append(_figure(regularization_figure, 145 * mm))
        para(
            "GLM pooled grouped-CV deviance across sampled alpha values; colour denotes the L1 ratio.",
            "Small",
        )
    story.append(
        KeepTogether(
            [
                _figure(reports / "figures" / "calibration_lgbm.png", 145 * mm),
                Paragraph(
                    "Weighted holdout calibration for LightGBM. Bins summarize observed and predicted shares.",
                    styles["Small"],
                ),
            ]
        )
    )

    section(
        "Robustness and interpretation",
        "The training-only row-wise KFold comparison produces a weighted deviance of "
        f"{_number(_rows(reports / 'split_leakage_comparison.csv')[0]['pooled_weighted_deviance'])}; "
        "family-grouped validation gives "
        f"{_number(_rows(reports / 'split_leakage_comparison.csv')[1]['pooled_weighted_deviance'])}. "
        "Because implicates for one family are related, the family-separated result is the relevant "
        "generalization estimate. The 2016-2022 knowledge extension has "
        f"{int(extension[0]['n_rows']):,} holdout rows from {int(extension[0]['n_households']):,} "
        f"families. Adding the two knowledge fields changes LightGBM deviance from "
        f"{_number(extension[2]['weighted_binomial_deviance'])} to "
        f"{_number(extension[3]['weighted_binomial_deviance'])}; this small change should not be read "
        "as evidence of a large improvement. Calibration plots, group metrics and model-importance "
        "figures are included as descriptive diagnostics. Importance is model-specific and does not "
        "establish causality.",
    )
    story.append(
        KeepTogether(
            [
                _figure(reports / "figures" / "feature_importance.png", 160 * mm),
                Paragraph(
                    "Both models use the same test-set household permutation importance, measured as the increase in weighted binomial deviance.",
                    styles["Small"],
                ),
            ]
        )
    )
    for filename, caption in [
        ("target_distribution.png", "Target distribution."),
        ("yearly_trends.png", "Weighted yearly target and sample trends."),
        (
            "amount_outliers_before_after.png",
            "Dollar-variable distributions before and after signed-log transformation.",
        ),
        (
            "partial_dependence.png",
            "Partial dependence for the five leading LightGBM features, including categories.",
        ),
        (
            "ale_top_feature.png",
            "Accumulated local effect for a leading continuous feature, over its central 90% range.",
        ),
    ]:
        path = reports / "figures" / filename
        if path.exists():
            story.append(
                KeepTogether(
                    [
                        _figure(path, 145 * mm),
                        Paragraph(caption, styles["Small"]),
                    ]
                )
            )

    story.append(PageBreak())
    section(
        "Limitations",
        "The annual SCF is a repeated cross-section rather than a household panel. The predictive "
        "pipeline does not calculate design-based uncertainty using the SCF replicate weights, so its "
        "weighted scores are model-comparison summaries, not survey-design standard errors. The target "
        "is undefined for households with zero financial assets, limiting the population to records with "
        "positive FIN. Predictive performance may also vary across years and household groups; the "
        "provided breakdowns should be read alongside the overall score.",
    )
    section(
        "References",
        "Board of Governors of the Federal Reserve System, Survey of Consumer Finances, public "
        "summary extracts, <link href='https://www.federalreserve.gov/econres/scfindex.htm' color='blue'>"
        "federalreserve.gov/econres/scfindex.htm</link>. Papke, L. E. and Wooldridge, J. M. (1996), "
        "Econometric methods for fractional response variables with an application to 401(k) plan "
        "participation rates, Journal of Applied Econometrics, 11(6), 619-632. "
        "Apley, D. W. and Zhu, J. (2020), Visualizing the effects of predictor variables in black box "
        "supervised learning models, Journal of the Royal Statistical Society: Series B, 82(4), 1059-1086.",
    )

    output.parent.mkdir(parents=True, exist_ok=True)

    def footer(canvas: object, document: object) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#667085"))
        canvas.drawString(
            20 * mm, 10 * mm, "SCF household equity prediction | practice report"
        )
        canvas.drawRightString(A4[0] - 20 * mm, 10 * mm, str(document.page))
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(output)


if __name__ == "__main__":
    main()
