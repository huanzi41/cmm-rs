###重新计算危险评分risk score，3年mortaliyt risk，5年mortality risk
###变量中分类变量的cox的coefficient * value进行计算，coefficient value在cox_coefficients.xlsx文件里面
###cox_coefficients.xlsx文件里面的变量就是最终cox模型需要纳入的变量
###相对上一版的话变量有所修改，bmi同样靠输入身高体重计算，CMM counts靠输入Hypertension Diabetes Stroke Heart disease进行计算，至少有两种
###另一个表，var_range_0.9_all.xlsx，是所有选中的体格血检指标的上下临界值（>上界或<下界就是异常）
###risk score的切点在risk_cut.xlsx，高于是high risk，低于或等于的是low-risk，用不同颜色
###https://github.com/huanzi41/cmm-rs之前放在这里，现在要修改下
###3年和5年mortality risk计算的r代码是survival_rate.R，网页计算时候要用同样逻辑
###3年和5年训练集基线在base_sur_cox.xlsx里面

from pathlib import Path

import math
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_TITLE = (
    "Risk Prediction and stratification for older adults with cardiometabolic multimorbidity"
)

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="❤️",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
COEF_FILE = BASE_DIR / "cox_coefficients.xlsx"
RANGE_FILE = BASE_DIR / "var_range_0.9_all.xlsx"
CUT_FILE = BASE_DIR / "risk_cut.xlsx"

BASE_SUR_FILE = BASE_DIR / "base_sur_cox.xlsx"
START_FILE = BASE_DIR / "start_val.xlsx"
CONTINUOUS_VARIABLES = {"Age"}

CATEGORICAL_GROUPS = {
    "Education": [
        "Education1",
        "Education2",
        "Education3",
        "Education4",
        "Education5",
    ],
    "ADL": [
        "ADL2",
        "ADL3",
        "ADL4",
    ],
}

EDUCATION_OPTIONS = {
    "Illiterate": "Education1",
    "Semi-literate": "Education1",
    "Primary": "Education2",
    "Middle": "Education3",
    "High": "Education4",
    "Vocational": "Education4",
    "College or above": "Education5",
}

ADL_OPTIONS = {
    "Independent": None,
    "Mild": "ADL2",
    "Moderate": "ADL3",
    "Complete": "ADL4",
}

VARIABLE_LABELS = {
    "Age": "Age",
    "Sex": "Sex",
    "marital_status": "Marital status",
    "SRH": "Self-rated health",
    "CMM_counts2": "Multimorbidity count",
    "BMI": "BMI",
    "SP": "Systolic blood pressure (mmHg)",
    "DP": "Diastolic blood pressure (mmHg)",
    "hb": "Haemoglobin (g/dL)",
    "wbc": "White blood cell count (10^9/L)",
    "plt": "Platelet count (10^9/L)",
    "fbg": "Fasting blood glucose (mmol/L)",
    "scr": "Serum creatinine (µmol/L)",
    "tc": "Total cholesterol (mmol/L)",
    "tg": "Triglycerides",
    "ldl": "LDL cholesterol",
    "ldl-c": "LDL-C",
    "hdl": "HDL cholesterol (mmol/L)",
    "bun": "Blood urea nitrogen (mmol/L)",
    "smoking_status3": "Smoking status",
}

PHYSICAL_VARIABLES = {
    "BMI",
    "SP",
}

MEASUREMENT_VARIABLES = {
    "DP",
    "hb",
    "wbc",
    "plt",
    "fbg",
    "scr",
    "tc",
    "tg",
    "ldl",
    "ldl-c",
    "hdl",
    "bun",
}

LABORATORY_DISPLAY_ORDER = [
    "hb",
    "fbg",
    "scr",
    "bun",
    "wbc",
    "plt",
    "ldl-c",
    "hdl",
    "DP",
    "tc",
    "tg",
    "ldl",
]

def clean_dataframe(df):
    df = df.copy()
    df.columns = [
        str(col).strip()
        for col in df.columns
    ]

    for col in df.columns:
        if df[col].dtype == object:
            df[col] = (
                df[col]
                .astype(str)
                .str.strip()
            )

    return df

@st.cache_data
def load_model():
    coef_df = pd.read_excel(COEF_FILE)
    # Center_value已经是beta*模型参考值，不能改用mean或再次乘beta
    coef_df = coef_df.rename(columns={"coefficient": "Coefficient", "Center_value": "center_value"})
    coef_df["Variable"] = coef_df["Variable"].str.strip()
    for col in ["Coefficient", "center_value"]:
        coef_df[col] = pd.to_numeric(coef_df[col], errors="raise")
    if coef_df["Variable"].duplicated().any():
        raise ValueError("Duplicate model terms in coefficient file.")
    starts = pd.read_excel(START_FILE).set_index("Variable")["Start"].to_dict()
    range_df = pd.read_excel(RANGE_FILE).rename(columns={
        "var_name": "Variable", "low_range": "Low", "high_range": "High"})
    range_df["var_name2"] = range_df["Variable"].map(VARIABLE_LABELS)
    range_df["start_value"] = range_df["Variable"].map(starts)
    range_df["start_value"] = pd.to_numeric(range_df["start_value"], errors="coerce")
    # 年龄、身高、体重及分类默认值也读取start_val
    coef_df.attrs["starts"] = starts
    base = pd.read_excel(BASE_SUR_FILE).set_index("time")["rate"]
    coef_df.attrs["baseline_survival"] = {int(t): float(v) for t,v in base.items()}
    cutoff = float(pd.read_excel(CUT_FILE)["quantiles_train"].iloc[0])
    return coef_df, range_df, cutoff


def mortality_risks(score, baseline_survival):
    result = {}
    for year in (3, 5):
        s0 = baseline_survival[year]
        if not 0 < s0 <= 1:
            raise ValueError("Baseline survival must be in (0, 1].")
        log_h = math.log(-math.log(s0)) + score if s0 < 1 else -math.inf
        result[year] = 1.0 if log_h > 700 else -math.expm1(-math.exp(log_h))
    return result

def get_range_row(variable, range_df):
    rows = range_df.loc[
        range_df["Variable"].eq(variable)
    ]

    if rows.empty:
        return None

    return rows.iloc[0]

def get_model_variables(coef_df):
    return set(
        coef_df["Variable"]
        .astype(str)
        .str.strip()
    )

def get_display_name(variable, range_df):
    row = get_range_row(
        variable,
        range_df,
    )

    if row is not None and pd.notna(
        row["var_name2"]
    ):
        name = str(
            row["var_name2"]
        ).strip()

        if name and name.lower() != "nan":
            return name

    return VARIABLE_LABELS.get(
        variable,
        variable,
    )

def get_default_value(variable, range_df):
    row = get_range_row(
        variable,
        range_df,
    )

    if row is None or pd.isna(
        row["start_value"]
    ):
        return 0.0

    return float(
        row["start_value"]
    )

def get_user_inputs(coef_df, range_df):
    raw = {}
    starts = coef_df.attrs["starts"]
    model_vars = get_model_variables(
        coef_df
    )

    # 页面内显示的主标题
    st.markdown(
        f"# ❤️ {APP_TITLE}"
    )

    st.subheader(
        "Demographic characteristics"
    )

    demo = st.columns(4)

    with demo[0]:
        if "Age" in model_vars:
            raw["Age"] = float(
                st.number_input(
                    "Age (years)",
                    min_value=65,
                    max_value=105,
                    value=int(float(starts["Age"])),
                    step=1,
                )
            )
        else:
            raw["Age"] = 70.0

    with demo[1]:
        sex = st.selectbox(
            "Sex",
            [
                "Female",
                "Male",
            ],
            index=["Female", "Male"].index(str(starts["Sex"])),
        )

        raw["Sex"] = (
            int(sex == "Male")
            if "Sex" in model_vars
            else 0
        )

    with demo[2]:
        education = st.selectbox(
            "Education",
            list(EDUCATION_OPTIONS),
            index={"primary": 2, "middle": 3, "high_vocation": 4, "college_above": 6}.get(str(starts["Education"]), 0),
        )

        for variable in CATEGORICAL_GROUPS[
            "Education"
        ]:
            raw[variable] = 0

        selected = EDUCATION_OPTIONS[
            education
        ]

        if selected in model_vars:
            raw[selected] = 1

        raw["_education_label"] = education

    with demo[3]:
        marital = st.selectbox(
            "Marital status",
            [
                "Partnered",
                "Unpartnered",
            ],
            index=int(str(starts["marital_status"]) != "partnered"),
        )

        raw["marital_status"] = (
            int(marital == "Unpartnered")
            if "marital_status" in model_vars
            else 0
        )

        raw["_marital_label"] = marital

    st.subheader(
        "Health behaviors and functional status"
    )

    health = st.columns(3)

    with health[0]:
        smoking = st.selectbox(
            "Smoking status",
            [
                "Never-smoker",
                "Ex-smoker",
                "Current smoker",
            ],
            index={"never": 0, "ex": 1, "smoker": 2}[str(starts["smoking_status"])],
        )

        raw["smoking_status3"] = (
            int(
                smoking == "Current smoker"
            )
            if "smoking_status3"
            in model_vars
            else 0
        )

        raw["smoking_status2"] = int(smoking == "Ex-smoker")
        raw["_smoking_label"] = smoking

    with health[1]:
        adl = st.selectbox(
            "ADL",
            list(ADL_OPTIONS),
            index=["independent", "mild", "moderate", "complete"].index(str(starts["ADL"])),
        )

        for variable in CATEGORICAL_GROUPS[
            "ADL"
        ]:
            raw[variable] = 0

        selected = ADL_OPTIONS[adl]

        if selected in model_vars:
            raw[selected] = 1

        raw["_adl_label"] = adl

    with health[2]:
        srh = st.selectbox(
            "Self-rated health",
            [
                "Optimal",
                "Suboptimal",
            ],
            index=int(str(starts["SRH"]) != "Optimal"),
        )

        raw["SRH"] = (
            int(srh == "Suboptimal")
            if "SRH" in model_vars
            else 0
        )

        raw["_srh_label"] = srh

    st.subheader(
        "Cardiometabolic conditions"
    )

    conditions = st.columns(5)

    labels = [
        "Hypertension",
        "Diabetes",
        "Stroke",
        "Heart disease",
    ]

    selected_conditions = []

    for index, label in enumerate(labels):
        with conditions[index]:
            value = st.selectbox(
                label,
                [
                    "No",
                    "Yes",
                ],
                key=f"condition_{index}",
            )

            selected_conditions.append(
                value == "Yes"
            )

    condition_count = int(
        sum(selected_conditions)
    )

    with conditions[4]:
        st.metric(
            "Multimorbidity count",
            condition_count,
        )

    if condition_count < 2:
        st.error(
            "The multimorbidity count must be at least 2. "
            "Please select at least two cardiometabolic conditions."
        )

    raw["CMM_counts3"] = int(condition_count == 3)
    raw["CMM_counts4"] = int(condition_count == 4)

    raw["_condition_count"] = condition_count

    st.subheader(
        "Physical examination"
    )

    physical = st.columns(4)

    with physical[0]:
        height = st.number_input(
            "Height (cm)",
            min_value=50.0,
            max_value=250.0,
            value=float(starts["Height"]),
            step=0.01,
            format="%.2f",
        )

    with physical[1]:
        weight = st.number_input(
            "Weight (kg)",
            min_value=20.0,
            max_value=250.0,
            value=float(starts["Weight"]),
            step=0.01,
            format="%.2f",
        )

    bmi = float(
        weight
        / ((height / 100.0) ** 2)
    )

    if "BMI" in model_vars:
        raw["BMI"] = bmi

    with physical[2]:
        st.metric(
            "BMI",
            f"{bmi:.2f}",
        )

    if "SP" in model_vars:
        with physical[3]:
            raw["SP"] = float(
                st.number_input(
                    get_display_name(
                        "SP",
                        range_df,
                    ),
                    min_value=0,
                    max_value=300,
                    value=int(
                        round(
                            get_default_value(
                                "SP",
                                range_df,
                            )
                        )
                    ),
                    step=1,
                )
            )

    laboratory_vars = [
        variable
        for variable in LABORATORY_DISPLAY_ORDER
        if variable in model_vars
        and variable in MEASUREMENT_VARIABLES
        and variable not in PHYSICAL_VARIABLES
    ]

    remaining_laboratory_vars = [
        variable
        for variable in coef_df["Variable"]
        if variable in MEASUREMENT_VARIABLES
        and variable not in PHYSICAL_VARIABLES
        and variable not in laboratory_vars
    ]

    laboratory_vars.extend(
        remaining_laboratory_vars
    )

    if laboratory_vars:
        st.subheader(
            "Blood pressure and laboratory measurements"
        )

        lab_columns = st.columns(
            min(4, len(laboratory_vars))
        )

        for index, variable in enumerate(
            laboratory_vars
        ):
            with lab_columns[index % len(lab_columns)]:
                raw[variable] = float(
                    st.number_input(
                        get_display_name(
                            variable,
                            range_df,
                        ),
                        min_value=0.0,
                        value=get_default_value(
                            variable,
                            range_df,
                        ),
                        step=0.01,
                        format="%.2f",
                    )
                )

    return raw, condition_count

def calculate_score(raw, coef_df, range_df):
    score = 0.0
    details = []
    processed = set()

    coefficient_map = coef_df.set_index(
        "Variable"
    )

    def contribution_for(variable):
        if variable not in coefficient_map.index:
            return 0.0, ""

        coefficient = float(
            coefficient_map.loc[
                variable,
                "Coefficient",
            ]
        )

        center = float(
            coefficient_map.loc[
                variable,
                "center_value",
            ]
        )

        value = float(raw[variable])

        range_row = get_range_row(
            variable,
            range_df,
        )

        if variable in CONTINUOUS_VARIABLES:
            model_value = value
            condition = (
                f"{value:.0f} years"
            )

        elif range_row is not None:
            low = range_row["Low"]
            high = range_row["High"]

            if pd.notna(low) and value < float(low):
                model_value = 1.0
                condition = (
                    f"{value:.2f} "
                    f"(< {float(low):.2f})"
                )

            elif pd.notna(high) and value > float(high):
                model_value = 1.0
                condition = (
                    f"{value:.2f} "
                    f"(> {float(high):.2f})"
                )

            else:
                model_value = 0.0
                condition = ""

        else:
            model_value = float(
                value == 1.0
            )

            condition = (
                "present"
                if model_value
                else "absent"
            )

        return (
            coefficient * model_value - center,
            condition,
        )

    for group_name, variables in (
        CATEGORICAL_GROUPS.items()
    ):
        included = [
            variable
            for variable in variables
            if variable in coefficient_map.index
        ]

        if not included:
            continue

        group_score = 0.0

        for variable in included:
            contribution, _ = (
                contribution_for(variable)
            )

            group_score += contribution
            processed.add(variable)

        score += group_score

        if group_score > 0:
            label_key = (
                f"_{group_name.lower()}_label"
            )

            label = raw.get(
                label_key,
                "Unknown",
            )

            details.append(
                {
                    "Risk indicator": (
                        f"{group_name}: {label}"
                    ),
                    "Contribution": group_score,
                }
            )

    for variable in coef_df["Variable"]:
        if variable in processed:
            continue

        contribution, condition = (
            contribution_for(variable)
        )

        score += contribution

        if contribution <= 0:
            continue

        if variable == "Age":
            name = (
                f"Age: "
                f"{raw.get('Age', 0):.0f} years"
            )

        elif variable in {"CMM_counts3", "CMM_counts4"}:
            name = (
                f"Multimorbidity count: {raw['_condition_count']}"
            )

        elif variable in {"smoking_status2", "smoking_status3"}:
            name = (
                "Smoking status: "
                f"{raw.get('_smoking_label', 'Current smoker')}"
            )

        elif variable == "marital_status":
            name = (
                "Marital status: "
                f"{raw.get('_marital_label', 'Unpartnered')}"
            )

        elif variable == "Sex":
            name = (
                "Sex: "
                f"{'Male' if raw.get('Sex', 0) else 'Female'}"
            )

        elif variable == "SRH":
            name = (
                "Self-rated health: "
                f"{raw.get('_srh_label', 'Suboptimal')}"
            )

        elif condition:
            name = (
                f"{get_display_name(variable, range_df)}: "
                f"{condition}"
            )

        else:
            name = (
                f"{get_display_name(variable, range_df)}: "
                "present"
            )

        details.append(
            {
                "Risk indicator": name,
                "Contribution": contribution,
            }
        )

    details_df = pd.DataFrame(details)

    if not details_df.empty:
        details_df = details_df.sort_values(
            "Contribution",
            ascending=False,
        ).reset_index(drop=True)

    return score, details_df

def render_result_cards(score, threshold):
    low_risk = score <= threshold

    risk_label = (
        "Low risk"
        if low_risk
        else "High risk"
    )

    if low_risk:
        color = "#1D4ED8"
        background = "#EFF6FF"
        border = "#3B82F6"
    else:
        color = "#B91C1C"
        background = "#FEF2F2"
        border = "#EF4444"

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            f"""
            <div style="background:#F8FAFC;border:1px solid #CBD5E1;
                        border-radius:8px;padding:16px;text-align:center;
                        min-height:112px;">
                <div style="font-size:16px;color:#475569;">
                    Risk score
                </div>
                <div style="font-size:30px;font-weight:700;
                            color:#0F172A;margin-top:6px;">
                    {score:.4f}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            f"""
            <div style="background:{background};border:1px solid {border};
                        border-radius:8px;padding:16px;text-align:center;
                        min-height:112px;">
                <div style="font-size:16px;color:{color};">
                    Risk category
                </div>
                <div style="font-size:30px;font-weight:700;
                            color:{color};margin-top:6px;">
                    {risk_label}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.caption(
        "Risk assessment is classified into two categories: "
        f"low risk (<={threshold:.2f}) and "
        f"high risk (>{threshold:.2f}). "
        f"The cutoff {threshold:.4f} represents the 90th percentile of the risk score "
        "among older adults with cardiometabolic multimorbidity in Shenzhen."
    )

def render_contribution_chart(detail_df):
    plot_df = detail_df.sort_values(
        "Contribution",
        ascending=True,
    ).copy()

    labels = [
        (
            f"+{value:.4f}"
            if value >= 0
            else f"{value:.4f}"
        )
        for value in plot_df["Contribution"]
    ]

    colors = [
        "#DC2626"
        if value > 0
        else "#2563EB"
        for value in plot_df["Contribution"]
    ]

    figure_height = max(
        260,
        min(
            720,
            100 + len(plot_df) * 48,
        ),
    )

    max_contribution = float(
        plot_df["Contribution"].max()
    )

    right_margin = max(
        0.05,
        max_contribution * 0.20,
    )

    fig = go.Figure(
        go.Bar(
            x=plot_df["Contribution"],
            y=plot_df["Risk indicator"],
            orientation="h",
            width=0.42,
            marker_color=colors,
            text=labels,
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Contribution: %{x:.4f}"
                "<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        height=figure_height,
        margin=dict(
            l=240,
            r=100,
            t=15,
            b=45,
        ),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        showlegend=False,
        bargap=0.45,
        font=dict(
            family="Arial, sans-serif",
            size=13,
            color="#0F172A",
        ),
        xaxis=dict(
            title="Contribution to risk score",
            range=[
                0,
                max_contribution + right_margin,
            ],
            showgrid=True,
            gridcolor="#E2E8F0",
            zeroline=True,
            zerolinecolor="#94A3B8",
            linecolor="#94A3B8",
            fixedrange=True,
        ),
        yaxis=dict(
            title=None,
            showgrid=False,
            linecolor="#94A3B8",
            categoryorder="array",
            categoryarray=plot_df[
                "Risk indicator"
            ].tolist(),
            tickfont=dict(size=13),
            fixedrange=True,
        ),
    )

    st.caption("Positive contributions only, on the log-hazard scale relative to the model reference. Negative contributions are omitted; displayed bars do not sum to the total score.")
    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "displayModeBar": False,
            "responsive": True,
        },
    )

def main():
    coef_df, range_df, risk_cut = load_model()

    raw, condition_count = get_user_inputs(
        coef_df,
        range_df,
    )

    st.divider()

    if st.button(
        "Calculate risk",
        type="primary",
        use_container_width=True,
        disabled=condition_count < 2,
    ):
        score, detail_df = calculate_score(
            raw,
            coef_df,
            range_df,
        )

        st.subheader(
            "Prediction result"
        )

        render_result_cards(
            score,
            risk_cut,
        )

        risks = mortality_risks(score, coef_df.attrs["baseline_survival"])
        r3, r5 = st.columns(2)
        r3.metric("3-year mortality risk", f"{risks[3]:.1%}")
        r5.metric("5-year mortality risk", f"{risks[5]:.1%}")

        st.divider()

        st.subheader(
            "Positive contributions to the risk score"
        )

        if detail_df.empty:
            st.info(
                "No risk-increasing indicators were identified."
            )
        else:
            render_contribution_chart(
                detail_df
            )

    st.divider()

    st.caption(
        "The calculated risk score and risk category are for reference only "
        "and should not be used as the basis for clinical decision-making."
    )

if __name__ == "__main__":
    main()