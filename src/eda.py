from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# استيراد دوال تحميل البيانات النظيفة وهندسة الميزات من ملفات المشروع
from src.data import load_data
from features import add_features

# تحديد مسارات حفظ الرسومات وملف الملخص النصي
FIGURES_DIR = Path("reports/figures")
SUMMARY_PATH = Path("reports/eda_summary.md")


def setup_style() -> None:
    """ضبط التنسيق العام ودقة الرسومات البيانية."""
    sns.set_theme(style="whitegrid", palette="Set2")
    plt.rcParams["figure.dpi"] = 120      # دقة العرض
    plt.rcParams["savefig.dpi"] = 300     # دقة الحفظ عالية للطباعة والتقرير


def plot_churn_distribution(df: pd.DataFrame) -> None:
    """رسم توزيع عمود الهدف (Churn) لتوضيح عدم توازن الفئات."""
    # حساب عدد العملاء في كل فئة (0: مستمر، 1: غادر)
    counts = df["Churn"].value_counts().sort_index()
    # تحويل الأعداد إلى نسب مئوية
    rates = counts / len(df) * 100

    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars = ax.bar(
        ["No Churn (0)", "Churn (1)"],
        counts.values,
        color=["#4c9f70", "#d9534f"],
    )
    ax.set_title("Customer Churn Distribution", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Customers")

    # كتابة العدد والنسبة المئوية فوق كل عمود
    for bar, count, rate in zip(bars, counts.values, rates.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 80,
            f"{count}\n({rate:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    # ترك هامش إضافي أعلى الأعمدة حتى لا ينقص النص
    ax.set_ylim(0, counts.max() * 1.18)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "01_churn_distribution.png")
    plt.close(fig)  # إغلاق الرسم لتحرير الذاكرة


def plot_numerical_vs_churn(df: pd.DataFrame) -> None:
    """مقارنة توزيع الميزات الرقمية بين العملاء المستمرين والمغادرين باستخدام Boxplot."""
    # اختيار الأعمدة الرقمية الموجودة فعلياً في الجدول لتجنب أي خطأ KeyError
    num_cols = [
        c for c in ["tenure", "MonthlyCharges", "TotalCharges", "avg_monthly_spend"]
        if c in df.columns
    ]
    if not num_cols:
        return

    # إنشاء شبكة رسومات 2x2
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    for ax, col in zip(axes, num_cols):
        sns.boxplot(
            data=df,
            x="Churn",
            y=col,
            hue="Churn",
            legend=False,
            palette={0: "#4c9f70", 1: "#d9534f"},
            ax=ax,
        )
        ax.set_title(f"{col} vs Churn", fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["No Churn (0)", "Churn (1)"])
        ax.set_xlabel("")

    # إخفاء أي خانة فارغة في الشبكة إذا كان عدد الأعمدة أقل من 4
    for ax in axes[len(num_cols):]:
        ax.set_visible(False)

    plt.suptitle("Numerical Features by Churn Status", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "02_numerical_vs_churn.png", bbox_inches="tight")
    plt.close(fig)


def plot_categorical_churn_rates(df: pd.DataFrame) -> None:
    """رسم نسبة تسرب العملاء (%) لكل فئة من الميزات النصية والميزات الهندسية."""
    cat_cols = [
        c for c in [
            "Contract", "InternetService", "PaymentMethod",
            "tenure_group", "is_autopay", "has_family", "is_vip", "num_services",
        ]
        if c in df.columns
    ]
    if not cat_cols:
        return

    # حساب عدد الصفوف المطلوبة لعرض رسمتين في كل صف
    n_cols = 2
    n_rows = (len(cat_cols) + 1) // 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 4.2 * n_rows))
    axes = axes.flatten()

    for ax, col in zip(axes, cat_cols):
        # متوسط عمود Churn (0/1) يعطي مباشرة نسبة التسرب لكل فئة، ونرتبها تنازلياً
        rates = df.groupby(col, observed=False)["Churn"].mean().mul(100).sort_values(ascending=False)
        sns.barplot(x=rates.index.astype(str), y=rates.values, color="#e07a5f", ax=ax)
        ax.set_title(f"Churn Rate (%) by {col}", fontsize=11, fontweight="bold")
        ax.set_ylabel("Churn Rate (%)")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=20)

        # إضافة النسبة المئوية فوق كل عمود
        for p in ax.patches:
            h = p.get_height()
            ax.text(
                p.get_x() + p.get_width() / 2,
                h + 1,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_ylim(0, max(rates.values.max() * 1.18, 10))

    # إخفاء أي خانة إضافية غير مستخدمة في الشبكة
    for ax in axes[len(cat_cols):]:
        ax.set_visible(False)

    plt.suptitle("Churn Rate Across Key Categorical & Engineered Features", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "03_categorical_vs_churn.png", bbox_inches="tight")
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """رسم مصفوفة الارتباط (Correlation Heatmap) بين الأعمدة الرقمية وعمود Churn."""
    # اختيار الأعمدة الرقمية فقط لأن معامل الارتباط لا يعمل على النصوص
    num_df = df.select_dtypes(include="number")
    if num_df.shape[1] < 2:
        return

    corr = num_df.corr()
    fig, ax = plt.subplots(figsize=(10, 7.5))
    # center=0 يجعل اللون الأبيض للصفر، والأحمر للارتباط الموجب، والأزرق للسالب
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5, ax=ax)
    ax.set_title("Correlation Heatmap (Numerical Features & Churn)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "04_correlation_heatmap.png")
    plt.close(fig)


def save_summary(df: pd.DataFrame) -> None:
    """إنشاء وحفظ ملف ملخص Markdown بالأرقام والنتائج الرئيسية للاستخدام في التقرير."""
    rows, cols = df.shape
    missing_total = int(df.isna().sum().sum())
    # ملاحظة: قد تظهر صفوف مكررة بعد حذف customerID لتشابه خصائص بعض العملاء
    dup_total = int(df.duplicated().sum())
    churn_rate = df["Churn"].mean() * 100
    churn_counts = df["Churn"].value_counts().sort_index()

    lines = [
        "# EDA Summary — Telco Customer Churn",
        "",
        "## Dataset Overview",
        f"- **Rows:** {rows}",
        f"- **Columns (after feature engineering):** {cols}",
        f"- **Missing values:** {missing_total}",
        f"- **Duplicate rows:** {dup_total}",
        f"- **No Churn (0):** {int(churn_counts.get(0, 0))} ({100 - churn_rate:.1f}%)",
        f"- **Churn (1):** {int(churn_counts.get(1, 0))} ({churn_rate:.1f}%)",
        "",
        "## Key Churn Rate Insights",
    ]

    # استخراج أعلى وأقل فئة في نسبة التسرب لكل ميزة مهمة
    for col in ["Contract", "InternetService", "PaymentMethod", "tenure_group", "is_autopay", "has_family", "is_vip"]:
        if col in df.columns:
            rates = df.groupby(col, observed=False)["Churn"].mean().mul(100).sort_values(ascending=False)
            top_cat, top_val = rates.index[0], rates.iloc[0]
            low_cat, low_val = rates.index[-1], rates.iloc[-1]
            lines.append(
                f"- **{col}:** Highest churn in `{top_cat}` ({top_val:.1f}%), lowest in `{low_cat}` ({low_val:.1f}%)."
            )

    lines.extend([
        "",
        "## Generated Figures",
        "- `reports/figures/01_churn_distribution.png`",
        "- `reports/figures/02_numerical_vs_churn.png`",
        "- `reports/figures/03_categorical_vs_churn.png`",
        "- `reports/figures/04_correlation_heatmap.png`",
    ])

    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text("\n".join(lines), encoding="utf-8")


def run_eda() -> None:
    """الدالة الرئيسية التي تنفذ كل خطوات التحليل الاستكشافي بالترتيب."""
    setup_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)  # إنشاء مجلد الصور إذا لم يكن موجوداً

    # تحميل البيانات النظيفة وإضافة الميزات الهندسية
    df = add_features(load_data())

    # طباعة ملخص سريع في الطرفية (Terminal)
    print("\n--- EDA Summary ---")
    print(f"Shape: {df.shape}")
    print(f"Missing values: {int(df.isna().sum().sum())}")
    print(f"Churn rate: {df['Churn'].mean() * 100:.2f}%")

    # توليد وحفظ الرسومات الأربع وملف الملخص
    plot_churn_distribution(df)
    plot_numerical_vs_churn(df)
    plot_categorical_churn_rates(df)
    plot_correlation_heatmap(df)
    save_summary(df)

    print(f"\nSaved figures to: {FIGURES_DIR}")
    print(f"Saved summary to: {SUMMARY_PATH}")


# تشغيل الدالة الرئيسية عند تنفيذ الملف مباشرة عبر: python -m src.eda
if __name__ == "__main__":
    run_eda()