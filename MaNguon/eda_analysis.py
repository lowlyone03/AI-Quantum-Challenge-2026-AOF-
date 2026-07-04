#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
EDA — Exploratory Data Analysis cho phát hiện gian lận BCTC BĐS Việt Nam

Đề tài: AI-Quantum Challenge 2026 — Nhóm A
Mục đích: Phân tích khám phá dữ liệu đặc trưng (features) đã tính từ BCTC
           30 doanh nghiệp BĐS niêm yết tại Việt Nam.

Đầu vào:
    - calculated_features_full.csv  (91 dòng × ~37 cột, project root)
    - labels.csv                    (do A1 cung cấp — ticker, year, label, source)

Đầu ra:
    - Các biểu đồ EDA lưu vào KetQua/EDA/
    - Báo cáo tổng hợp in ra console

Cách chạy:
    python MaNguon/eda_analysis.py              # EDA đầy đủ (cần labels.csv)
    python MaNguon/eda_analysis.py --no-labels  # EDA không nhãn (chạy ngay được)

Phụ thuộc: pandas, numpy, matplotlib, seaborn, scipy
"""

import os
import sys
import argparse
import warnings

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")

# ============================================================================
# CẤU HÌNH CHUNG
# ============================================================================

# Đường dẫn gốc dự án (script nằm trong MaNguon/, lùi 1 cấp)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# Đường dẫn file dữ liệu
FEATURES_PATH = os.path.join(PROJECT_ROOT, "calculated_features_full.csv")
LABELS_PATH = os.path.join(PROJECT_ROOT, "labels.csv")

# Thư mục lưu kết quả
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "KetQua", "EDA")

# 8 đặc trưng quan trọng nhất để phân tích chi tiết
KEY_FEATURES = [
    "M_Score", "Z_Score", "OCF_to_NetIncome", "Inventory_Ratio",
    "Debt_to_Equity", "ROA", "ROE", "Interest_Coverage",
]

# Top 5 đặc trưng cho pairplot
TOP5_FEATURES = ["M_Score", "Z_Score", "OCF_to_NetIncome", "Debt_to_Equity", "ROA"]

# Nhãn tiếng Việt cho label
LABEL_NAMES = {0: "Bình thường", 1: "Cờ vàng", 2: "Cờ đỏ"}

# Màu sắc cho từng nhóm nhãn
LABEL_COLORS = {0: "#2ecc71", 1: "#f39c12", 2: "#e74c3c"}

# Cột metadata (không phải đặc trưng số)
META_COLS = {"ticker", "year", "year_idx", "Z_Zone", "M_Score_Flag", "label", "source"}

# Cột placeholder (toàn NaN — chưa có dữ liệu)
PLACEHOLDER_COLS = {"Bond_Ratio", "Capitalized_Interest_Ratio"}


# ============================================================================
# THIẾT LẬP FONT & STYLE CHO BIỂU ĐỒ
# ============================================================================

def setup_plot_style():
    """Cấu hình matplotlib/seaborn cho hiển thị tiếng Việt trên Windows."""
    # Sử dụng Segoe UI — font mặc định Windows, hỗ trợ Unicode tốt
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
        "axes.unicode_minus": False,        # Hiển thị dấu trừ đúng
        "figure.dpi": 120,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "figure.figsize": (14, 8),
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })
    sns.set_style("whitegrid")
    sns.set_context("notebook", font_scale=1.05)


# ============================================================================
# 1. TẢI DỮ LIỆU
# ============================================================================

def load_features(path: str) -> pd.DataFrame:
    """Tải file đặc trưng đã tính sẵn."""
    if not os.path.exists(path):
        print(f"❌ KHÔNG TÌM THẤY FILE ĐẶC TRƯNG: {path}")
        print("   Hãy chạy feature_engineering.py trước để tạo file này.")
        sys.exit(1)

    df = pd.read_csv(path)
    print(f"✅ Đã tải features: {df.shape[0]} dòng × {df.shape[1]} cột")
    print(f"   Số DN: {df['ticker'].nunique()}")
    if "year" in df.columns:
        print(f"   Năm: {int(df['year'].min())} → {int(df['year'].max())}")
    return df


def load_labels(path: str) -> pd.DataFrame:
    """Tải file nhãn từ A1. Trả None nếu chưa có."""
    if not os.path.exists(path):
        print(f"⚠️  CHƯA CÓ FILE NHÃN: {path}")
        print("   A1 chưa cung cấp labels.csv. Chạy với --no-labels để EDA không nhãn.")
        print("   Schema mong đợi: ticker, year, label (0/1/2), source")
        return None

    df = pd.read_csv(path)
    # Kiểm tra cột bắt buộc
    required = {"ticker", "year", "label"}
    missing = required - set(df.columns)
    if missing:
        print(f"❌ File labels.csv thiếu cột: {missing}")
        sys.exit(1)

    # Loại bỏ dòng chưa gán nhãn (label = NaN)
    before = len(df)
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    if len(df) == 0:
        print("⚠️  File labels.csv tồn tại nhưng chưa có dòng nào được gán nhãn!")
        return None

    dropped = before - len(df)
    print(f"✅ Đã tải labels: {len(df)} dòng có nhãn (bỏ {dropped} dòng chưa gán)")
    print(f"   Phân bổ: {dict(df['label'].value_counts().sort_index())}")
    return df


def merge_data(features: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Ghép features + labels theo (ticker, year)."""
    df = features.merge(labels[["ticker", "year", "label", "source"]],
                        on=["ticker", "year"], how="inner")
    print(f"✅ Sau merge: {len(df)} dòng (matched cả features và labels)")

    # Cảnh báo nếu mất nhiều dòng
    lost = len(features) - len(df)
    if lost > 0:
        print(f"   ⚠️ {lost} dòng features không có nhãn tương ứng")

    return df


def get_numeric_features(df: pd.DataFrame) -> list:
    """Lấy danh sách cột đặc trưng số (loại bỏ metadata + placeholder)."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in numeric_cols
            if c not in META_COLS and c not in PLACEHOLDER_COLS]


# ============================================================================
# 2. TẠO THƯ MỤC KẾT QUẢ
# ============================================================================

def ensure_output_dir():
    """Tạo thư mục KetQua/EDA/ nếu chưa tồn tại."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"📁 Thư mục lưu kết quả: {OUTPUT_DIR}")


# ============================================================================
# 3. PHÂN BỔ NHÃN (Label Distribution)
# ============================================================================

def plot_label_distribution(df: pd.DataFrame):
    """Biểu đồ cột phân bổ nhãn (0/1/2)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # --- Biểu đồ cột ---
    counts = df["label"].value_counts().sort_index()
    colors = [LABEL_COLORS.get(i, "#95a5a6") for i in counts.index]
    bars = axes[0].bar(counts.index, counts.values, color=colors, edgecolor="white",
                       linewidth=1.2, width=0.6)
    for bar, val in zip(bars, counts.values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                     str(val), ha="center", va="bottom", fontweight="bold", fontsize=12)
    axes[0].set_xlabel("Nhãn (Label)")
    axes[0].set_ylabel("Số lượng")
    axes[0].set_title("Phân bổ nhãn trong dataset")
    axes[0].set_xticks(counts.index)
    axes[0].set_xticklabels([f"{i} - {LABEL_NAMES.get(i, '?')}" for i in counts.index])

    # --- Biểu đồ tròn ---
    labels_pie = [f"{LABEL_NAMES.get(i, '?')}\n({v})" for i, v in zip(counts.index, counts.values)]
    wedges, texts, autotexts = axes[1].pie(
        counts.values, labels=labels_pie, colors=colors,
        autopct="%1.1f%%", startangle=90,
        textprops={"fontsize": 10}, pctdistance=0.75,
    )
    for t in autotexts:
        t.set_fontweight("bold")
    axes[1].set_title("Tỷ lệ phần trăm theo nhãn")

    fig.suptitle("PHÂN BỔ NHÃN — Gian lận BCTC BĐS Việt Nam", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    path = os.path.join(OUTPUT_DIR, "01_label_distribution.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"   💾 Đã lưu: {path}")


# ============================================================================
# 4. BOXPLOT — 8 ĐẶC TRƯNG QUAN TRỌNG THEO NHÓM NHÃN
# ============================================================================

def plot_key_features_boxplot(df: pd.DataFrame):
    """Boxplot so sánh 8 đặc trưng quan trọng giữa các nhóm nhãn."""
    available = [f for f in KEY_FEATURES if f in df.columns]
    n = len(available)
    if n == 0:
        print("   ⚠️ Không tìm thấy đặc trưng quan trọng nào trong dataset!")
        return

    nrows = (n + 3) // 4  # Chia thành lưới 4 cột
    ncols = min(n, 4)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 5 * nrows))
    if n == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    palette = LABEL_COLORS

    for i, feat in enumerate(available):
        ax = axes[i]
        sns.boxplot(data=df, x="label", y=feat, ax=ax,
                    palette=palette, width=0.5, fliersize=4,
                    linewidth=1.2)
        ax.set_title(feat, fontweight="bold")
        ax.set_xlabel("Nhãn")
        ax.set_ylabel("")
        # Thêm tên nhãn tiếng Việt dưới trục x
        ax.set_xticklabels([LABEL_NAMES.get(int(t.get_text()), t.get_text())
                            for t in ax.get_xticklabels()])

    # Ẩn axes thừa
    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("SO SÁNH 8 ĐẶC TRƯNG QUAN TRỌNG GIỮA CÁC NHÓM NHÃN",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    path = os.path.join(OUTPUT_DIR, "02_key_features_boxplot.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"   💾 Đã lưu: {path}")


# ============================================================================
# 5. CORRELATION HEATMAP — TẤT CẢ ĐẶC TRƯNG SỐ
# ============================================================================

def plot_correlation_heatmap(df: pd.DataFrame, suffix: str = ""):
    """Ma trận tương quan (Spearman) cho tất cả đặc trưng số."""
    numeric_features = get_numeric_features(df)
    if len(numeric_features) < 2:
        print("   ⚠️ Không đủ đặc trưng số để vẽ heatmap!")
        return

    corr = df[numeric_features].corr(method="spearman")

    # Kích thước tỉ lệ với số cột
    size = max(12, len(numeric_features) * 0.55)
    fig, ax = plt.subplots(figsize=(size, size * 0.85))

    # Mask tam giác trên (tránh trùng lặp)
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, vmin=-1, vmax=1, square=True,
                linewidths=0.5, linecolor="white",
                annot_kws={"size": 7}, ax=ax,
                cbar_kws={"shrink": 0.8, "label": "Spearman ρ"})

    ax.set_title("MA TRẬN TƯƠNG QUAN SPEARMAN — TẤT CẢ ĐẶC TRƯNG",
                 fontsize=14, fontweight="bold", pad=20)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    filename = f"03_correlation_heatmap{suffix}.png"
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path)
    plt.close(fig)
    print(f"   💾 Đã lưu: {path}")

    # In ra các cặp tương quan cao (|ρ| > 0.7)
    print("\n   📊 Các cặp tương quan cao (|ρ| > 0.7):")
    pairs_found = False
    for i in range(len(corr)):
        for j in range(i + 1, len(corr)):
            val = corr.iloc[i, j]
            if abs(val) > 0.7:
                print(f"      {corr.index[i]:30s} ↔ {corr.columns[j]:30s} : ρ = {val:+.3f}")
                pairs_found = True
    if not pairs_found:
        print("      (Không có cặp nào có |ρ| > 0.7)")


# ============================================================================
# 6. HISTOGRAM — PHÂN PHỐI CÁC ĐẶC TRƯNG QUAN TRỌNG
# ============================================================================

def plot_distribution_histograms(df: pd.DataFrame, has_labels: bool = True):
    """Histogram phân phối của các đặc trưng quan trọng."""
    available = [f for f in KEY_FEATURES if f in df.columns]
    n = len(available)
    if n == 0:
        return

    nrows = (n + 3) // 4
    ncols = min(n, 4)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4 * nrows))
    if n == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for i, feat in enumerate(available):
        ax = axes[i]
        data = df[feat].dropna()

        if has_labels and "label" in df.columns:
            # Histogram phân tách theo nhãn
            for label_val in sorted(df["label"].unique()):
                subset = df.loc[df["label"] == label_val, feat].dropna()
                ax.hist(subset, bins=20, alpha=0.5,
                        label=LABEL_NAMES.get(label_val, str(label_val)),
                        color=LABEL_COLORS.get(label_val, "#95a5a6"),
                        edgecolor="white", linewidth=0.5)
            ax.legend(fontsize=8)
        else:
            # Histogram đơn (không nhãn)
            ax.hist(data, bins=25, color="#3498db", alpha=0.7,
                    edgecolor="white", linewidth=0.5)

        ax.set_title(feat, fontweight="bold")
        ax.axvline(data.median(), color="#e74c3c", linestyle="--",
                   linewidth=1, alpha=0.8, label=f"Median={data.median():.2f}")
        ax.set_ylabel("Tần suất")

    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    title = "PHÂN PHỐI CÁC ĐẶC TRƯNG QUAN TRỌNG"
    if has_labels:
        title += " (THEO NHÓM NHÃN)"
    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    suffix = "" if has_labels else "_no_labels"
    path = os.path.join(OUTPUT_DIR, f"04_distribution_histograms{suffix}.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"   💾 Đã lưu: {path}")


# ============================================================================
# 7. PAIRPLOT — TOP 5 ĐẶC TRƯNG (CÓ MÀU THEO NHÃN)
# ============================================================================

def plot_pairplot(df: pd.DataFrame):
    """Pairplot top 5 đặc trưng, tô màu theo nhãn."""
    available = [f for f in TOP5_FEATURES if f in df.columns]
    if len(available) < 2:
        print("   ⚠️ Không đủ đặc trưng cho pairplot!")
        return

    plot_df = df[available + ["label"]].dropna()
    plot_df["label"] = plot_df["label"].map(LABEL_NAMES)

    palette = {v: LABEL_COLORS[k] for k, v in LABEL_NAMES.items()
               if v in plot_df["label"].values}

    g = sns.pairplot(plot_df, hue="label", palette=palette,
                     diag_kind="kde", plot_kws={"alpha": 0.6, "s": 40},
                     height=2.5, aspect=1.1)
    g.fig.suptitle("PAIRPLOT — TOP 5 ĐẶC TRƯNG (MÀU THEO NHÃN)",
                   fontsize=14, fontweight="bold", y=1.02)

    path = os.path.join(OUTPUT_DIR, "05_pairplot_top5.png")
    g.savefig(path)
    plt.close(g.fig)
    print(f"   💾 Đã lưu: {path}")


# ============================================================================
# 8. KIỂM ĐỊNH THỐNG KÊ — MANN-WHITNEY U TEST
# ============================================================================

def run_statistical_tests(df: pd.DataFrame):
    """
    Kiểm định Mann-Whitney U giữa nhóm gian lận và không gian lận.

    So sánh nhóm 0 (bình thường) với nhóm 1+2 (cờ vàng + cờ đỏ).
    Mục đích: Xác định đặc trưng nào có sự khác biệt có ý nghĩa thống kê.
    """
    numeric_features = get_numeric_features(df)
    if not numeric_features:
        return

    # Nhóm: 0 = bình thường, 1+2 = bất thường (gộp lại vì sample nhỏ)
    clean = df[df["label"] == 0]
    flagged = df[df["label"].isin([1, 2])]

    if len(clean) < 3 or len(flagged) < 3:
        print("   ⚠️ Không đủ mẫu ở một nhóm để chạy Mann-Whitney U test!")
        print(f"      Bình thường: {len(clean)}, Bất thường: {len(flagged)}")
        return

    results = []
    for feat in numeric_features:
        x = clean[feat].dropna()
        y = flagged[feat].dropna()
        if len(x) < 3 or len(y) < 3:
            continue

        try:
            stat, pval = stats.mannwhitneyu(x, y, alternative="two-sided")
            # Effect size: rank-biserial correlation r = 1 - 2U/(n1*n2)
            r = 1 - (2 * stat) / (len(x) * len(y))
            results.append({
                "Đặc trưng": feat,
                "U-statistic": stat,
                "p-value": pval,
                "Effect size (r)": r,
                "Median (BT)": x.median(),
                "Median (BT*)": y.median(),
                "Có ý nghĩa (p<0.05)": "✅" if pval < 0.05 else "❌",
            })
        except Exception:
            continue

    if not results:
        print("   ⚠️ Không có đặc trưng nào đủ dữ liệu để kiểm định!")
        return

    results_df = pd.DataFrame(results).sort_values("p-value")

    print("\n" + "=" * 100)
    print("📊 KIỂM ĐỊNH MANN-WHITNEY U — Bình thường (0) vs Bất thường (1+2)")
    print("=" * 100)
    # Rename lại cột cho dễ đọc
    display_df = results_df.copy()
    display_df.columns = ["Đặc trưng", "U-stat", "p-value", "Effect r",
                          "Median (Clean)", "Median (Flag)", "Sig?"]
    print(display_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Đếm số đặc trưng có ý nghĩa
    sig_count = sum(1 for r in results if r["p-value"] < 0.05)
    print(f"\n   → {sig_count}/{len(results)} đặc trưng có sự khác biệt "
          f"có ý nghĩa thống kê (p < 0.05)")

    # Lưu kết quả ra CSV
    path = os.path.join(OUTPUT_DIR, "08_mann_whitney_results.csv")
    results_df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"   💾 Đã lưu: {path}")

    return results_df


# ============================================================================
# 9. THỐNG KÊ MÔ TẢ THEO NHÓM NHÃN
# ============================================================================

def print_summary_by_label(df: pd.DataFrame):
    """In thống kê mô tả (mean, std, median) cho mỗi nhóm nhãn."""
    numeric_features = get_numeric_features(df)
    key_feats = [f for f in KEY_FEATURES if f in numeric_features]

    print("\n" + "=" * 100)
    print("📊 THỐNG KÊ MÔ TẢ THEO NHÓM NHÃN (8 đặc trưng chính)")
    print("=" * 100)

    for label_val in sorted(df["label"].unique()):
        name = LABEL_NAMES.get(label_val, f"Label {label_val}")
        subset = df[df["label"] == label_val]
        print(f"\n--- {label_val} - {name} ({len(subset)} mẫu) ---")

        stats_df = subset[key_feats].describe().T[["count", "mean", "std", "min", "50%", "max"]]
        stats_df.columns = ["N", "Mean", "Std", "Min", "Median", "Max"]
        print(stats_df.to_string(float_format=lambda x: f"{x:.4f}"))

    # Lưu bảng thống kê đầy đủ ra CSV
    summary_rows = []
    for label_val in sorted(df["label"].unique()):
        subset = df[df["label"] == label_val]
        for feat in key_feats:
            data = subset[feat].dropna()
            summary_rows.append({
                "label": label_val,
                "label_name": LABEL_NAMES.get(label_val, "?"),
                "feature": feat,
                "count": len(data),
                "mean": data.mean(),
                "std": data.std(),
                "median": data.median(),
                "min": data.min(),
                "max": data.max(),
            })

    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        path = os.path.join(OUTPUT_DIR, "09_summary_stats_by_label.csv")
        summary_df.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"\n   💾 Đã lưu: {path}")


# ============================================================================
# 10. BÁO CÁO TỔNG HỢP (CONSOLE)
# ============================================================================

def print_full_report(df: pd.DataFrame, has_labels: bool = True):
    """In báo cáo tổng hợp EDA ra console."""
    numeric_features = get_numeric_features(df)

    print("\n" + "=" * 100)
    print("📋 BÁO CÁO TỔNG HỢP EDA — AI-Quantum Challenge 2026 (Nhóm A)")
    print("=" * 100)

    print(f"\n1️⃣  THÔNG TIN DATASET")
    print(f"   • Tổng số dòng (quan sát): {len(df)}")
    print(f"   • Tổng số cột: {df.shape[1]}")
    print(f"   • Số đặc trưng số: {len(numeric_features)}")
    print(f"   • Số doanh nghiệp: {df['ticker'].nunique()}")
    if "year" in df.columns:
        print(f"   • Phạm vi năm: {int(df['year'].min())} → {int(df['year'].max())}")

    # Missing values
    print(f"\n2️⃣  GIÁ TRỊ THIẾU (Missing Values)")
    missing = df[numeric_features].isnull().sum()
    missing_pct = (missing / len(df) * 100).round(1)
    cols_with_missing = missing[missing > 0].sort_values(ascending=False)
    if len(cols_with_missing) > 0:
        for col in cols_with_missing.index:
            print(f"   • {col}: {cols_with_missing[col]} ({missing_pct[col]}%)")
    else:
        print("   ✅ Không có giá trị thiếu!")

    # Outliers (IQR method)
    print(f"\n3️⃣  OUTLIER (Ngoại lai — phương pháp IQR)")
    for feat in KEY_FEATURES:
        if feat not in df.columns:
            continue
        data = df[feat].dropna()
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = data[(data < lower) | (data > upper)]
        if len(outliers) > 0:
            print(f"   • {feat}: {len(outliers)} outlier(s) "
                  f"({len(outliers)/len(data)*100:.1f}%) — "
                  f"[{lower:.3f}, {upper:.3f}]")

    if has_labels and "label" in df.columns:
        print(f"\n4️⃣  PHÂN BỔ NHÃN")
        for label_val in sorted(df["label"].unique()):
            name = LABEL_NAMES.get(label_val, "?")
            count = (df["label"] == label_val).sum()
            pct = count / len(df) * 100
            print(f"   • {label_val} ({name}): {count} ({pct:.1f}%)")

        # Imbalance ratio
        counts = df["label"].value_counts()
        if len(counts) >= 2:
            ratio = counts.max() / counts.min()
            print(f"   • Tỷ lệ mất cân bằng (max/min): {ratio:.1f}x")
            if ratio > 3:
                print("   ⚠️ Dataset mất cân bằng nghiêm trọng — "
                      "cần dùng SMOTE hoặc scale_pos_weight khi train!")

    print(f"\n5️⃣  TOP 5 ĐẶC TRƯNG CÓ PHƯƠNG SAI CAO NHẤT (có thể phân biệt tốt)")
    variances = df[numeric_features].var().sort_values(ascending=False)
    for i, (col, var_val) in enumerate(variances.head(5).items()):
        print(f"   {i+1}. {col}: var = {var_val:.4f}")

    print("\n" + "=" * 100)
    print("✅ EDA HOÀN TẤT!")
    print(f"📁 Tất cả biểu đồ đã lưu tại: {OUTPUT_DIR}")
    print("=" * 100)


# ============================================================================
# PHẦN BỔ SUNG: EDA KHÔNG NHÃN (--no-labels mode)
# ============================================================================

def plot_feature_distributions_no_labels(df: pd.DataFrame):
    """Histogram + KDE cho tất cả đặc trưng số (không cần nhãn)."""
    numeric_features = get_numeric_features(df)
    # Chỉ vẽ các cột có dữ liệu (bỏ placeholder NaN)
    valid_features = [f for f in numeric_features if df[f].notna().sum() > 5]

    n = len(valid_features)
    if n == 0:
        return

    ncols = 4
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.5 * nrows))
    axes = axes.flatten()

    for i, feat in enumerate(valid_features):
        ax = axes[i]
        data = df[feat].dropna()
        ax.hist(data, bins=25, color="#3498db", alpha=0.6,
                edgecolor="white", linewidth=0.5, density=True)
        try:
            data.plot.kde(ax=ax, color="#e74c3c", linewidth=1.5)
        except Exception:
            pass  # KDE có thể fail nếu variance quá nhỏ
        ax.axvline(data.median(), color="#2ecc71", linestyle="--",
                   linewidth=1, alpha=0.9)
        ax.set_title(feat, fontsize=9, fontweight="bold")
        ax.set_ylabel("")

    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("PHÂN PHỐI TẤT CẢ ĐẶC TRƯNG SỐ (HISTOGRAM + KDE)",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()

    path = os.path.join(OUTPUT_DIR, "06_all_features_distribution.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"   💾 Đã lưu: {path}")


def plot_outlier_detection(df: pd.DataFrame):
    """Boxplot phát hiện outlier cho 8 đặc trưng quan trọng (không cần nhãn)."""
    available = [f for f in KEY_FEATURES if f in df.columns and df[f].notna().sum() > 3]
    n = len(available)
    if n == 0:
        return

    nrows = (n + 3) // 4
    ncols = min(n, 4)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4.5 * nrows))
    if n == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for i, feat in enumerate(available):
        ax = axes[i]
        data = df[feat].dropna()

        # Boxplot ngang
        bp = ax.boxplot(data, vert=True, patch_artist=True,
                        boxprops=dict(facecolor="#3498db", alpha=0.5),
                        medianprops=dict(color="#e74c3c", linewidth=2),
                        flierprops=dict(marker="o", markerfacecolor="#e74c3c",
                                        markersize=5, alpha=0.7))
        ax.set_title(feat, fontweight="bold")

        # Đánh dấu outlier (IQR)
        Q1 = data.quantile(0.25)
        Q3 = data.quantile(0.75)
        IQR = Q3 - Q1
        n_out = ((data < Q1 - 1.5 * IQR) | (data > Q3 + 1.5 * IQR)).sum()
        ax.set_xlabel(f"Outlier: {n_out}/{len(data)}", fontsize=9, color="#e74c3c")

    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("PHÁT HIỆN OUTLIER — 8 ĐẶC TRƯNG QUAN TRỌNG (IQR)",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    path = os.path.join(OUTPUT_DIR, "07_outlier_detection.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"   💾 Đã lưu: {path}")


def plot_coverage_by_ticker(df: pd.DataFrame):
    """Biểu đồ data coverage theo từng doanh nghiệp (số năm dữ liệu)."""
    ticker_counts = df["ticker"].value_counts().sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(10, max(6, len(ticker_counts) * 0.3)))
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(ticker_counts)))
    bars = ax.barh(ticker_counts.index, ticker_counts.values,
                   color=colors, edgecolor="white", linewidth=0.5, height=0.7)

    for bar, val in zip(bars, ticker_counts.values):
        ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                str(val), va="center", fontsize=9, fontweight="bold")

    ax.set_xlabel("Số năm dữ liệu")
    ax.set_title("DATA COVERAGE — Số năm dữ liệu theo doanh nghiệp",
                 fontsize=13, fontweight="bold")
    ax.set_xlim(0, ticker_counts.max() + 1)
    plt.tight_layout()

    path = os.path.join(OUTPUT_DIR, "10_data_coverage_by_ticker.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"   💾 Đã lưu: {path}")


def plot_missing_values_heatmap(df: pd.DataFrame):
    """Heatmap giá trị thiếu để nhìn tổng quan data quality."""
    numeric_features = get_numeric_features(df)
    missing_df = df[numeric_features].isnull().astype(int)

    # Chỉ vẽ nếu thực sự có giá trị thiếu
    if missing_df.sum().sum() == 0:
        print("   ℹ️  Không có giá trị thiếu — bỏ qua missing heatmap.")
        return

    fig, ax = plt.subplots(figsize=(max(12, len(numeric_features) * 0.5), 8))
    sns.heatmap(missing_df.T, cmap=["#2ecc71", "#e74c3c"],
                cbar_kws={"label": "0 = Có dữ liệu, 1 = Thiếu", "shrink": 0.5},
                yticklabels=True, xticklabels=False, ax=ax)
    ax.set_title("HEATMAP GIÁ TRỊ THIẾU (MISSING VALUES)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel(f"Quan sát (n={len(df)})")
    ax.set_ylabel("Đặc trưng")
    plt.tight_layout()

    path = os.path.join(OUTPUT_DIR, "11_missing_values_heatmap.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"   💾 Đã lưu: {path}")


# ============================================================================
# MAIN — ĐIỀU PHỐI CHẠY EDA
# ============================================================================

def run_eda_with_labels(df_features: pd.DataFrame, df_labels: pd.DataFrame):
    """Chạy EDA đầy đủ với nhãn."""
    print("\n" + "=" * 100)
    print("🔬 CHẠY EDA ĐẦY ĐỦ — CÓ NHÃN")
    print("=" * 100)

    # Merge
    df = merge_data(df_features, df_labels)
    if len(df) == 0:
        print("❌ Không có dòng nào sau merge! Kiểm tra lại ticker/year giữa 2 file.")
        sys.exit(1)

    ensure_output_dir()

    # 3. Phân bổ nhãn
    print("\n📊 [1/8] Phân bổ nhãn...")
    plot_label_distribution(df)

    # 4. Boxplot 8 đặc trưng quan trọng
    print("\n📊 [2/8] Boxplot đặc trưng quan trọng...")
    plot_key_features_boxplot(df)

    # 5. Correlation heatmap
    print("\n📊 [3/8] Ma trận tương quan...")
    plot_correlation_heatmap(df)

    # 6. Distribution histograms
    print("\n📊 [4/8] Histogram phân phối...")
    plot_distribution_histograms(df, has_labels=True)

    # 7. Pairplot
    print("\n📊 [5/8] Pairplot top 5 đặc trưng...")
    plot_pairplot(df)

    # 8. Mann-Whitney U test
    print("\n📊 [6/8] Kiểm định Mann-Whitney U...")
    run_statistical_tests(df)

    # 9. Summary statistics by label
    print("\n📊 [7/8] Thống kê mô tả theo nhóm nhãn...")
    print_summary_by_label(df)

    # 10. Báo cáo tổng hợp
    print("\n📊 [8/8] Báo cáo tổng hợp...")
    print_full_report(df, has_labels=True)


def run_eda_no_labels(df_features: pd.DataFrame):
    """Chạy EDA chỉ với features (không cần nhãn — dùng ngay khi chưa có labels)."""
    print("\n" + "=" * 100)
    print("🔬 CHẠY EDA KHÔNG NHÃN (--no-labels mode)")
    print("   Phân tích phân phối, tương quan, outlier — không cần labels.csv")
    print("=" * 100)

    df = df_features
    ensure_output_dir()

    # Thống kê mô tả cơ bản
    print("\n📊 [1/6] Thống kê mô tả cơ bản...")
    numeric_features = get_numeric_features(df)
    desc = df[numeric_features].describe().T
    key_stats = desc[["count", "mean", "std", "min", "50%", "max"]]
    key_stats.columns = ["N", "Mean", "Std", "Min", "Median", "Max"]
    print(key_stats.to_string(float_format=lambda x: f"{x:.4f}"))

    # Lưu thống kê mô tả
    path = os.path.join(OUTPUT_DIR, "00_descriptive_stats.csv")
    key_stats.to_csv(path, encoding="utf-8-sig")
    print(f"   💾 Đã lưu: {path}")

    # Histogram + KDE tất cả đặc trưng
    print("\n📊 [2/6] Phân phối tất cả đặc trưng...")
    plot_feature_distributions_no_labels(df)

    # Histogram 8 đặc trưng chính
    print("\n📊 [3/6] Histogram 8 đặc trưng quan trọng...")
    plot_distribution_histograms(df, has_labels=False)

    # Correlation heatmap
    print("\n📊 [4/6] Ma trận tương quan...")
    plot_correlation_heatmap(df, suffix="_no_labels")

    # Outlier detection
    print("\n📊 [5/6] Phát hiện outlier...")
    plot_outlier_detection(df)

    # Missing values heatmap
    print("\n📊 [6/6] Heatmap giá trị thiếu...")
    plot_missing_values_heatmap(df)

    # Data coverage
    print("\n📊 [Bonus] Data coverage theo DN...")
    plot_coverage_by_ticker(df)

    # Báo cáo tổng hợp
    print_full_report(df, has_labels=False)


def main():
    """Hàm chính — parse arguments và chạy EDA."""
    parser = argparse.ArgumentParser(
        description="EDA — Phân tích khám phá dữ liệu gian lận BCTC BĐS VN "
                    "(AI-Quantum Challenge 2026, Nhóm A)"
    )
    parser.add_argument(
        "--no-labels", action="store_true",
        help="Chạy EDA chỉ với features, không cần labels.csv (dùng khi A1 chưa cung cấp nhãn)"
    )
    args = parser.parse_args()

    # Setup
    setup_plot_style()
    print("=" * 100)
    print("🚀 AI-QUANTUM CHALLENGE 2026 — EDA PHÁT HIỆN GIAN LẬN BCTC BĐS VN")
    print("   Nhóm A — Exploratory Data Analysis")
    print("=" * 100)

    # 1. Tải features
    df_features = load_features(FEATURES_PATH)

    if args.no_labels:
        # Chế độ không nhãn — chạy ngay được
        run_eda_no_labels(df_features)
    else:
        # Chế độ đầy đủ — cần labels.csv
        df_labels = load_labels(LABELS_PATH)
        if df_labels is None:
            print("\n💡 GỢI Ý: Chạy với flag --no-labels để EDA không cần nhãn:")
            print("   python MaNguon/eda_analysis.py --no-labels")
            sys.exit(1)
        run_eda_with_labels(df_features, df_labels)


if __name__ == "__main__":
    main()
