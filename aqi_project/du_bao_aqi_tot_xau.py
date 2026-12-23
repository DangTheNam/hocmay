# %% [PHẦN 0] IMPORT THƯ VIỆN & CẤU HÌNH DỰ ÁN
import os
import re
import glob
import math
import warnings

warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    TimeSeriesSplit,
    StratifiedKFold,
    RandomizedSearchCV,
    ParameterGrid,
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
)
from sklearn.inspection import permutation_importance

# --- CẤU HÌNH (Chỉ cần chỉnh ở đây khi cần) ---
FILE_PATH = None          # Để None để tự tìm file trong data/ (hoặc ghi rõ, vd: "data/ten_file.csv")
TIME_COL = None           # Để None để tự nhận diện cột thời gian (time / date / datetime)
TARGET_AQI_COL = None     # Để None để tự nhận diện cột AQI (us_aqi / AQI) hoặc tự tính từ PM2.5/PM10
BAD_THRESHOLD = 100       # US AQI <= 100: Tốt | US AQI > 100: Xấu
TEST_SIZE = 0.2           # 80% Train - 20% Test
RANDOM_STATE = 42
SHOW_PLOTS = False        # False: chỉ lưu ảnh vào outputs/ (không chặn Terminal); True: bật cửa sổ biểu đồ
OUTPUT_DIR = "outputs"

os.makedirs("data", exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def normalize_col(name: str) -> str:
    """Chuẩn hóa tên cột để so khớp linh hoạt (bỏ đơn vị trong ngoặc, khoảng trắng, dấu)."""
    no_unit = re.sub(r"\(.*?\)", "", str(name))
    return re.sub(r"[^a-z0-9]", "", no_unit.lower())


def show_or_close(fig_path: str):
    """Lưu biểu đồ ra file PNG và tùy chọn hiển thị."""
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close(fig_path if False else None)


# Bảng điểm cắt US EPA AQI (cập nhật PM2.5 năm 2024) dùng dự phòng nếu file chưa có cột AQI
PM25_BREAKPOINTS_2024 = [
    (0.0, 9.0, 0, 50),
    (9.1, 35.4, 51, 100),
    (35.5, 55.4, 101, 150),
    (55.5, 125.4, 151, 200),
    (125.5, 225.4, 201, 300),
    (225.5, 325.4, 301, 500),
]
PM10_BREAKPOINTS = [
    (0, 54, 0, 50),
    (55, 154, 51, 100),
    (155, 254, 101, 150),
    (255, 354, 151, 200),
    (355, 424, 201, 300),
    (425, 604, 301, 500),
]


def calc_sub_aqi(value, breakpoints, decimals=0):
    if pd.isna(value) or value < 0:
        return np.nan
    factor = 10 ** decimals
    c = math.floor(float(value) * factor + 1e-9) / factor
    for c_lo, c_hi, i_lo, i_hi in breakpoints:
        if c_lo <= c <= c_hi:
            return round(((i_hi - i_lo) / (c_hi - c_lo)) * (c - c_lo) + i_lo)
    return 500 if c > breakpoints[-1][1] else 0


# %% [PHẦN 1] ĐỌC DỮ LIỆU TỪ FILE ĐÃ TẢI VỀ & KIỂM TRA SƠ BỘ
print("=" * 70)
print("PHẦN 1: ĐỌC DỮ LIỆU TỪ FILE TẢI VỀ")
print("=" * 70)

if FILE_PATH is None:
    all_files = sorted(
        f for f in glob.glob("data/*")
        if f.lower().endswith((".csv", ".xlsx", ".xls"))
    )
    # Ưu tiên file do bạn tự tải nếu trong data/ có kèm file API cũ aqi_hanoi_2025.csv
    user_files = [f for f in all_files if os.path.basename(f) != "aqi_hanoi_2025.csv"]
    candidates = user_files if user_files else all_files
    if not candidates:
        raise FileNotFoundError(
            "Chưa tìm thấy file dữ liệu (.csv hoặc .xlsx) trong thư mục 'data/'. "
            "Hãy copy file bạn đã tải vào 'aqi_project/data/' rồi chạy lại."
        )
    if len(candidates) > 1:
        print("Tìm thấy nhiều file trong data/:", candidates)
        print("Đang chọn file đầu tiên (muốn đổi, sửa biến FILE_PATH ở Phần 0).")
    FILE_PATH = candidates[0]


def load_local_data(path: str) -> pd.DataFrame:
    import csv
    import unicodedata
    from collections import Counter

    def clean_key(s):
        txt = re.sub(r"\(.*?\)", "", str(s)).replace("đ", "d").replace("Đ", "D")
        txt = unicodedata.normalize("NFKD", txt)
        txt = "".join(ch for ch in txt if not unicodedata.combining(ch))
        return re.sub(r"[^a-z0-9]", "", txt.lower())

    lower = path.lower()
    if lower.endswith((".xlsx", ".xls")):
        preview = pd.read_excel(path, nrows=30, header=None)
        header_row = 0
        for i in range(len(preview)):
            row_norm = [clean_key(v) for v in preview.iloc[i].dropna().tolist()]
            if "utcoffsetseconds" in row_norm:
                continue
            if any(k in row_norm for k in ("time", "date", "datetime", "timestamp", "thoigian", "ngay", "pm25", "pm10", "aqi", "usaqi")):
                header_row = i
                break
        return pd.read_excel(path, header=header_row)

    with open(path, "rb") as fb:
        bom = fb.read(4)
    encodings = ("utf-16",) if bom.startswith((b"\xff\xfe", b"\xfe\xff")) else ("utf-8-sig", "utf-8", "cp1258", "latin1")

    META_HINTS = ("utcoffsetseconds", "timezoneabbreviation")
    HEADER_HINTS = {
        "time", "date", "datetime", "timestamp", "thoigian", "ngay", "ngaygio",
        "pm25", "pm10", "aqi", "usaqi", "europeanaqi",
        "co", "carbonmonoxide", "no2", "nitrogendioxide",
        "so2", "sulphurdioxide", "sulfurdioxide", "o3", "ozone",
        "city", "station", "location",
    }

    for enc in encodings:
        try:
            with open(path, "r", encoding=enc) as f:
                head_lines = [line.rstrip("\r\n") for _, line in zip(range(100), f)]
        except UnicodeDecodeError:
            continue

        best = None
        for sep in (",", ";", "\t"):
            parsed = []
            for idx, line in enumerate(head_lines):
                if not line.strip():
                    continue
                try:
                    row = next(csv.reader([line], delimiter=sep))
                except Exception:
                    continue
                if len(row) >= 2:
                    parsed.append((idx, row))

            if not parsed:
                continue

            counts = Counter(len(row) for _, row in parsed)
            table_ncols, freq = max(counts.items(), key=lambda kv: (kv[1], kv[0]))
            same_len_rows = [(idx, row) for idx, row in parsed if len(row) == table_ncols]

            # Chọn dòng tiêu đề thật (bỏ qua dòng metadata kiểu Open-Meteo, ưu tiên dòng có nhiều tên cột chuẩn)
            candidates = []
            for idx, row in same_len_rows[:10]:
                row_norm = [clean_key(c) for c in row]
                if any(m in row_norm for m in META_HINTS):
                    continue
                hits = sum(1 for c in row_norm if c in HEADER_HINTS)
                candidates.append((hits, -idx, idx))

            if candidates:
                best_hits, _, header_idx = max(candidates)
            else:
                best_hits, header_idx = 0, same_len_rows[0][0]

            rank = (1 if freq >= 2 else 0, 1 if best_hits > 0 else 0, freq, best_hits, table_ncols)
            if best is None or rank > best[0]:
                best = (rank, table_ncols, sep, header_idx)

        if best is not None:
            _, table_ncols, sep, header_idx = best
            print(f"[Tự nhận diện CSV] encoding={enc}, sep={sep!r}, skiprows={header_idx}, số cột={table_ncols}")
            try:
                return pd.read_csv(path, encoding=enc, skiprows=header_idx, sep=sep)
            except pd.errors.ParserError:
                return pd.read_csv(
                    path, encoding=enc, skiprows=header_idx, sep=sep,
                    engine="python", on_bad_lines="warn"
                )

    raise ValueError("Không đọc được file CSV. Hãy kiểm tra lại định dạng file.")


df_raw = load_local_data(FILE_PATH)
df_raw.columns = [str(c).strip() for c in df_raw.columns]

print(f"Đang sử dụng file: {FILE_PATH}")
print(f"Kích thước dữ liệu gốc: {df_raw.shape[0]} dòng x {df_raw.shape[1]} cột")
print("Danh sách cột:", list(df_raw.columns))

# Tự nhận diện cột thời gian
norm_to_col = {normalize_col(c): c for c in df_raw.columns}
if TIME_COL is None:
    for key in ("time", "datetime", "date", "timestamp", "ngay", "thoigian"):
        if key in norm_to_col:
            TIME_COL = norm_to_col[key]
            break

# Chuyển các cột số dạng chuỗi (nếu có) về kiểu số
for col in df_raw.columns:
    if col == TIME_COL:
        continue
    if df_raw[col].dtype == object:
        converted = pd.to_numeric(df_raw[col], errors="coerce")
        if df_raw[col].notna().sum() > 0 and converted.notna().mean() >= 0.8 * df_raw[col].notna().mean():
            df_raw[col] = converted

# Tự nhận diện cột AQI (bỏ qua cột chữ như AQI_Bucket)
if TARGET_AQI_COL is None:
    for key in ("usaqi", "aqi", "europeanaqi"):
        if key in norm_to_col and pd.api.types.is_numeric_dtype(df_raw[norm_to_col[key]]):
            TARGET_AQI_COL = norm_to_col[key]
            break

# Nếu file tải về chưa có cột AQI -> tự tính xấp xỉ US EPA AQI (2024) từ PM2.5 và/hoặc PM10
if TARGET_AQI_COL is None:
    pm25_col = norm_to_col.get("pm25")
    pm10_col = norm_to_col.get("pm10")
    if pm25_col is None and pm10_col is None:
        raise ValueError(
            "Không tìm thấy cột AQI cũng như PM2.5 / PM10 để tính AQI. "
            "Hãy khai báo TARGET_AQI_COL ở Phần 0 hoặc tải file có pm2_5 / us_aqi."
        )
    print("\n[Lưu ý] File chưa có cột AQI -> Tự tính xấp xỉ US AQI (bảng điểm cắt EPA 2024) từ bụi mịn.")
    sub_aqis = pd.DataFrame(index=df_raw.index)
    if pm25_col is not None:
        sub_aqis["pm25_aqi"] = df_raw[pm25_col].apply(lambda v: calc_sub_aqi(v, PM25_BREAKPOINTS_2024, decimals=1))
    if pm10_col is not None:
        sub_aqis["pm10_aqi"] = df_raw[pm10_col].apply(lambda v: calc_sub_aqi(v, PM10_BREAKPOINTS, decimals=0))
    df_raw["computed_us_aqi"] = sub_aqis.max(axis=1)
    TARGET_AQI_COL = "computed_us_aqi"

# Tự nhận diện cột nhóm địa điểm (nếu là bộ dữ liệu nhiều thành phố như Kaggle city_day.csv)
GROUP_COL = None
for key in ("city", "station", "stationid", "location", "thanhpho"):
    if key in norm_to_col and df_raw[norm_to_col[key]].nunique(dropna=True) > 1:
        GROUP_COL = norm_to_col[key]
        break

print(f"Cột thời gian : {TIME_COL}")
print(f"Cột AQI dùng  : {TARGET_AQI_COL}")
print(f"Cột thành phố : {GROUP_COL if GROUP_COL else 'Không (1 địa điểm)'}")
print("\n5 dòng đầu tiên:")
print(df_raw.head().to_string())


# %% [PHẦN 2] PHÂN TÍCH VÀ TRỰC QUAN HÓA DỮ LIỆU (EDA)
print("\n" + "=" * 70)
print("PHẦN 2: PHÂN TÍCH VÀ TRỰC QUAN HÓA DỮ LIỆU (EDA)")
print("=" * 70)

label_map = {0: "Tốt", 1: "Xấu"}
label_ids = [0, 1]
label_names = ["Tốt", "Xấu"]

missing_s = df_raw.isnull().sum()
missing_s = missing_s[missing_s > 0]
print("Giá trị khuyết thiếu theo cột:")
if len(missing_s) > 0:
    for col, cnt in missing_s.items():
        print(f"  - {col}: {cnt} ({cnt / len(df_raw) * 100:.2f}%)")
else:
    print("  - Không có giá trị khuyết thiếu.")

print(f"\nSố dòng trùng lặp hoàn toàn: {df_raw.duplicated().sum()}")

num_cols_raw = df_raw.select_dtypes(include=[np.number]).columns.tolist()
print("\nThống kê mô tả các biến số:")
print(df_raw[num_cols_raw].describe().T[["count", "mean", "std", "min", "50%", "max"]].round(2).to_string())

df_eda = df_raw.dropna(subset=[TARGET_AQI_COL]).copy()
df_eda["label_name"] = np.where(df_eda[TARGET_AQI_COL] <= BAD_THRESHOLD, "Tốt", "Xấu")

print(f"\nPhân bố nhãn (ngưỡng US AQI <= {BAD_THRESHOLD} là 'Tốt', > {BAD_THRESHOLD} là 'Xấu'):")
counts = df_eda["label_name"].value_counts()
for name in label_names:
    cnt = int(counts.get(name, 0))
    print(f"  - {name}: {cnt} mẫu ({cnt / len(df_eda) * 100:.2f}%)")

# Biểu đồ 1: Số lượng nhãn Tốt/Xấu & Phân phối AQI
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.countplot(data=df_eda, x="label_name", order=label_names, hue="label_name", legend=False, palette="Set2", ax=axes[0])
axes[0].set_title("Phân bố nhãn chất lượng không khí")
axes[0].set_xlabel("Nhãn")
axes[0].set_ylabel("Số lượng mẫu")

sns.histplot(df_eda[TARGET_AQI_COL], bins=30, kde=True, color="steelblue", ax=axes[1])
axes[1].axvline(BAD_THRESHOLD, color="red", linestyle="--", label=f"Ngưỡng = {BAD_THRESHOLD}")
axes[1].set_title(f"Phân phối {TARGET_AQI_COL}")
axes[1].set_xlabel(TARGET_AQI_COL)
axes[1].legend()
show_or_close(os.path.join(OUTPUT_DIR, "1_eda_labels_aqi.png"))

# Biểu đồ 2: Boxplot phát hiện ngoại lai & Ma trận tương quan
fig, ax = plt.subplots(figsize=(8, 3.2))
sns.boxplot(x=df_eda[TARGET_AQI_COL], color="coral", ax=ax)
ax.set_title(f"Boxplot kiểm tra ngoại lai {TARGET_AQI_COL}")
show_or_close(os.path.join(OUTPUT_DIR, "2_eda_boxplot_aqi.png"))

if len(num_cols_raw) >= 2:
    plt.figure(figsize=(10, 8))
    sns.heatmap(df_raw[num_cols_raw].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Ma trận tương quan giữa các biến số")
    show_or_close(os.path.join(OUTPUT_DIR, "3_eda_correlation.png"))

# Biểu đồ 3: Xu hướng theo thời gian (nếu có cột thời gian)
if TIME_COL is not None:
    dt_eda = pd.to_datetime(df_eda[TIME_COL], errors="coerce")
    df_eda["_dt"] = dt_eda
    df_eda = df_eda.dropna(subset=["_dt"])
    if len(df_eda) > 0:
        df_eda["_is_bad"] = (df_eda[TARGET_AQI_COL] > BAD_THRESHOLD).astype(int) * 100
        n_months = df_eda["_dt"].dt.month.nunique()
        n_hours = df_eda["_dt"].dt.hour.nunique()
        if n_months > 1 or n_hours > 1:
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            if n_months > 1:
                df_eda.groupby(df_eda["_dt"].dt.month)["_is_bad"].mean().plot(kind="bar", color="indianred", ax=axes[0])
                axes[0].set_title("Tỷ lệ 'Xấu' theo tháng (%)")
                axes[0].set_xlabel("Tháng")
                axes[0].set_ylabel("% mẫu Xấu")
            else:
                df_eda.groupby(df_eda["_dt"].dt.date)["_is_bad"].mean().plot(kind="line", marker="o", color="indianred", ax=axes[0])
                axes[0].set_title("Tỷ lệ 'Xấu' theo ngày (%)")
                axes[0].tick_params(axis="x", rotation=45)
            if n_hours > 1:
                df_eda.groupby(df_eda["_dt"].dt.hour)["_is_bad"].mean().plot(kind="line", marker="o", color="darkred", ax=axes[1])
                axes[1].set_title("Tỷ lệ 'Xấu' theo giờ trong ngày (%)")
                axes[1].set_xlabel("Giờ")
                axes[1].set_ylabel("% mẫu Xấu")
                axes[1].grid(True, alpha=0.3)
            else:
                df_eda.groupby(df_eda["_dt"].dt.dayofweek)["_is_bad"].mean().plot(kind="bar", color="darkred", ax=axes[1])
                axes[1].set_title("Tỷ lệ 'Xấu' theo thứ (0=T2 ... 6=CN)")
                axes[1].set_xlabel("Thứ trong tuần")
                axes[1].set_ylabel("% mẫu Xấu")
            show_or_close(os.path.join(OUTPUT_DIR, "4_eda_time_trends.png"))

print(f"Đã lưu các biểu đồ EDA vào thư mục '{OUTPUT_DIR}/'.")


# %% [PHẦN 3] TIỀN XỬ LÝ DỮ LIỆU, TẠO ĐẶC TRƯNG & CHIA TẬP TRAIN/TEST
print("\n" + "=" * 70)
print("PHẦN 3: TIỀN XỬ LÝ DỮ LIỆU & TẠO ĐẶC TRƯNG")
print("=" * 70)

df_clean = df_raw.copy()

# 3.1. Chuẩn hóa thời gian & loại bỏ trùng lặp
if TIME_COL is not None:
    df_clean[TIME_COL] = pd.to_datetime(df_clean[TIME_COL], errors="coerce")
    before_dup = len(df_clean)
    df_clean = df_clean.dropna(subset=[TIME_COL])
    subset_cols = [GROUP_COL, TIME_COL] if GROUP_COL else [TIME_COL]
    df_clean = df_clean.drop_duplicates(subset=subset_cols)
    df_clean = df_clean.sort_values(subset_cols).reset_index(drop=True)
    print(f"1. Sắp xếp theo '{TIME_COL}' & xóa trùng/lỗi ngày: {before_dup} -> {len(df_clean)} dòng.")
else:
    before_dup = len(df_clean)
    df_clean = df_clean.drop_duplicates().reset_index(drop=True)
    print(f"1. Xóa dòng trùng lặp: {before_dup} -> {len(df_clean)} dòng.")

# 3.2. Loại bỏ giá trị âm phi vật lý ở các cột nồng độ chất ô nhiễm & AQI (không chạm vào nhiệt độ)
POLLUTANT_KEYS = {
    "pm25", "pm10", "pm1", "co", "carbonmonoxide", "no", "no2", "nox",
    "nitrogendioxide", "so2", "sulphurdioxide", "sulfurdioxide",
    "o3", "ozone", "nh3", "benzene", "toluene", "xylene",
    "aqi", "usaqi", "europeanaqi", "computedusaqi", "dust", "aerosolopticaldepth",
}
neg_fixed = 0
for col in df_clean.select_dtypes(include=[np.number]).columns:
    if normalize_col(col) in POLLUTANT_KEYS:
        neg_mask = df_clean[col] < 0
        if neg_mask.any():
            neg_fixed += int(neg_mask.sum())
            df_clean.loc[neg_mask, col] = np.nan
print(f"2. Chuyển {neg_fixed} giá trị âm phi vật lý (nồng độ khí/bụi/AQI) thành NaN để xử lý thiếu.")

# 3.3. Xử lý giá trị khuyết thiếu (nội suy tuyến tính cho chuỗi thời gian)
num_cols_clean = df_clean.select_dtypes(include=[np.number]).columns.tolist()
missing_before = int(df_clean[num_cols_clean].isnull().sum().sum())
if TIME_COL is not None:
    if GROUP_COL:
        for col in num_cols_clean:
            df_clean[col] = df_clean.groupby(GROUP_COL)[col].transform(
                lambda s: s.interpolate(method="linear").bfill().ffill()
            )
    else:
        for col in num_cols_clean:
            df_clean[col] = df_clean[col].interpolate(method="linear").bfill().ffill()
    # Nếu cả nhóm đều trống 1 cột thì tạm giữ NaN để Pipeline điền median trên tập Train
    missing_after = int(df_clean[num_cols_clean].isnull().sum().sum())
    print(f"3. Nội suy tuyến tính chuỗi thời gian: ô trống số {missing_before} -> {missing_after}.")
else:
    print(f"3. Còn {missing_before} ô trống số -> sẽ được SimpleImputer(median) điền chỉ từ tập Train.")

# 3.4. Kiểm tra ngoại lai của AQI bằng IQR (giữ lại để mô hình học các đợt ô nhiễm thực tế)
aqi_valid = df_clean[TARGET_AQI_COL].dropna()
Q1, Q3 = aqi_valid.quantile(0.25), aqi_valid.quantile(0.75)
IQR = Q3 - Q1
outlier_cnt = int(((aqi_valid < Q1 - 1.5 * IQR) | (aqi_valid > Q3 + 1.5 * IQR)).sum())
print(
    f"4. Ngoại lai của {TARGET_AQI_COL} theo IQR: {outlier_cnt} mẫu "
    f"({outlier_cnt / len(aqi_valid) * 100:.2f}%) -> Giữ lại để học kịch bản ô nhiễm cao."
)

# 3.5. Kỹ thuật đặc trưng (Feature Engineering) & Xác định biến mục tiêu (Tốt / Xấu)
is_time_series = TIME_COL is not None and len(df_clean) >= 30
if is_time_series:
    # Kiểm tra dữ liệu là theo giờ hay theo ngày
    if GROUP_COL:
        step_hours = df_clean.groupby(GROUP_COL)[TIME_COL].diff().median() / pd.Timedelta(hours=1)
    else:
        step_hours = df_clean[TIME_COL].diff().median() / pd.Timedelta(hours=1)
    is_hourly = pd.notna(step_hours) and 0.5 <= step_hours <= 2.0

    if df_clean[TIME_COL].dt.hour.nunique() > 1:
        df_clean["hour"] = df_clean[TIME_COL].dt.hour
    if df_clean[TIME_COL].dt.dayofweek.nunique() > 1:
        df_clean["dayofweek"] = df_clean[TIME_COL].dt.dayofweek
    if df_clean[TIME_COL].dt.month.nunique() > 1:
        df_clean["month"] = df_clean[TIME_COL].dt.month

    if GROUP_COL:
        df_clean["aqi_lag_1"] = df_clean.groupby(GROUP_COL)[TARGET_AQI_COL].shift(1)
        df_clean["aqi_lag_3"] = df_clean.groupby(GROUP_COL)[TARGET_AQI_COL].shift(3)
        if is_hourly:
            df_clean["aqi_lag_24"] = df_clean.groupby(GROUP_COL)[TARGET_AQI_COL].shift(24)
        df_clean["target_aqi_next"] = df_clean.groupby(GROUP_COL)[TARGET_AQI_COL].shift(-1)
    else:
        df_clean["aqi_lag_1"] = df_clean[TARGET_AQI_COL].shift(1)
        df_clean["aqi_lag_3"] = df_clean[TARGET_AQI_COL].shift(3)
        if is_hourly:
            df_clean["aqi_lag_24"] = df_clean[TARGET_AQI_COL].shift(24)
        df_clean["target_aqi_next"] = df_clean[TARGET_AQI_COL].shift(-1)

    target_aqi_col_final = "target_aqi_next"
    target_desc = "1 giờ tiếp theo (t+1h)" if is_hourly else "bước thời gian tiếp theo (t+1)"
    df_model = df_clean.dropna(subset=[target_aqi_col_final, "aqi_lag_1", "aqi_lag_3"]).copy()
    if is_hourly:
        df_model = df_model.dropna(subset=["aqi_lag_24"])
    df_model = df_model.sort_values(TIME_COL).reset_index(drop=True)
    print(f"5. Bài toán chuỗi thời gian ({target_desc}): đã tạo đặc trưng thời gian & lag.")
else:
    target_aqi_col_final = TARGET_AQI_COL
    target_desc = "bản ghi hiện tại"
    df_model = df_clean.dropna(subset=[target_aqi_col_final]).reset_index(drop=True)
    print("5. Bài toán dạng bảng (không có chuỗi thời gian dài): dự đoán trực tiếp nhãn Tốt/Xấu.")

# Gán nhãn nhị phân mục tiêu: 0 = Tốt, 1 = Xấu
df_model["target_label"] = (df_model[target_aqi_col_final] > BAD_THRESHOLD).astype(int)

# Loại bỏ cột rò rỉ dữ liệu (cột mục tiêu, thời gian, cột nhãn chữ như AQI_Bucket)
LEAK_SUBSTRINGS = ("bucket", "category", "status", "grade", "level", "label", "nhan")
exclude_cols = {"target_label", "target_aqi_next"}
if TIME_COL:
    exclude_cols.add(TIME_COL)
if not is_time_series:
    # Nếu dự đoán nhãn tại chính thời điểm hiện tại thì phải loại cột AQI để tránh rò rỉ
    exclude_cols.add(TARGET_AQI_COL)

feature_cols = []
for col in df_model.columns:
    if col in exclude_cols:
        continue
    if any(k in col.lower() for k in LEAK_SUBSTRINGS):
        continue
    if df_model[col].notna().sum() == 0:
        continue
    feature_cols.append(col)

if not feature_cols:
    raise ValueError("Không còn đặc trưng đầu vào hợp lệ sau khi lọc rò rỉ dữ liệu.")

X = df_model[feature_cols].copy()
y = df_model["target_label"].copy()

if y.nunique() < 2:
    raise ValueError(
        f"Dữ liệu chỉ có 1 lớp duy nhất với ngưỡng BAD_THRESHOLD = {BAD_THRESHOLD}! "
        "Hãy chỉnh lại BAD_THRESHOLD (gần trung vị AQI) hoặc tải khoảng thời gian dài hơn."
    )

num_features = X.select_dtypes(include=[np.number]).columns.tolist()
cat_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

# 3.6. Chia tập Train/Test (80% / 20%)
if is_time_series:
    split_idx = int(len(df_model) * (1 - TEST_SIZE))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    time_test = df_model[TIME_COL].iloc[split_idx:].reset_index(drop=True)
else:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    time_test = pd.Series(range(len(X_test)), name="Mau")

aqi_eval_test = df_model.loc[X_test.index, target_aqi_col_final].reset_index(drop=True)

print(f"6. Số đặc trưng đầu vào: {len(feature_cols)} -> {feature_cols}")
print(f"   Tập Train: {len(X_train)} mẫu | Tập Test: {len(X_test)} mẫu")
print("   Tỷ lệ nhãn Train:", {label_map[k]: f"{v*100:.1f}%" for k, v in y_train.value_counts(normalize=True).sort_index().items()})
print("   Tỷ lệ nhãn Test :", {label_map[k]: f"{v*100:.1f}%" for k, v in y_test.value_counts(normalize=True).sort_index().items()})

# Tạo bộ tiền xử lý Pipeline (chỉ fit trên tập Train để tránh rò rỉ dữ liệu)
transformers = []
if num_features:
    transformers.append((
        "num",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]),
        num_features,
    ))
if cat_features:
    transformers.append((
        "cat",
        Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]),
        cat_features,
    ))
preprocessor = ColumnTransformer(transformers=transformers)


# %% [PHẦN 4] HUẤN LUYỆN VÀ SO SÁNH 4 MÔ HÌNH PHÂN LOẠI
print("\n" + "=" * 70)
print("PHẦN 4: HUẤN LUYỆN & SO SÁNH 4 MÔ HÌNH")
print("=" * 70)


def evaluate_classifier(pipe, X_eval, y_eval):
    preds = pipe.predict(X_eval)
    metrics = {
        "Accuracy": accuracy_score(y_eval, preds),
        "Precision": precision_score(y_eval, preds, zero_division=0),
        "Recall": recall_score(y_eval, preds, zero_division=0),
        "F1": f1_score(y_eval, preds, zero_division=0),
    }
    if len(np.unique(y_eval)) == 2:
        proba = pipe.predict_proba(X_eval)[:, 1]
        metrics["ROC_AUC"] = roc_auc_score(y_eval, proba)
    else:
        metrics["ROC_AUC"] = np.nan
    return metrics, preds


base_models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=150, class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        random_state=RANDOM_STATE
    ),
    "HistGradientBoosting": HistGradientBoostingClassifier(
        class_weight="balanced", random_state=RANDOM_STATE
    ),
}

results = []
trained_pipes = {}

for name, clf in base_models.items():
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", clf),
    ])
    pipe.fit(X_train, y_train)
    m, _ = evaluate_classifier(pipe, X_test, y_test)
    m["Mô hình"] = name
    results.append(m)
    trained_pipes[name] = pipe

cols_order = ["Mô hình", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]
results_df = pd.DataFrame(results)[cols_order].sort_values(
    by=["F1", "Accuracy"], ascending=False
).reset_index(drop=True)

print("Kết quả 4 mô hình cơ bản trên tập Test:")
print(results_df.round(4).to_string(index=False))


# %% [PHẦN 5] TÌM MÔ HÌNH TỐT NHẤT & TINH CHỈNH SIÊU THAM SỐ
print("\n" + "=" * 70)
print("PHẦN 5: TINH CHỈNH SIÊU THAM SỐ (HYPERPARAMETER TUNING)")
print("=" * 70)

best_base_name = results_df.loc[0, "Mô hình"]
print(f"Mô hình cơ bản tốt nhất (theo F1-score): {best_base_name}")

param_grids = {
    "Logistic Regression": {
        "model__C": [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0],
    },
    "Random Forest": {
        "model__n_estimators": [150, 250, 350],
        "model__max_depth": [8, 15, 25, None],
        "model__min_samples_leaf": [1, 2, 5],
    },
    "Gradient Boosting": {
        "model__n_estimators": [100, 200, 300],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__max_depth": [3, 4, 6],
        "model__subsample": [0.8, 1.0],
    },
    "HistGradientBoosting": {
        "model__max_iter": [100, 200, 300],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__max_depth": [4, 6, 10, None],
        "model__min_samples_leaf": [10, 20, 40],
    },
}

# Chọn Cross-Validation an toàn (đảm bảo mọi fold huấn luyện đều có đủ 2 lớp)
min_class_train = int(y_train.value_counts().min())
cv_splitter = None
if is_time_series:
    for n_sp in (5, 3):
        candidate_cv = TimeSeriesSplit(n_splits=n_sp)
        if all(y_train.iloc[tr].nunique() == 2 for tr, _ in candidate_cv.split(X_train)):
            cv_splitter = candidate_cv
            print(f"Sử dụng TimeSeriesSplit ({n_sp}-Fold).")
            break

if cv_splitter is None:
    n_sp = max(2, min(5, min_class_train))
    cv_splitter = StratifiedKFold(n_splits=n_sp, shuffle=True, random_state=RANDOM_STATE)
    if is_time_series:
        print(f"[Lưu ý] Các fold thời gian đầu thiếu lớp -> chuyển sang StratifiedKFold ({n_sp}-Fold).")
    else:
        print(f"Sử dụng StratifiedKFold ({n_sp}-Fold).")

n_candidates = len(list(ParameterGrid(param_grids[best_base_name])))
search = RandomizedSearchCV(
    estimator=trained_pipes[best_base_name],
    param_distributions=param_grids[best_base_name],
    n_iter=min(12, n_candidates),
    cv=cv_splitter,
    scoring="f1",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)
search.fit(X_train, y_train)
best_model = search.best_estimator_

best_metrics, y_pred_best = evaluate_classifier(best_model, X_test, y_test)
best_metrics["Mô hình"] = f"{best_base_name} (Tuned)"

summary_df = pd.concat([results_df, pd.DataFrame([best_metrics])[cols_order]], ignore_index=True)
summary_df.round(4).to_csv(os.path.join(OUTPUT_DIR, "ket_qua_so_sanh_mo_hinh.csv"), index=False)

print(f"Điểm F1 Cross-Validation tốt nhất: {search.best_score_:.4f}")
print("Siêu tham số tối ưu:", search.best_params_)
print("\nBẢNG TỔNG HỢP KẾT QUẢ (DÁN VÀO BÁO CÁO):")
try:
    print(summary_df.round(4).to_markdown(index=False))
except ImportError:
    print(summary_df.round(4).to_string(index=False))


# %% [PHẦN 6] ĐÁNH GIÁ VÀ PHÂN TÍCH LỖI (ERROR ANALYSIS)
print("\n" + "=" * 70)
print("PHẦN 6: ĐÁNH GIÁ & PHÂN TÍCH LỖI")
print("=" * 70)

print(classification_report(y_test, y_pred_best, labels=label_ids, target_names=label_names, zero_division=0))

# Vẽ Confusion Matrix (+ ROC Curve nếu tập Test có đủ 2 lớp)
cm = confusion_matrix(y_test, y_pred_best, labels=label_ids)
if len(np.unique(y_test)) == 2:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=label_names).plot(ax=axes[0], cmap="Blues", colorbar=False)
    axes[0].set_title(f"Ma trận nhầm lẫn - {best_base_name} (Tuned)")

    RocCurveDisplay.from_estimator(best_model, X_test, y_test, ax=axes[1])
    axes[1].plot([0, 1], [0, 1], "k--", label="Đoán ngẫu nhiên")
    axes[1].set_title("Đường cong ROC")
    axes[1].legend()
    show_or_close(os.path.join(OUTPUT_DIR, "5_confusion_roc.png"))
else:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=label_names).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Ma trận nhầm lẫn - {best_base_name} (Tuned)")
    show_or_close(os.path.join(OUTPUT_DIR, "5_confusion_matrix.png"))

# Thống kê mẫu dự báo sai
y_proba_best = best_model.predict_proba(X_test)
err_df = pd.DataFrame({
    "Thoi_diem": time_test,
    "AQI_Thuc_Te": np.round(aqi_eval_test.values, 1),
    "Thuc_Te": pd.Series(y_test.values).map(label_map),
    "Du_Bao": pd.Series(y_pred_best).map(label_map),
    "Do_Tu_Tin_%": np.round(y_proba_best.max(axis=1) * 100, 1),
})
wrong_df = err_df[err_df["Thuc_Te"] != err_df["Du_Bao"]].copy()
fn_count = int(((err_df["Thuc_Te"] == "Xấu") & (err_df["Du_Bao"] == "Tốt")).sum())
fp_count = int(((err_df["Thuc_Te"] == "Tốt") & (err_df["Du_Bao"] == "Xấu")).sum())

print(f"Tổng số mẫu dự báo sai: {len(wrong_df)} / {len(err_df)} ({len(wrong_df) / len(err_df) * 100:.2f}%)")
print(f"  - Bỏ sót cảnh báo (Thực tế Xấu -> Đoán nhầm Tốt): {fn_count} mẫu")
print(f"  - Cảnh báo giả    (Thực tế Tốt -> Đoán nhầm Xấu): {fp_count} mẫu")

if len(wrong_df) > 0:
    print("\nTop 5 mẫu dự báo sai có độ tự tin mô hình cao nhất:")
    print(wrong_df.sort_values("Do_Tu_Tin_%", ascending=False).head(5).to_string(index=False))

# Mức độ quan trọng đặc trưng (Permutation Importance)
perm = permutation_importance(
    best_model, X_test, y_test,
    scoring="f1", n_repeats=8, random_state=RANDOM_STATE, n_jobs=-1
)
imp_df = pd.DataFrame({
    "Đặc trưng": feature_cols,
    "Độ quan trọng": perm.importances_mean,
}).sort_values("Độ quan trọng", ascending=False)

plt.figure(figsize=(8, 5))
top_imp = imp_df.head(10)
sns.barplot(data=top_imp, x="Độ quan trọng", y="Đặc trưng", hue="Đặc trưng", legend=False, palette="viridis")
plt.title("Top 10 đặc trưng quan trọng nhất (Permutation Importance)")
show_or_close(os.path.join(OUTPUT_DIR, "6_feature_importance.png"))

print("\nTop 8 đặc trưng quan trọng nhất:")
print(imp_df.head(8).round(4).to_string(index=False))


# %% [PHẦN 7] LƯU MÔ HÌNH & DỰ ĐOÁN "TỐT / XẤU" TRÊN DỮ LIỆU MỚI
print("\n" + "=" * 70)
print("PHẦN 7: LƯU MÔ HÌNH & DỰ ĐOÁN TRÊN DỮ LIỆU MỚI")
print("=" * 70)

model_path = os.path.join(OUTPUT_DIR, "best_aqi_classifier.pkl")
artifact = {
    "model": best_model,
    "feature_cols": feature_cols,
    "label_map": label_map,
    "bad_threshold": BAD_THRESHOLD,
    "target_desc": target_desc,
    "best_model_name": f"{best_base_name} (Tuned)",
}
joblib.dump(artifact, model_path)
print(f"Đã lưu mô hình tối ưu tại: {model_path}")

# Tải lại mô hình để kiểm chứng quy trình dự đoán thực tế
loaded_artifact = joblib.load(model_path)
loaded_model = loaded_artifact["model"]

# Tự lấy 3 kịch bản đại diện từ dữ liệu (sạch, cận ngưỡng, ô nhiễm cao) để không bao giờ lỗi thiếu cột
# Khi triển khai thực tế, chỉ cần truyền pd.DataFrame có đúng các cột trong feature_cols
aqi_series_all = df_model[target_aqi_col_final]
idx_good = (aqi_series_all - aqi_series_all.quantile(0.15)).abs().idxmin()
idx_border = (aqi_series_all - BAD_THRESHOLD).abs().idxmin()
idx_bad = (aqi_series_all - aqi_series_all.quantile(0.90)).abs().idxmin()

new_samples = df_model.loc[[idx_good, idx_border, idx_bad], feature_cols].reset_index(drop=True)
scenario_names = ["Mức thấp (Không khí sạch)", "Mức cận ngưỡng chuyển giao", "Mức cao (Ô nhiễm mạnh)"]

pred_labels = loaded_model.predict(new_samples)
pred_probs = loaded_model.predict_proba(new_samples)

print(f"\nDự đoán chất lượng không khí cho {target_desc}:")
for i, (s_name, cls_id, probs) in enumerate(zip(scenario_names, pred_labels, pred_probs), start=1):
    print(
        f"  Kịch bản #{i} [{s_name}] -> Dự báo: {label_map[int(cls_id)].upper()} "
        f"(Tốt: {probs[0]*100:.1f}% | Xấu: {probs[1]*100:.1f}%)"
    )

print("\n" + "=" * 70)
print(f"HOÀN TẤT TOÀN BỘ DỰ ÁN! Toàn bộ ảnh & bảng kết quả nằm trong '{OUTPUT_DIR}/'.")
print("=" * 70)