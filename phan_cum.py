import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from openpyxl.styles import Border, Side, Alignment, Font, PatternFill

sns.set_theme(style="whitegrid")
plt.rcParams['figure.dpi'] = 150 

print("⏳ Đang quét tọa độ, bóc tách tên sinh viên và điểm...")

# 1. ĐỌC FILE GỐC
df_raw = pd.read_excel('diem_sv.xlsx', header=None)

mssv_list = df_raw.iloc[1, 3:].astype(str).tolist()
name_list = df_raw.iloc[2, 3:].astype(str).tolist()
ten_mon_hoc = df_raw.iloc[4:, 2].astype(str).tolist()
diem_raw = df_raw.iloc[4:, 3:]

# 2. LẮP RÁP LẠI BẢNG CHUẨN
df = diem_raw.T
df.columns = ten_mon_hoc
df.reset_index(drop=True, inplace=True)

df.insert(0, 'Tên Sinh Viên', name_list)
df.insert(0, 'MSSV', mssv_list)

cols_to_keep = [col for col in df.columns if str(col).strip() != 'nan']
df = df[cols_to_keep]

for col in df.columns[2:]:
    if df[col].dtype == object:
        df[col] = df[col].astype(str).str.replace(',', '.')
    df[col] = pd.to_numeric(df[col], errors='coerce')

diem_features = df.iloc[:, 2:]

imputer = SimpleImputer(strategy='mean')
diem_imputed = imputer.fit_transform(diem_features)

df.iloc[:, 2:] = np.round(diem_imputed, 1)

# 3. CHẠY K-MEANS
kmeans = KMeans(n_clusters=3, n_init=20, random_state=42)
df['Cluster_ID'] = kmeans.fit_predict(diem_imputed)
df['Diem_TB_Tong'] = diem_imputed.mean(axis=1).round(2)

cluster_means = df.groupby('Cluster_ID')['Diem_TB_Tong'].mean().sort_values()
nhom_mapping = {
    cluster_means.index[0]: 'Nhóm 3: Yếu', 
    cluster_means.index[1]: 'Nhóm 2: Trung Bình', 
    cluster_means.index[2]: 'Nhóm 1: Khá/Giỏi'
}
df['Phan_Loai'] = df['Cluster_ID'].map(nhom_mapping)

cols = ['MSSV', 'Tên Sinh Viên', 'Diem_TB_Tong', 'Phan_Loai'] + [c for c in df.columns if c not in ['MSSV', 'Tên Sinh Viên', 'Diem_TB_Tong', 'Phan_Loai', 'Cluster_ID']]
df = df[cols]

# ====================================================
# 4. VẼ DASHBOARD (ĐÃ FIX LỖI LOẠN MÀU SẮC)
# ====================================================
print("⏳ Đang vẽ biểu đồ phân tích...")
pca = PCA(n_components=2)
pca_result = pca.fit_transform(diem_imputed)
df['PCA1'] = pca_result[:, 0]
df['PCA2'] = pca_result[:, 1]

# Tạo bộ TỪ ĐIỂN MÀU SẮC chuẩn để ép tất cả biểu đồ dùng chung
mau_chu_dao = {
    'Nhóm 1: Khá/Giỏi': '#2ecc71',  # Xanh lá
    'Nhóm 2: Trung Bình': '#f1c40f', # Vàng
    'Nhóm 3: Yếu': '#e74c3c'         # Đỏ
}
thu_tu_nhom = ['Nhóm 1: Khá/Giỏi', 'Nhóm 2: Trung Bình', 'Nhóm 3: Yếu']

fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle('DASHBOARD PHÂN CỤM KẾT QUẢ HỌC TẬP SINH VIÊN', fontsize=18, fontweight='bold')

# Bảng 1: Scatter Plot
sns.scatterplot(ax=axes[0, 0], data=df, x='PCA1', y='PCA2', hue='Phan_Loai', 
                palette=mau_chu_dao, hue_order=thu_tu_nhom, s=100, alpha=0.8, edgecolor='k')
axes[0, 0].set_title('1. Không gian 2D (PCA)', fontweight='bold')

# Bảng 2: Pie Chart
so_luong = df['Phan_Loai'].value_counts().reindex(thu_tu_nhom) # Ép sắp xếp theo thứ tự
mau_pie = [mau_chu_dao[nhom] for nhom in so_luong.index]
axes[0, 1].pie(so_luong, labels=so_luong.index, autopct='%1.1f%%', 
               colors=mau_pie, startangle=140, wedgeprops={'edgecolor': 'black', 'linewidth': 1})
axes[0, 1].set_title('2. Tỷ lệ phân bố sinh viên', fontweight='bold')

# Bảng 3: Boxplot
sns.boxplot(ax=axes[1, 0], data=df, x='Phan_Loai', y='Diem_TB_Tong', hue='Phan_Loai', 
            palette=mau_chu_dao, order=thu_tu_nhom, legend=False)
axes[1, 0].set_title('3. Phân bố Điểm TB (Boxplot)', fontweight='bold')
axes[1, 0].set_xlabel('')

# Bảng 4: Bar Chart
top_mon = df.columns[4:9] 
mon_means = df.groupby('Phan_Loai')[top_mon].mean().reindex(thu_tu_nhom).T
mon_means.plot(kind='bar', ax=axes[1, 1], color=[mau_chu_dao[col] for col in mon_means.columns], edgecolor='black')
axes[1, 1].set_title('4. Điểm TB một số môn', fontweight='bold')
axes[1, 1].tick_params(axis='x', rotation=15)
axes[1, 1].legend(title='Phân Loại')

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig('Dashboard_KMeans.png')

# 5. XUẤT FILE EXCEL VIP
print("⏳ Đang thiết kế file Excel báo cáo VIP...")

df_sorted = df.sort_values(by=['Phan_Loai', 'Diem_TB_Tong'], ascending=[True, False])
df_chi_tiet = df_sorted.drop(columns=['PCA1', 'PCA2'])

summary_df = df_sorted.groupby('Phan_Loai').agg(So_Sinh_Vien=('Phan_Loai', 'count'), Diem_TB_Nhom=('Diem_TB_Tong', 'mean'), Diem_Cao_Nhat=('Diem_TB_Tong', 'max'), Diem_Thap_Nhat=('Diem_TB_Tong', 'min')).reset_index()
summary_df[['Diem_TB_Nhom', 'Diem_Cao_Nhat', 'Diem_Thap_Nhat']] = summary_df[['Diem_TB_Nhom', 'Diem_Cao_Nhat', 'Diem_Thap_Nhat']].round(2)
# Ép bảng tổng hợp hiển thị đúng thứ tự Giỏi -> TB -> Yếu
summary_df['Phan_Loai'] = pd.Categorical(summary_df['Phan_Loai'], categories=thu_tu_nhom, ordered=True)
summary_df = summary_df.sort_values('Phan_Loai')

file_name = 'BaoCao_PhanCum_SV_HoanHao.xlsx'
with pd.ExcelWriter(file_name, engine='openpyxl') as writer:
    summary_df.to_excel(writer, sheet_name='Tong_Hop', index=False)
    df_chi_tiet.to_excel(writer, sheet_name='Chi_Tiet', index=False)
    
    workbook = writer.book
    sheet = workbook['Chi_Tiet']
    
    thin_border = Border(left=Side(style='thin'), right=Side(style='thin'), top=Side(style='thin'), bottom=Side(style='thin'))
    center_align = Alignment(horizontal='center', vertical='center')
    
    green_fill = PatternFill(start_color='C6EFCE', end_color='C6EFCE', fill_type='solid')
    yellow_fill = PatternFill(start_color='FFEB9C', end_color='FFEB9C', fill_type='solid')
    red_fill = PatternFill(start_color='FFC7CE', end_color='FFC7CE', fill_type='solid')
    green_font = Font(color='006100')
    yellow_font = Font(color='9C5700')
    red_font = Font(color='9C0006')

    for row in sheet.iter_rows(min_row=2):
        nhom = str(row[3].value) 
        for cell in row:
            cell.border = thin_border
            cell.alignment = center_align
            if 'Nhóm 1' in nhom:
                cell.fill = green_fill
                cell.font = green_font
            elif 'Nhóm 2' in nhom:
                cell.fill = yellow_fill
                cell.font = yellow_font
            elif 'Nhóm 3' in nhom:
                cell.fill = red_fill
                cell.font = red_font

    for cell in sheet[1]:
        cell.font = Font(bold=True)
        cell.border = thin_border
        cell.alignment = center_align
            
    for col in sheet.columns:
        max_length = 0
        column_letter = col[0].column_letter
        for cell in col:
            try:
                if len(str(cell.value)) > max_length:
                    max_length = len(str(cell.value))
            except:
                pass
        adjusted_width = min(max_length + 2, 28) 
        sheet.column_dimensions[column_letter].width = adjusted_width

    sheet.freeze_panes = 'E2' 

print(f"✅ XONG XUÔI 100%! Đã lưu file {file_name} và Dashboard_KMeans.png. Lần này màu sắc đã nét căng và chuẩn logic!")