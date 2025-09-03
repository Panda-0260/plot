import streamlit as st
import numpy as np
import io
import pandas as pd
import matplotlib.pyplot as plt
from io import BytesIO
from matplotlib.ticker import MultipleLocator
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()

# color_list = [
#         'red', 'green', 'blue', 'cyan', 'magenta', 'yellow', 'black', 'white', 'gray',
#         'orange', 'purple', 'brown', 'pink', 'lime', 'olive', 'navy', 'teal', 'maroon',
#         'gold', 'silver', 'coral', 'salmon', 'orchid', 'plum', 'tan',
#         'chocolate', 'crimson', 'indigo', 'ivory', 'khaki', 'lavender', 'lightblue',
#         'lightgreen', 'lightpink', 'lightsalmon', 'lightgray', 'mediumblue', 'mediumorchid',
#         'mediumseagreen', 'mediumslateblue', 'mediumvioletred', 'midnightblue',
#         'mintcream', 'mistyrose', 'navajowhite', 'oldlace', 'orange', 'orangered',
#         'palegreen', 'paleturquoise', 'peachpuff'
#     ]
# ---------- FT-IR ----------
def read_ft_ir_files(uploaded_files):
    df_list = []
    for file in uploaded_files:
        df = pd.read_csv(file, header=None)
        df.columns = ['Wavenumber', 'Absorption']
        df["file_name"] = file.name
        df_list.append(df)
    df_all = pd.concat(df_list, ignore_index=True)
    return df_all

# ---------- Raman (single) ----------
def read_raman_single_files(uploaded_files):
    df_list = []
    for file in uploaded_files:
        file.seek(0)
        first_line = file.readline().decode()
        file.seek(0)
        if ',' in first_line and 'Wave' in first_line:
            df = pd.read_csv(file)
            df = df.drop(columns=[col for col in df.columns if col.lower() == 'none'])
            df = df.rename(columns={"Wave": "Raman shift", "Intensity": "Intensity"})
        elif '#' in first_line and '\t' in first_line:
            df = pd.read_csv(file, delim_whitespace=True)
            df = df.rename(columns={"#Wave": "Raman shift", "#Intensity": "Intensity"})
        else:
            continue
        df["file_name"] = file.name
        df_list.append(df)
    if df_list:
        df_all = pd.concat(df_list, ignore_index=True)
        return df_all
    else:
        return None

# ---------- Raman (mapping) ----------
def read_raman_mapping_files(uploaded_files):
    df_list = []
    for file in uploaded_files:
        df = pd.read_csv(file, delim_whitespace=True)
        df = df.rename(columns={"#Wave":"Raman shift", "#Intensity":"Intensity"})
        df["file_name"] = file.name
        df["Position"] = df["#X"].astype(str) + "," + df["#Y"].astype(str)
        df["Position_Code"] = le.fit_transform(df["Position"])
        df = df.drop(columns=["#X", "#Y"])
        df_list.append(df)

    df_all = pd.concat(df_list, ignore_index=True)
    df_avg = average_raman_mapping(df_all)  # หาค่าเฉลี่ย
    return df_all, df_avg  # ส่งกลับทั้ง raw และ averaged

def average_raman_mapping(df_all):
    df_avg = (
        df_all
        .groupby(['file_name', 'Raman shift'], as_index=False)
        .agg({'Intensity': 'mean'})
    )

    return df_avg

# ---------- THz-TDS ----------
def read_thz_files(uploaded_files):
    td_list = []
    fft_list = []
    for file in uploaded_files:
        td_data = pd.read_csv(file, header=None, delimiter=',')
        td_data.columns = ['Time(ps)', 'Intensity(a.u.)']
        td_data["file_name"] = file.name

        signal = td_data['Intensity(a.u.)'].to_numpy()
        n = len(signal)
        time = td_data['Time(ps)'].to_numpy()
        time_step = time[1] - time[0]
        fft_result = np.fft.rfft(signal)
        freq = np.fft.rfftfreq(n, d=time_step)
        fft_df = pd.DataFrame({
            'Frequency(THz)': freq,
            'NEW_Intensity(a.u.)': np.abs(fft_result),
            'file_name': file.name
        })
        td_list.append(td_data)
        fft_list.append(fft_df)
    td_all =  pd.concat(td_list, ignore_index=True)
    fft_all = pd.concat(fft_list, ignore_index=True)
    return td_all, fft_all

# ---------- Spectro syrup ----------
def read_spectro(uploaded_files):
    df_list = []

    for file in uploaded_files:
        # ลองอ่านหัวไฟล์ก่อน
        head = file.read(1024).decode("utf-8", errors="ignore")
        file.seek(0)  # ย้อนกลับไปจุดเริ่มของไฟล์

        if "[Data]" in head:
            # ------- กรณีไฟล์มีรูปแบบ [Data] -------
            lines = file.read().decode("utf-8", errors="ignore").splitlines()
            data_start = next(i for i, line in enumerate(lines) if line.strip() == "[Data]") + 1
            data_lines = [line for line in lines[data_start:] if line.strip() and line.strip() != "[EndOfFile]"]
            data_str = "\n".join(data_lines)
            df = pd.read_csv(io.StringIO(data_str), sep=";")
            df.columns = ["Wavenumber", "Absorption"]

        else:
            # ------- CSV ปกติ -------
            df = pd.read_csv(file)

            # ✅ เพิ่มตรงนี้!
            x_candidates = ["Wavelength", "Wavelength (nm)", "Wavelengt", "Wavenumber"]
            y_candidates = ["Intensity", "Absorption", "Reflectance"]

            x_col = next((c for c in df.columns if c in x_candidates), None)
            y_col = next((c for c in df.columns if c in y_candidates), None)

            if not x_col or not y_col:
                if df.shape[1] >= 2:
                    x_col = df.columns[0]
                    y_col = df.columns[1]
                else:
                    raise ValueError(f"ไม่พบคอลัมน์ x หรือ y ที่คุ้นเคยในไฟล์: {file.name}")

            # ✅ แล้วใช้ rename ได้เลย
            df = df[[x_col, y_col]].copy()
            df.rename(columns={x_col: "Wavenumber", y_col: "Absorption"}, inplace=True)

        # ทำความสะอาดตัวเลข
        for c in ["Wavenumber", "Absorption"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")

        df = df.dropna(subset=["Wavenumber", "Absorption"])
        df = df.sort_values("Wavenumber").reset_index(drop=True)

        # เพิ่มชื่อไฟล์เข้าไป
        df["file_name"] = file.name
        df_list.append(df)

        # อย่าลืม seek(0) อีกครั้งหากคุณต้องใช้ไฟล์นั้นซ้ำที่อื่น

    # รวมทุก DataFrame เป็นอันเดียว
    df_all = pd.concat(df_list, ignore_index=True)

    return df_all

##
# ------------------ plot
##

# ---------- FT-IR ----------
def plot_ft_ir(df):
    fig, ax = plt.subplots()
    for name in df["file_name"].unique():
        df_file = df[df["file_name"] == name]
        # ax.plot(df_file["Wavenumber (mn)"], df_file["Intensity"], label=name)
        ax.plot(df_file["Wavenumber"], df_file["Absorption"], label=name)
    ax.set_xlabel("Wavenumber (cm⁻¹)")
    ax.set_ylabel("Absorption")
    ax.legend(loc='best', fontsize='small', frameon=False)
    return fig

# ---------- Raman (single) ----------
def plot_raman_single(df):
    fig, ax = plt.subplots()
    for name in df["file_name"].unique():
        df_file = df[df["file_name"] == name]
        ax.plot(df_file["Raman shift"], df_file["Intensity"], label=name)
    ax.set_xlabel("Raman shift (cm⁻¹)")
    ax.set_ylabel("Intensity")
    ax.legend(loc='best', fontsize='small', frameon=False)
    return fig

# ---------- Raman (mapping) ----------
def plot_raman_avg(df_avg):
    fig, ax = plt.subplots(figsize=(10, 6))
    for file_name in df_avg["file_name"].unique():
        df_file = df_avg[df_avg["file_name"] == file_name]
        ax.plot(df_file["Raman shift"], df_file["Intensity"], label=file_name)
    ax.set_xlabel("Raman shift (cm⁻¹)")
    ax.set_ylabel("Average Intensity")
    ax.set_title("Raman Spectra (Averaged by File)")
    ax.legend(loc='best', fontsize='small', frameon=False)
    return fig

# ---------- THz-TDS ----------
def plot_thz(td_all, fft_all):
    fig, (ax1,ax2) = plt.subplots(1, 2, figsize = (14,5))
    for name in td_all["file_name"].unique():
        df_file = td_all[td_all["file_name"] == name]
        ax1.plot(df_file['Time(ps)'], df_file['Intensity(a.u.)'], label=name)
    ax1.set_xlabel("Time(ps)")
    ax1.set_ylabel("Intensity (a.u.)")

    for name in fft_all["file_name"].unique():
        df_file = fft_all[fft_all["file_name"] == name]
        ax2.plot(df_file["Frequency(THz)"], df_file["NEW_Intensity(a.u.)"], label=name)
    ax2.set_xlabel("Frequency (THz)")
    ax2.set_ylabel("Intensity (a.u.)")
    ax2.legend(loc='best', fontsize='small', frameon=False)
    return fig

def plot_spectro1(df):
    fig, ax = plt.subplots(figsize=(20, 12), dpi=150)

    for i, name in enumerate(df["file_name"].unique()):
        df_file = df[df["file_name"] == name]

        # ✅ กรองเฉพาะ Wavenumber >= 350
        df_file = df_file[df_file["Wavenumber"] >= 350]

        ax.plot(df_file["Wavenumber"], df_file["Absorption"], linewidth=5, alpha=0.9, label=name)

    ax.set_xlabel("Wavelength (nm)", fontsize=32)
    ax.set_ylabel("Intensity (a.u.)", fontsize=32)

    ax.set_ylim(-0.01, 0.9)

    # ✅ แกน Y: Major ทุก 0.1, Minor ทุก 0.05
    ax.yaxis.set_major_locator(MultipleLocator(0.1))
    ax.yaxis.set_minor_locator(MultipleLocator(0.05))

    # ✅ เปิด grid ทั้ง major และ minor
    ax.grid(True, which='major', linestyle='--', linewidth=1, alpha=0.7)
    ax.grid(True, which='minor', linestyle=':', linewidth=0.7, alpha=0.4)
    
    ax.legend(loc='best', fontsize='small', frameon=False)

    return fig


# Session state setup
if 'latest_df' not in st.session_state:
    st.session_state.latest_df = None
if 'latest_spectrum_type' not in st.session_state:
    st.session_state.latest_spectrum_type = None

st.title("📊 Plot Data")

spectrum_type = st.selectbox("เลือกเครื่องมือสำหรับอ่านไฟล์", ["กรุณาเลือก", "FT-IR", "Raman", "THz-TDS", "CCS200(Syrup)"])

# ตั้งค่าเริ่มต้นสำหรับ raman_type
if "raman_type" not in st.session_state:
    st.session_state.raman_type = None

if spectrum_type == "กรุณาเลือก":
    st.info("โปรดเลือกเครื่องมือ")
else:
    if spectrum_type == "Raman":
        st.session_state.raman_type = st.radio("เลือกประเภทไฟล์ Raman", ["single", "mapping"])
    else:
        st.session_state.raman_type = None

    uploaded_files = st.file_uploader("อัปโหลดไฟล์", type=["csv", "txt", "dpt"], accept_multiple_files=True)

    if uploaded_files:
        fig = None

        if spectrum_type == "FT-IR":
            df = read_ft_ir_files(uploaded_files)
            fig = plot_ft_ir(df)
            st.session_state.latest_df = df
            st.session_state.latest_spectrum_type = spectrum_type

        elif spectrum_type == "Raman":
            if st.session_state.raman_type == "single":
                df = read_raman_single_files(uploaded_files)
                fig = plot_raman_single(df)
                st.session_state.latest_df = df
                st.session_state.latest_spectrum_type = spectrum_type
            else:
                df_all, df = read_raman_mapping_files(uploaded_files)
                fig = plot_raman_avg(df_all)
                st.session_state.latest_df = df
                st.session_state.latest_spectrum_type = spectrum_type

        elif spectrum_type == "THz-TDS":
            td_all, fft_all = read_thz_files(uploaded_files)
            fig = plot_thz(td_all, fft_all)
            st.session_state.latest_df = fft_all
            st.session_state.latest_spectrum_type = spectrum_type

        elif spectrum_type == "CCS200(Syrup)":
            df = read_spectro(uploaded_files)
            fig = plot_spectro1(df)
            st.session_state.latest_df = df
            st.session_state.latest_spectrum_type = spectrum_type

        # แสดงข้อมูลและกราฟ
        st.write("### ตัวอย่างข้อมูล:")
        st.write(st.session_state.latest_df.head())
        st.pyplot(fig)

        # เพิ่ม input ให้ผู้ใช้ตั้งชื่อไฟล์
        file_name_input = st.text_input("🔤 ตั้งชื่อไฟล์ภาพ (ไม่ต้องใส่นามสกุล)", value="spectrum_plot")

        if fig is not None and file_name_input:
            buf = BytesIO()
            fig.savefig(buf, format="png")
            buf.seek(0)

            file_name = file_name_input
            if not file_name.lower().endswith(".png"):
                file_name += ".png"

            st.download_button(
                label="📥 ดาวน์โหลดกราฟเป็น PNG",
                data=buf,
                file_name=file_name,
                mime="image/png"
            )
