import streamlit as st
import pandas as pd
import numpy as np
import pulp

# 1. Modern Page Configuration
st.set_page_config(
    page_title="SkinIO | Connection to Care", 
    page_icon="🩺", 
    layout="wide"
)

# 2. Modern Custom Styling (Clean Light/Dark Healthcare Aesthetic)
st.markdown("""
    <style>
    /* Global Reset & Typography */
    .stApp {
        background-color: #0b0f19;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    
    /* Header Card */
    .header-box {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        padding: 24px;
        border-radius: 16px;
        border: 1px solid #334155;
        margin-bottom: 24px;
    }
    .header-title {
        color: #f8fafc;
        font-size: 26px;
        font-weight: 700;
        margin: 0;
    }
    .header-subtitle {
        color: #94a3b8;
        font-size: 14px;
        margin-top: 4px;
    }

    /* Metric Cards */
    .metric-card {
        background-color: #1e293b;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #334155;
        text-align: center;
    }
    .metric-value {
        font-size: 24px;
        font-weight: 700;
        color: #38bdf8;
    }
    .metric-label {
        font-size: 12px;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    /* Patient Match Cards */
    .patient-card {
        background-color: #1e293b;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #334155;
        margin-bottom: 16px;
    }
    .badge-primary {
        background-color: #0284c7;
        color: #ffffff;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 600;
    }
    .badge-insurance {
        background-color: #334155;
        color: #e2e8f0;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 12px;
    }
    
    /* Button Styling */
    .stButton>button {
        border-radius: 8px;
        font-weight: 600;
    }
    </style>
""", unsafe_allow_html=True)

# 3. Clean Header
st.markdown("""
    <div class="header-box">
        <div class="header-title">🩺 Connection to Care (C2C)</div>
        <div class="header-subtitle">Automated Patient Matching & Expedited Care Scheduling</div>
    </div>
""", unsafe_allow_html=True)

# 4. Data Generator & Matching Logic
@st.cache_data
def run_matchmaker():
    np.random.seed(42)
    num_patients, num_doctors = 100, 25
    insurances = ['Aetna', 'Cigna', 'BlueCross', 'UnitedHealthcare', 'Medicare']

    patients = pd.DataFrame({
        'Patient_ID': [f"P-{1000 + i}" for i in range(num_patients)],
        'lat': np.random.uniform(40.65, 40.85, num_patients),
        'lon': np.random.uniform(-74.05, -73.80, num_patients),
        'Insurance': np.random.choice(insurances, num_patients)
    })

    doctors = pd.DataFrame({
        'Clinic_ID': [f"Clinic {chr(65 + j)}" for j in range(num_doctors)],
        'lat': np.random.uniform(40.65, 40.85, num_doctors),
        'lon': np.random.uniform(-74.05, -73.80, num_doctors),
        'Accepted_Insurances': [
            list(np.random.choice(insurances, np.random.randint(2, 5), replace=False)) 
            for _ in range(num_doctors)
        ],
        'Capacity': np.random.randint(4, 7, num_doctors)
    })

    # Optimization Engine
    prob = pulp.LpProblem("C2C_Matching", pulp.LpMinimize)
    x = pulp.LpVariable.dicts("match", ((i, j) for i in patients.index for j in doctors.index), cat='Binary')

    objective_terms = []
    for i in patients.index:
        for j in doctors.index:
            dist = np.sqrt((patients.loc[i, 'lat'] - doctors.loc[j, 'lat'])**2 + 
                           (patients.loc[i, 'lon'] - doctors.loc[j, 'lon'])**2) * 69
            if patients.loc[i, 'Insurance'] in doctors.loc[j, 'Accepted_Insurances']:
                objective_terms.append(dist * x[i, j])
            else:
                prob += x[i, j] == 0

    prob += pulp.lpSum(objective_terms)

    for i in patients.index:
        prob += pulp.lpSum(x[i, j] for j in doctors.index) == 1

    for j in doctors.index:
        prob += pulp.lpSum(x[i, j] for i in patients.index) <= doctors.loc[j, 'Capacity']

    prob.solve(pulp.PULP_CBC_CMD(msg=False))

    primary_matches = {}
    for i in patients.index:
        for j in doctors.index:
            if x[i, j].varValue == 1.0:
                primary_matches[i] = j

    results = []
    for i in patients.index:
        p_rec = patients.loc[i]
        compat = []
        for j in doctors.index:
            d_rec = doctors.loc[j]
            if p_rec['Insurance'] in d_rec['Accepted_Insurances']:
                dist = np.sqrt((p_rec['lat'] - d_rec['lat'])**2 + (p_rec['lon'] - d_rec['lon'])**2) * 69
                compat.append({
                    'Clinic_ID': d_rec['Clinic_ID'],
                    'Distance': round(dist, 1),
                    'Is_Primary': (j == primary_matches[i])
                })
        
        compat = sorted(compat, key=lambda c: c['Distance'])
        primary = next((c for c in compat if c['Is_Primary']), compat[0])
        backups = [c for c in compat if not c['Is_Primary']][:2]

        results.append({
            'Patient_ID': p_rec['Patient_ID'],
            'Insurance': p_rec['Insurance'],
            'lat': p_rec['lat'],
            'lon': p_rec['lon'],
            'Primary_Clinic': primary['Clinic_ID'],
            'Primary_Distance': primary['Distance'],
            'Backup_1': f"{backups[0]['Clinic_ID']} ({backups[0]['Distance']} mi)" if len(backups) > 0 else "N/A",
            'Backup_2': f"{backups[1]['Clinic_ID']} ({backups[1]['Distance']} mi)" if len(backups) > 1 else "N/A",
            'All_Backups': [f"{b['Clinic_ID']} ({b['Distance']} mi)" for b in backups]
        })

    return pd.DataFrame(results), doctors

# Run Matching Engine
patients_df, doctors_df = run_matchmaker()

# 5. Top Key Performance Indicators
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f'<div class="metric-card"><div class="metric-value">{len(patients_df)}</div><div class="metric-label">Urgent Patients</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="metric-card"><div class="metric-value">{len(doctors_df)}</div><div class="metric-label">Partner Clinics</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown(f'<div class="metric-card"><div class="metric-value">{patients_df["Primary_Distance"].mean():.1f} mi</div><div class="metric-label">Avg Travel Distance</div></div>', unsafe_allow_html=True)
with c4:
    st.markdown('<div class="metric-card"><div class="metric-value" style="color:#10b981;">100%</div><div class="metric-label">Matched Status</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# 6. Main Dashboard View
col_left, col_right = st.columns([1.2, 1])

with col_left:
    st.subheader("📋 Scheduled Matches")
    
    # Simple Search Filter
    search_query = st.text_input("🔍 Search by Patient ID or Insurance:", "", placeholder="e.g. P-1005 or Aetna")
    
    filtered_df = patients_df.copy()
    if search_query:
        filtered_df = filtered_df[
            filtered_df['Patient_ID'].str.contains(search_query, case=False) |
            filtered_df['Insurance'].str.contains(search_query, case=False)
        ]

    # Clean Table
    st.dataframe(
        filtered_df[['Patient_ID', 'Insurance', 'Primary_Clinic', 'Primary_Distance', 'Backup_1']],
        column_config={
            "Patient_ID": "Patient",
            "Insurance": "Insurance Network",
            "Primary_Clinic": "Recommended Clinic",
            "Primary_Distance": "Distance (mi)",
            "Backup_1": "Backup Option"
        },
        use_container_width=True,
        hide_index=True,
        height=400
    )

    # Simple CSV Export
    csv = filtered_df[['Patient_ID', 'Insurance', 'Primary_Clinic', 'Primary_Distance', 'Backup_1', 'Backup_2']].to_csv(index=False)
    st.download_button("📥 Export Schedule to CSV", data=csv, file_name="c2c_schedule.csv", mime="text/csv")

with col_right:
    st.subheader("👤 Patient Details & Override")
    
    selected_id = st.selectbox("Select Patient File:", patients_df['Patient_ID'])
    patient = patients_df[patients_df['Patient_ID'] == selected_id].iloc[0]

    st.markdown(f"""
        <div class="patient-card">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <h3 style="color:#f8fafc; margin:0;">{patient['Patient_ID']}</h3>
                <span class="badge-insurance">{patient['Insurance']}</span>
            </div>
            <hr style="border-color:#334155; margin:12px 0;">
            <p style="color:#94a3b8; margin-bottom:6px;">Recommended Match:</p>
            <div style="display:flex; align-items:center; gap:10px;">
                <span class="badge-primary" style="font-size:14px;">{patient['Primary_Clinic']}</span>
                <span style="color:#cbd5e1;">({patient['Primary_Distance']} miles away)</span>
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.write("**Alternative Recommendations:**")
    if patient['All_Backups']:
        for b in patient['All_Backups']:
            st.write(f"• {b}")
    else:
        st.write("No additional compatible clinics in immediate distance.")

    st.markdown("<br>", unsafe_allow_html=True)
    
    # Clean Manual Override
    with st.expander("✏️ Change Assigned Clinic"):
        options = [patient['Primary_Clinic']] + [b.split(' (')[0] for b in patient['All_Backups']]
        new_choice = st.selectbox("Choose different clinic:", options)
        if st.button("Save Choice", type="primary"):
            st.success(f"Updated {patient['Patient_ID']} to {new_choice}!")
