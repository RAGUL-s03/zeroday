import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

FEATURE_NAMES = [
    'duration','protocol_type','service','flag','src_bytes','dst_bytes',
    'land','wrong_fragment','urgent','hot','num_failed_logins','logged_in',
    'num_compromised','root_shell','su_attempted','num_root','num_file_creations',
    'num_shells','num_access_files','num_outbound_cmds','is_host_login',
    'is_guest_login','count','srv_count','serror_rate','srv_serror_rate',
    'rerror_rate','srv_rerror_rate','same_srv_rate','diff_srv_rate',
    'srv_diff_host_rate','dst_host_count','dst_host_srv_count',
    'dst_host_same_srv_rate','dst_host_diff_srv_rate',
    'dst_host_same_src_port_rate','dst_host_srv_diff_host_rate',
    'dst_host_serror_rate','dst_host_srv_serror_rate',
    'dst_host_rerror_rate','dst_host_srv_rerror_rate'
]

# Load models
with open('rf_model.pkl', 'rb') as f:
    rf_model = pickle.load(f)
with open('iso_model.pkl', 'rb') as f:
    iso_model = pickle.load(f)
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

def preprocess_input(data: dict):
    le = LabelEncoder()
    cat_map = {
        'protocol_type': ['tcp', 'udp', 'icmp'],
        'service': ['http', 'ftp', 'smtp', 'ssh', 'dns',
                    'ftp_data', 'domain_u', 'auth', 'other'],
        'flag': ['SF', 'S0', 'REJ', 'RSTO', 'SH',
                 'RSTR', 'S1', 'S2', 'S3', 'OTH']
    }
    for col, classes in cat_map.items():
        le.classes_ = np.array(classes)
        val = data.get(col, classes[0])
        data[col] = le.transform([val])[0] if val in classes else 0

    row = [data.get(f, 0) for f in FEATURE_NAMES]
    row_scaled = scaler.transform([row])
    return row_scaled

def detect(data: dict):
    X = preprocess_input(data)

    rf_pred = rf_model.predict(X)[0]
    rf_prob = rf_model.predict_proba(X)[0][1] * 100

    iso_raw = iso_model.predict(X)[0]
    iso_pred = 1 if iso_raw == -1 else 0

    result = {
        'rf_result':  'ATTACK ⚠️'  if rf_pred  == 1 else 'Normal ✅',
        'iso_result': 'ANOMALY ⚠️' if iso_pred == 1 else 'Normal ✅',
        'confidence': f'{rf_prob:.1f}%',
        'zero_day_risk': 'HIGH' if iso_pred == 1 and rf_pred == 0 else
                         'CONFIRMED ATTACK' if rf_pred == 1 else 'LOW'
    }
    return result