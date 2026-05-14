import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import pickle

COLUMNS = [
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
    'dst_host_rerror_rate','dst_host_srv_rerror_rate','label','difficulty'
]

def load_and_preprocess():
    print("[*] Loading dataset...")

    # ── Read file and skip ARFF header lines
    rows = []
    data_section = False

    with open('KDDTrain+.csv', 'r') as f:
        for line in f:
            line = line.strip()
            if line.lower() == '@data':
                data_section = True
                continue
            if data_section and line != '':
                rows.append(line.split(','))

    # ── If no @data found, it is a normal CSV
    if not rows:
        df = pd.read_csv(
            'KDDTrain+.csv',
            names=COLUMNS,
            on_bad_lines='skip',
            engine='python'
        )
    else:
        df = pd.DataFrame(rows)
        num_cols = df.shape[1]
        df = df.iloc[:, :num_cols]
        df.columns = COLUMNS[:num_cols]

    print(f"[*] Loaded {len(df)} rows")

    # ── Drop difficulty column if exists
    if 'difficulty' in df.columns:
        df.drop('difficulty', axis=1, inplace=True)

    # ── Label: normal=0, attack=1
    df['label'] = df['label'].apply(
        lambda x: 0 if str(x).strip().lower() == 'normal' else 1
    )

    # ── Encode categorical columns
    le = LabelEncoder()
    for col in ['protocol_type', 'service', 'flag']:
        df[col] = le.fit_transform(df[col].astype(str))

    # ── Convert all to numeric
    X = df.drop('label', axis=1)
    X = X.apply(pd.to_numeric, errors='coerce').fillna(0)
    y = df['label']

    # ── Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)

    return X_scaled, y, X.columns.tolist()


def train_models():
    X, y, feature_names = load_and_preprocess()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ── Random Forest
    print("[*] Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=100, random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)
    print("\n[Random Forest Results]")
    print(classification_report(
        y_test, rf_preds, target_names=['Normal', 'Attack']
    ))

    # ── Isolation Forest
    print("[*] Training Isolation Forest (Zero-Day Detector)...")
    iso = IsolationForest(
        contamination=0.1, random_state=42, n_jobs=-1
    )
    iso.fit(X_train)
    iso_preds = iso.predict(X_test)
    iso_preds = [1 if p == -1 else 0 for p in iso_preds]
    print("\n[Isolation Forest Results]")
    print(classification_report(
        y_test, iso_preds, target_names=['Normal', 'Attack']
    ))

    # ── Save models
    with open('rf_model.pkl', 'wb') as f:
        pickle.dump(rf, f)
    with open('iso_model.pkl', 'wb') as f:
        pickle.dump(iso, f)

    print("\n[✓] Models saved successfully!")


if __name__ == '__main__':
    train_models()