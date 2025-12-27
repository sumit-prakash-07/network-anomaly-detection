import pandas as pd
import numpy as np
import os
import glob

def load_and_process_cicids2017(data_dir):
    """
    Loads the CIC-IDS2017 dataset from multiple CSV files in the data directory.
    """
    
    # Check if data_dir is a file or directory
    if os.path.isfile(data_dir):
        # If a specific file is passed, use its directory
        data_dir = os.path.dirname(data_dir)
        
    print(f"Looking for CSV files in {data_dir}...")
    
    # Pattern to match the CIC-IDS2017 CSV files
    csv_files = glob.glob(os.path.join(data_dir, "*.csv"))
    
    if not csv_files:
        print(f"No CSV files found in {data_dir}. Generating MOCK data...")
        # Fallback to mock generation if no files found (same as before)
        return generate_mock_data(os.path.join(data_dir, "CIC-IDS2017_mock.csv"))
        
    print(f"Found {len(csv_files)} CSV files. Loading...")
    
    dfs = []
    for f in csv_files:
        try:
            print(f"Loading {os.path.basename(f)}...")
            # Read CSV
            # specific encoding might be needed for some files in this dataset, usually 'cp1252' or 'utf-8'
            # We'll try default first.
            df_chunk = pd.read_csv(f)
            dfs.append(df_chunk)
        except Exception as e:
            print(f"Error loading {f}: {e}")
            
    if not dfs:
        return None
        
    print("Concatenating datasets...")
    df = pd.concat(dfs, ignore_index=True)
    
    # Basic cleaning
    print("Cleaning data...")
    # Strip whitespace from column names
    df.columns = df.columns.str.strip()
    
    # Replace Inf with NaN and drop NaNs
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()
    
    print(f"Total samples loaded: {len(df)}")
    return df

def generate_mock_data(filepath):
    # ... (Keep the previous mock generation logic or simplified version)
    columns = [
        'Destination Port', 'Flow Duration', 'Total Fwd Packets', 'Total Backward Packets',
        'Total Length of Fwd Packets', 'Total Length of Bwd Packets', 'Fwd Packet Length Max',
        'Fwd Packet Length Min', 'Bwd Packet Length Max', 'Bwd Packet Length Min',
        'Flow Bytes/s', 'Flow Packets/s', 'Flow IAT Mean', 'Flow IAT Std', 'Flow IAT Max', 'Flow IAT Min',
        'Fwd IAT Total', 'Bwd IAT Total', 'Fwd Header Length', 'Bwd Header Length',
        'Fwd Packets/s', 'Bwd Packets/s', 'Min Packet Length', 'Max Packet Length',
        'Packet Length Mean', 'Packet Length Std', 'Packet Length Variance',
        'FIN Flag Count', 'SYN Flag Count', 'RST Flag Count', 'PSH Flag Count', 'ACK Flag Count',
        'URG Flag Count', 'CWE Flag Count', 'ECE Flag Count', 'Down/Up Ratio',
        'Average Packet Size', 'Avg Fwd Segment Size', 'Avg Bwd Segment Size',
        'Init_Win_bytes_forward', 'Init_Win_bytes_backward', 'act_data_pkt_fwd',
        'min_seg_size_forward', 'Active Mean', 'Active Std', 'Active Max', 'Active Min',
        'Idle Mean', 'Idle Std', 'Idle Max', 'Idle Min', 'Label'
    ]
    
    print(f"Generating MOCK CIC-IDS2017 dataset...")
    num_samples = 10000
    data = {col: np.random.rand(num_samples) * 100 for col in columns if col != 'Label'}
    
    labels = ['BENIGN'] * 8000 + \
             ['DDoS'] * 1000 + \
             ['PortScan'] * 500 + \
             ['Bot'] * 200 + \
             ['Web Attack - Brute Force'] * 100 + \
             ['Web Attack - XSS'] * 100 + \
             ['Web Attack - Sql Injection'] * 100
             
    data['Label'] = np.random.choice(labels, num_samples)
    df = pd.DataFrame(data)
    
    # Make some features realistic
    mask_ddos = df['Label'] == 'DDoS'
    df.loc[mask_ddos, 'Flow Packets/s'] = df.loc[mask_ddos, 'Flow Packets/s'] * 100
    
    df.to_csv(filepath, index=False)
    return df

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(current_dir, "..", "data")
    
    df = load_and_process_cicids2017(data_dir)
    if df is not None:
        print("Data Shape:", df.shape)
        print("Labels distribution:")
        print(df['Label'].value_counts())
