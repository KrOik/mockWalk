import csv
import numpy as np

def load_data(file_path):
    timestamps = []
    x = []
    y = []
    z = []
    try:
        with open(file_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                timestamps.append(int(row['timestamp_ns']))
                x.append(float(row['x']))
                y.append(float(row['y']))
                z.append(float(row['z']))
    except FileNotFoundError:
        print(f"File not found: {file_path}")
        return None
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return None
    return {'t': np.array(timestamps), 'x': np.array(x), 'y': np.array(y), 'z': np.array(z)}
