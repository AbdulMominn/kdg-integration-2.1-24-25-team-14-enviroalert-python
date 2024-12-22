import pandas as pd
import numpy as np
import psycopg2
import joblib
import os
import re
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

print("--------------------------------------------")
print("             Training the models            ")
print("--------------------------------------------")

model_path = "scripts/decision_tree_model_{}.pkl"
feature_columns = joblib.load('scripts/sensor_columns.pkl')

all_days_of_week = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

DB_NAME = "postgres"
DB_USER = "alerter"
DB_PASSWORD = "KdGteam_14"
DB_HOST = "10.134.178.164"
DB_PORT = "5432"

def is_holiday(date, year):
    holidays = {
            "Autumn Break": (pd.Timestamp(f'{year}-10-28'), pd.Timestamp(f'{year}-11-03')),
            "Christmas Break": (pd.Timestamp(f'{year}-12-22'), pd.Timestamp(f'{year + 1}-01-05')),
            "Carnival Break": (pd.Timestamp(f'{year}-02-19'), pd.Timestamp(f'{year}-02-25')),
            "Easter Break": (pd.Timestamp(f'{year}-04-01'), pd.Timestamp(f'{year}-04-15')),
            "Summer Break": (pd.Timestamp(f'{year}-07-01'), pd.Timestamp(f'{year}-08-31'))
            }

    for holiday, (start, end) in holidays.items():
        if start.date() <= date <= end.date():
            return 'Yes'
    return 'No'

try:
    conn = psycopg2.connect(
            dbname=DB_NAME,
            user=DB_USER,
            password=DB_PASSWORD,
            host=DB_HOST,
            port=DB_PORT,
            )

    print("Connection successful.")

    query = "SELECT sd.*, u.username FROM sensor_data sd LEFT JOIN sensors s ON sd.mac_address = s.mac_address LEFT JOIN users u ON s.user_id = u.user_id"
    data = pd.read_sql_query(query, conn)
    print("Data loaded successfully:")
    print(data.head())
except Exception as e:
    print("An error occurred:", e)

finally:
    if 'conn' in locals() and conn:
        conn.close()
        print("Database connection closed.")

data = data.drop(columns=['sensor_data_id', 'ip_address'])
data['co_level'] = data['co_level'].astype(float)
data['lpg_level'] = data['lpg_level'].astype(float)
data['smoke_level'] = data['smoke_level'].astype(float)
data['mac_address'] = data['mac_address'].astype(str)
data['username'] = data['username'].astype(str)
data['timestamp'] = pd.to_datetime(data['timestamp'])
data['timestamp_numeric'] = data['timestamp'].view('int64') / 10**9
data = data.dropna()
data['year'] = data['timestamp'].dt.year
data['month'] = data['timestamp'].dt.month
data['day'] = data['timestamp'].dt.day
data['hour'] = data['timestamp'].dt.hour
data['minute'] = data['timestamp'].dt.minute
data['second'] = data['timestamp'].dt.second
data['day_of_week'] = data['timestamp'].apply(lambda x: x.day_name())
data['is_holiday'] = data['timestamp'].apply(lambda x: is_holiday(x.date(), x.year))
data = data.drop(columns=['timestamp'])

mac_addresses = data['mac_address'].unique()

for mac in mac_addresses:
    print(f"Training model for mac_address: {mac}")

    mac_data = data[data['mac_address'] == mac]

    X = mac_data[['month', 'day', 'hour', 'minute', 'second', 'day_of_week', 'is_holiday', 'mac_address', 'username']]
    y = mac_data[['co_level', 'lpg_level', 'smoke_level']]

    X = pd.get_dummies(X, columns=['day_of_week', 'is_holiday', 'mac_address', 'username'], drop_first=True)

    for day in all_days_of_week:
        if f"day_of_week_{day}" not in X.columns:
            X[f"day_of_week_{day}"] = 0

    if "is_holiday_Yes" not in X.columns:
        X["is_holiday_Yes"] = 0

    if "is_holiday_No" not in X.columns:
        X["is_holiday_No"] = 0

    X = X.reindex(columns=feature_columns, fill_value=0)

    model = DecisionTreeRegressor(
            max_depth=13,
            min_samples_leaf=3,
            min_samples_split=2)

    model.fit(X, y)

    model_filename = model_path.format(mac)

    #only for windows
    safe_filename = re.sub(r'[<>:"|?*]', '_', model_filename)

    if os.path.exists(safe_filename):
        os.remove(safe_filename)

    joblib.dump(model, safe_filename)
    print(f"Model saved for {mac}")

print("--------------------------------------------")
print("           Model training finished          ")
print("--------------------------------------------")
