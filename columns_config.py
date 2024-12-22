import pandas as pd
import joblib
import os

columns = ['month', 'day', 'hour', 'minute', 'second', 'day_of_week_Monday', 'day_of_week_Tuesday', 'day_of_week_Wednesday', 'day_of_week_Thursday', 'day_of_week_Friday', 'day_of_week_Saturday', 'day_of_week_Sunday', 'is_holiday_Yes', 'is_holiday_No']

df = pd.DataFrame(columns=columns)

print(df)

columns_path = "scripts/sensor_columns.pkl"

if os.path.exists(columns_path):
    os.remove(columns_path)

joblib.dump(df.columns, columns_path)
