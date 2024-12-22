import joblib
import numpy as np
import pandas as pd
import psycopg2
import requests
from datetime import datetime, timedelta
import os
import re

print("--------------------------------------------")
print("        Predicting data & notifying         ")
print("--------------------------------------------")

feature_columns = joblib.load('scripts/sensor_columns.pkl')

DB_NAME = "postgres"
DB_USER = "alerter"
DB_PASSWORD = "KdGteam_14"
DB_HOST = "10.134.178.164"
DB_PORT = "5432"

thresholds = {
        'co_level': 50,
        'lpg_level': 100,
        'smoke_level': 200
        }

notification_url = "http://localhost:8080/api/notify"

all_days_of_week = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

try:
    conn = psycopg2.connect( 
            dbname=DB_NAME, 
            user=DB_USER, 
            password=DB_PASSWORD, 
            host=DB_HOST, 
            port=DB_PORT 
            )

    print("Connection successful.")

    cursor = conn.cursor()
    cursor.execute("DELETE FROM sensor_predictions;")
#    cursor.execute("ALTER SEQUENCE sensor_predictions_id_seq RESTART WITH 1;")
    conn.commit()

    print("Existing records cleared from the table.")
except Exception as e:
    print("An error occurred:", e)
    exit()

def serialize_datetime(data):
    for key, value in data.items():
        if isinstance(value, datetime):
            data[key] = value.strftime("%Y-%m-%d %H:%M:%S")
    return data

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

def send_notification(sensor_data):
    try:
        sensor_data = serialize_datetime(sensor_data)
        response = requests.post(notification_url, json=sensor_data)
        if response.status_code == 200:
            print("Notification sent successfully.")
        else:
            print(f"Failed to send notification: {response.status_code}, {response.text}")
    except Exception as e:
        print(f"Error sending notification: {e}")

def generate_predictions_for_day(date, mac_address, username):
    predictions_list = []

    current_time = datetime(date.year, date.month, date.day, 0, 0)
    end_time = datetime(date.year, date.month, date.day, 23, 30)

    while current_time <= end_time:
        data_new = { 
                'month': [current_time.month], 
                'day': [current_time.day], 
                'hour': [current_time.hour], 
                'minute': [current_time.minute], 
                'second': [current_time.second], 
                'day_of_week': [pd.Timestamp(current_time).day_name()],
                'is_holiday': [is_holiday(current_time.date(), current_time.year)],
                'mac_address': [mac_address],
                'username': [username]
                }

        X_new = pd.DataFrame(data_new)

        X_new = pd.get_dummies(X_new, columns=['day_of_week', 'is_holiday', 'mac_address', 'username'], drop_first=True)

        for day in all_days_of_week:
            if f"day_of_week_{day}" not in X_new.columns:
                X_new[f"day_of_week_{day}"] = 0

        if "is_holiday_Yes" not in X_new.columns:
            X_new["is_holiday_Yes"] = 0

        if "is_holiday_No" not in X_new.columns:
            X_new["is_holiday_No"] = 0

        X_new = X_new.reindex(columns=feature_columns, fill_value=0)
        
        model_path = f"scripts/decision_tree_model_{mac_address}.pkl"

        #only for windows
        safe_filename = re.sub(r'[<>:"\\|?*]', '_', model_path)

        if os.path.exists(safe_filename):
            model = joblib.load(safe_filename)
        else:
            print(f"Model for mac_address {mac_address} not found. Skipping predictions.")
            break

        predictions = model.predict(X_new)

        prediction_data = {
                'timestamp': current_time,
                'day_of_week': [pd.Timestamp(current_time).day_name()],
                'is_holiday': [is_holiday(current_time.date(), current_time.year)],
                'mac_address': mac_address,
                'username': username,
                'co_level': float(predictions[0][0]),
                'lpg_level': float(predictions[0][1]),
                'smoke_level': float(predictions[0][2])
                }

        predictions_list.append(prediction_data)

        current_time += timedelta(minutes=30)
    
    return predictions_list

def get_all_mac_addresses_and_usernames():
    cursor.execute("SELECT s.mac_address, u.username FROM sensors s JOIN users u ON s.user_id = u.user_id")
    mac_user_data = cursor.fetchall()
    return mac_user_data

today_date = datetime.today().date()
#today_date = datetime(2024, 12, 20)
mac_user_data = get_all_mac_addresses_and_usernames()

try:
    for mac_address, username in mac_user_data:
        predictions = generate_predictions_for_day(today_date, mac_address, username)
        for prediction in predictions:
            cursor.execute(
                    """
                    INSERT INTO sensor_predictions (timestamp, mac_address, username, co_level, lpg_level, smoke_level)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (prediction['timestamp'], prediction['mac_address'], prediction['username'], prediction['co_level'], prediction['lpg_level'], prediction['smoke_level'])
                    )

            if (prediction['co_level'] > thresholds['co_level'] or
                    prediction['lpg_level'] > thresholds['lpg_level'] or
                    prediction['smoke_level'] > thresholds['smoke_level']):
                send_notification(prediction)

        if predictions:
            print(f"Predictions for mac_address {mac_address} (username: {username}) inserted into the database.")

        conn.commit()
        
except Exception as e:
    print("An error occurred while inserting predictions:", e)
finally:
    if conn:
        cursor.close()
        conn.close()
        print("Database connection closed.")
