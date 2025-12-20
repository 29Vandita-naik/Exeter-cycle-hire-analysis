import pandas as pd
import numpy as np
import re
import holidays
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

#loading data

file_path = "TfL_May2025.csv"
df = pd.read_csv(file_path)

print(df.head())
print(df.info())

#cleaning data

#Parse datetime columns
df['Start date'] = pd.to_datetime(df['Start date'], errors='coerce')
df['End date'] = pd.to_datetime(df['End date'], errors='coerce')

#strip whitespace from string columns
str_cols = ['Start station', 'End station', 'Bike model', 'Total duration']
for col in str_cols:
    df[col] = df[col].astype(str).str.strip()

#convert total duration to seconds
def parse_duration(text):
    if pd.isna(text):return np.nan
    mins = re.search(r'(\d+)m',str(text))
    secs = re.search(r'(\d+)s',str(text))
    return int(mins.group(1)) * 60 + int(secs.group(1)) if mins else 0

df['duration_seconds'] = df['Total duration'].apply(parse_duration)

#ensure numeric columns for id columns
num_cols = ['Number','Start station number','End station number','Bike number']
for col in num_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

#remove duplicates
df = df.drop_duplicates()

#keep only valid durations
df = df[(df['duration_seconds'] >= 60) & (df['duration_seconds'] <= 10800)]

print(f"Cleaned:{len(df):,}trips({df["Start date"].min().date()} {df["Start date"].max().date()})")

#feature engineering
df['date'] = df['Start date'].dt.date
df['hour'] = df['Start date'].dt.hour
df['day_name'] = df['Start date'].dt.day_name()
df['dayofweek'] = df['Start date'].dt.dayofweek
df['duration_min'] = df['duration_seconds'] / 60
df['is_weekend'] = df['dayofweek'] >= 5
df['is_round_trip'] = df['Start station number'] == df['End station number']

#adding UK bank holidays for 2025
uk_holidays = holidays.UnitedKingdom(years=2025)
df['is_holiday'] = df['date'].apply(lambda x: x in uk_holidays)
df['is_workday'] = (~df['is_weekend']) & (~df['is_holiday'])

print(f"Holidays: {df['is_holiday'].sum():,} trips| stations: {df['Start station'].nunique()}")

#key descriptive statistics metrics
daily_trips = df.groupby('date').size()
hourly_trips = df.groupby('hour').size()
weekday_trips = daily_trips[df.groupby('date')['is_workday'].first()].mean()
weekend_trips = daily_trips[~df.groupby('date')['is_workday'].first()].mean()
dur_stats = df['duration_min'].describe()

#peak hours
peak_hour = hourly_trips.idxmax()
offpeak = hourly_trips[[1,2,3,4]].mean()
peak_ratio = hourly_trips.max() / offpeak

print(f"\n=== KEY STATS ===")
print(f"Daily: {daily_trips.mean():.0f}±{daily_trips.std():.0f} |Duration: {dur_stats['mean']:.1f}min")
print(f"Weekday +{weekday_trips-weekend_trips:.0f} |Peak Hour: {peak_hour}({peak_ratio:.1f} x off-peak)")

# Number of unique stations: across start and end
start_stations = df['Start station'].nunique()
end_stations = df['End station'].nunique()
total_stations = len(set(df['Start station'].unique()) | set(df['End station'].unique()))

print(f"\n=== STATION NETWORK ===")
print(f"Unique start stations: {start_stations}")
print(f"Unique end stations: {end_stations}")
print(f"Total unique stations: {total_stations}")

#Linear regression model 
print("\n=== LINEAR REGRESSION MODEL ===")
daily_data = df.groupby('date').agg({
    'hour': 'count',
    'is_workday': 'first'
    ,'is_holiday': 'first'
}).rename(columns={'hour': 'daily_trips'})

X = daily_data[['is_workday', 'is_holiday']].astype(int)
y = daily_data['daily_trips']
model = LinearRegression().fit(X, y)
y_pred = model.predict(X)

r2 = r2_score(y, y_pred)
rmse = np.sqrt(mean_squared_error(y, y_pred))

print(f"R²: {r2:.3f} ({r2*100:.1f}%) var explained")
print(f"RMSE: {rmse:.0f} trips/day")
print(f"Workday effect: +{model.coef_[0]:.0f} trips")
print(f"Holiday effect: {(model.coef_[1]):+.0f} trips")

result_r2, result_rmse = r2, rmse
result_weekday_coef = model.coef_[0]

#visualizations 
import matplotlib.pyplot as plt
fig, axs = plt.subplots(2,2, figsize=(14,10))

#hourly trips
axs[0,0].plot(hourly_trips, "o-", linewidth=2)
axs[0,0].axhline(peak_ratio*offpeak, color='red', linestyle='--', label='Off-peak avg')
axs[0,0].set_title(f"Hourly Trips(Peak Hour:{peak_hour}, {peak_ratio:.1f}x))")
axs[0,0].grid(True)

#daily trips
axs[0,1].bar(['Workday','Weekend'], [weekday_trips, weekend_trips],alpha=0.8)
axs[0,1].set_title(f'Workday +{weekday_trips - weekend_trips:.0f} ')
axs[1,0].hist(df['duration_min'], bins=30, color='orange', alpha=0.7)

#duration
axs[1,0].hist(df['duration_min'], bins=30, color='orange', alpha=0.7)
axs[1,0].set_title(f'Trip Duration(Mean{dur_stats["mean"]:.1f}min)')
axs[1,0].axvline(dur_stats['mean'], color='red', linestyle='--')

#top stations
df['Start station'].value_counts().head(10).plot(kind='barh', ax=axs[1,1])
axs[1,1].set_title('Top 10 Start Stations')

#linear regression actual vs predicted
plt.figure(figsize=(10,8))
plt.scatter(y, y_pred, alpha=0.7, color='blue', s=50)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
plt.xlabel('Observed Trips')
plt.ylabel('Predicted Trips')
plt.title(f'Linear Regression Fit\nR²={r2:.3f}, RMSE={rmse:.0f}')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("TfL_analysis_plots.png", dpi=300, bbox_inches='tight')
plt.show()
plt.close()

#London to Exeter conversion
london_pop = 9000000
exeter_pop = 130000
scaling_factor = exeter_pop / london_pop
exeter_daily_trips = daily_trips.mean() * scaling_factor
exeter_fleet = int((weekday_trips * scaling_factor/ 4) * 1.2 ) # assuming 4 trips per bike per day with 20% buffer

print(f"\n=== EXETER ESTIMATES ===")
print(f"Estimated daily trips in Exeter: {exeter_daily_trips:.0f}")
print(f"Estimated fleet size needed in Exeter: {exeter_fleet} bikes")

#saving results
df.to_csv("TfL_May2025_Cleaned.csv", index=False)
summary = pd.DataFrame({
    'Metric': ['Total Trips', 'Mean Daily','workday effect','Mean Duration',
               'Peak Ratio','R²','RMSE','Exeter Scale','Exeter Fleet'],
               'Value':[f'{len(df):,}',f'{daily_trips.mean():.0f}',f'+{weekday_trips- weekend_trips:.0f}',
                        f'{dur_stats["mean"]:.1f} min', f'{peak_ratio:.1f} x', f'{result_r2:.3f}',
                        f'{result_rmse:.0f}', f'{scaling_factor:.1%}', exeter_fleet]})

summary.to_csv("Report_Summary.csv", index=False)
print(f"\nCompleted analysis and saved cleaned data and summary report.")


