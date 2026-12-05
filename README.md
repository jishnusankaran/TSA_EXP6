# Ex.No: 6               HOLT WINTERS METHOD
### Date: 5-12-26



### AIM:
To analyze monthly new car sales data and forecast future car sales using the Holt-Winters Exponential Smoothing Method.

### ALGORITHM:
1. You import the necessary libraries
2. You load a CSV file containing daily sales data into a DataFrame, parse the 'date' column as
datetime, and perform some initial data exploration
3. You group the data by date and resample it to a monthly frequency (beginning of the month
4. You plot the time series data
5. You import the necessary 'statsmodels' libraries for time series analysis
6. You decompose the time series data into its additive components and plot them:
7. You calculate the root mean squared error (RMSE) to evaluate the model's performance
8. You calculate the mean and standard deviation of the entire sales dataset, then fit a Holt-
Winters model to the entire dataset and make future predictions
9. You plot the original sales data and the predictions

   
### PROGRAM:
```

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.metrics import mean_absolute_error, mean_squared_error

data = pd.read_csv("New Car Sales by Make.csv")

print(data.head())
print(data.info())

data['Date'] = pd.to_datetime(
    dict(year=data['Year'], month=data['Month'], day=1)
)

data_monthly = data.groupby('Date')['Quantity'].sum().sort_index()

data_monthly = data_monthly.asfreq('MS')

print("\nMonthly Car Sales Data:")
print(data_monthly.head())

print("\nNumber of available observations:")
print(len(data_monthly))

plt.figure(figsize=(12, 5))
plt.plot(data_monthly, label='Car Sales')
plt.title('Monthly New Car Sales')
plt.xlabel('Year')
plt.ylabel('Total Number of Cars Sold')
plt.legend()
plt.grid()
plt.show()

decomposition = seasonal_decompose(
    data_monthly,
    model='additive',
    period=12
)

decomposition.plot()
plt.suptitle(
    "Seasonal Decomposition of New Car Sales",
    y=1.02
)
plt.show()

train_size = int(len(data_monthly) * 0.8)

train_data = data_monthly.iloc[:train_size]
test_data = data_monthly.iloc[train_size:]

print("Training data size:", len(train_data))
print("Testing data size:", len(test_data))

model = ExponentialSmoothing(
    train_data,
    trend='add',
    seasonal='mul',
    seasonal_periods=12
).fit()

test_predictions = model.forecast(
    steps=len(test_data)
)

plt.figure(figsize=(12, 5))

plt.plot(
    train_data,
    label='Training Data'
)

plt.plot(
    test_data,
    label='Actual Test Data'
)

plt.plot(
    test_predictions,
    label='Predicted Test Data'
)

plt.title('Holt-Winters Model - New Car Sales Prediction')
plt.xlabel('Year')
plt.ylabel('Total Car Sales')

plt.legend()
plt.grid()
plt.show()

mae = mean_absolute_error(
    test_data,
    test_predictions
)

rmse = np.sqrt(
    mean_squared_error(
        test_data,
        test_predictions
    )
)

print("MAE:", mae)
print("RMSE:", rmse)

final_model = ExponentialSmoothing(
    data_monthly,
    trend='add',
    seasonal='mul',
    seasonal_periods=12
).fit()

future_steps = 32

final_predictions = final_model.forecast(
    steps=future_steps
)

plt.figure(figsize=(12, 5))

plt.plot(
    data_monthly,
    label='Actual Car Sales'
)

plt.plot(
    final_predictions,
    label='Future Prediction'
)

plt.title('Holt-Winters New Car Sales Forecast')
plt.xlabel('Year')
plt.ylabel('Total Car Sales')

plt.legend()
plt.grid()
plt.show()

future_forecast = pd.DataFrame({
    'Predicted_Car_Sales': final_predictions
})

print("\nFuture Car Sales Predictions:")
print(future_forecast)

```
### OUTPUT:
<img width="401" height="542" alt="Screenshot 2026-12-05 143213" src="https://github.com/user-attachments/assets/3bd3a875-fbf6-4cc3-8302-5eb3a77e0ec1" />

<img width="1070" height="463" alt="Screenshot 2026-12-05 143225" src="https://github.com/user-attachments/assets/c7f54d44-4ad3-43c3-8493-72e167e5788b" />

<img width="672" height="519" alt="Screenshot 2026-12-05 143252" src="https://github.com/user-attachments/assets/07daffa5-e314-4594-aeb6-0d992e01e22c" />

<img width="1024" height="495" alt="Screenshot 2026-12-05 143309" src="https://github.com/user-attachments/assets/d93fd4f4-f2fc-4a8b-ad6d-b1080e995661" />

<img width="1096" height="461" alt="Screenshot 2026-12-05 143323" src="https://github.com/user-attachments/assets/0aafe95f-d090-4ae0-b4ce-953afcc5d75d" />

<img width="426" height="593" alt="Screenshot 2026-12-05 143333" src="https://github.com/user-attachments/assets/f9ae81cb-fa0a-463d-84e7-3c4b931fc26a" />


### RESULT:
Thus, the Holt-Winters Exponential Smoothing Method was successfully implemented to analyze monthly new car sales data, evaluate the forecasting model using MAE and RMSE, and predict future car sales.
