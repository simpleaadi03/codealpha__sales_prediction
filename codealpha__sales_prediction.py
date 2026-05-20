!pip install kaggle

import os
os.environ['KAGGLE_API_TOKEN'] = 'KGAT_7e0e55be19f9b603e8861a59b504b43'

!kaggle datasets download -d bumba5341/advertisingcsv
!unzip advertisingcsv.zip

import pandas as pd
df = pd.read_csv("Advertising.csv")

print(df.head())

import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

print("Preprocessing: Remove of unwanted Rows...Completed......")
df = df.dropna()

print("\nDataset Information:\n")
print(df.info())

print("\nStatistical Summary:\n")
print(df.describe())

plt.figure(figsize=(8,5))
sns.scatterplot(x=df['TV'], y=df['Sales'])
plt.title('TV Advertising vs Sales')
plt.show()

plt.figure(figsize=(8,5))
sns.scatterplot(x=df['Radio'], y=df['Sales'])
plt.title('Radio Advertising vs Sales')
plt.show()

plt.figure(figsize=(8,5))
sns.scatterplot(x=df['Newspaper'], y=df['Sales'])
plt.title('Newspaper Advertising vs Sales')
plt.show()

plt.figure(figsize=(10,6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Matrix')
plt.show()

X = df[['TV', 'Radio', 'Newspaper']]
y = df['Sales']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nModel Evaluation:\n")

print("MAE:", mean_absolute_error(y_test, y_pred))

print("MSE:", mean_squared_error(y_test, y_pred))

print("R2 Score:", r2_score(y_test, y_pred))

comparison = pd.DataFrame({
    'Actual Sales': y_test,
    'Predicted Sales': y_pred
})

print("\nActual vs Predicted Sales:\n")
print(comparison.head())

sample_data = [[230.1, 37.8, 69.2]]

predicted_sales = model.predict(sample_data)

print("\nPredicted Sales for New Advertising Data:")
print(predicted_sales[0])

plt.figure(figsize=(8,5))
plt.scatter(y_test, y_pred)
plt.xlabel('Actual Sales')
plt.ylabel('Predicted Sales')
plt.title('Actual vs Predicted Sales')
plt.show()

print("\nInsights:")
print("1. TV advertising has the highest impact on sales.")
print("2. Radio advertising also positively influences sales.")
print("3. Newspaper advertising has lower impact compared to TV and Radio.")
print("4. Increasing advertising budget generally increases sales.")
print("5. The regression model helps businesses forecast future sales.")
