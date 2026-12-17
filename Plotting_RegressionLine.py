#!/usr/bin/env python
# coding: utf-8

# In[2]:


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score

df = pd.read_csv("least_squares_consecutive_years_100.csv")

xpoints = df["Year"].values
ypoints = df["Value"].values

plt.xlabel("Year")
plt.ylabel("Value")
plt.title("Least Squares Linear Regression")

plt.plot(xpoints, ypoints, 'o')

m, b = np.polyfit(xpoints, ypoints, 1)

ypred = m*xpoints+b

plt.plot(xpoints, m*xpoints+b)

plt.grid()
plt.show()

mae=mean_absolute_error(ypoints,ypred)
mse=mean_squared_error(ypoints,ypred)
rmse=np.sqrt(mse)
mape=np.mean(np.abs((ypoints-ypred)/ypoints))*100
r2=r2_score(ypoints,ypred)

n=len(ypoints)
p=1

adj_r2=1-(1-r2)*(n-1)/(n-p-1)

print("MAE:",mae)
print("MSE:",mse)
print("RMSE:",rmse)
print("MAPE:",mape,"%")
print("R2 Score:",r2)
print("Adjusted R2:",adj_r2)


# In[ ]:




