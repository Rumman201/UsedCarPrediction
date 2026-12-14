import pandas as pd
import numpy as np
import scipy as spy
import copy
import math
import matplotlib as mpl
import seaborn as sns
import matplotlib.pyplot as plt

import statsmodels.api as sm
from sklearn.model_selection import train_test_split
# from sklearn.linear_model import LinearRegression
# from sklearn import linear_model

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')

data = pd.read_csv("used_cars_data.csv")

# Preview the dataset
# View the first 5, last 5 and random 10 rows
print('First five rows', '--'*55)
print(data.head())

print('Last five rows', '--'*55)
print(data.tail())

print('Random ten rows', '--'*55)
np.random.seed(1)
print(data.sample(n=10))

data.columns = [col.lower() for col in data.columns]


# Display list of variables in dataset
variable_list = data.columns.tolist()
print(variable_list)

shape = data.shape
n_rows = shape[0]
n_cols = shape[1]
print(f"The Dataframe consists of '{n_rows}' rows and '{n_cols}' columns")

# Get info of the dataframe columns
data.info()

# Panda Object Variable states function

def pandas_object_states(data):
    """
    This function checks if the variable type is pandas Object and
    displays the states and counts of each
    """
    # Loop through all variables
    for var in data.columns:
        # Check for pandas Object type
        if data[var].dtypes == "object":
            print('Unique values in', var, 'are :')
            print(data[var].value_counts().sort_index())
            print('--'*55)

# Check the states of all pandas Object variables
pandas_object_states(data)

def missing_val_chk(data):
    """
    This function to checks for missing values
    and generates a summary.
    """
    if data.isnull().sum().any() == True:
        # Number of missing in each column
        missing_vals = pd.DataFrame(data.isnull().sum().sort_values(
            ascending=False)).rename(columns={0: '# missing'})

        # Create a percentage missing
        missing_vals['percent'] = ((missing_vals['# missing'] / len(data)) *
                                   100).round(decimals=3)

        # Remove rows with 0
        missing_vals = missing_vals[missing_vals['# missing'] != 0].dropna()

        # display missing value dataframe
        print("The missing values summary")
        print(missing_vals)
    else:
        print("There are NO missing values in the dataset")

#Applying the missing value summary function
missing_val_chk(data)

# Five point summary of all numerical type variables in the dataset
data.describe().T

data.describe(include=['object']).T
