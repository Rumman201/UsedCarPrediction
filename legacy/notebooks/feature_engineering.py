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

# Extract the index values and convert to Pandas Series for comparison
idx = pd.Series(data.index.values)

# Extract the first column
first_col = data['s.no.']

first_col.equals(idx)

data.drop(columns="s.no.",inplace=True)

"s.no." in data.columns


# The name will be split by the " " separator
# The first term will be assigned to the car_make
data["car_make"] = data.name.str.split(' ').str[0].str.upper()

# The second term will be assigned to the car_model
data["car_model"] = data.name.str.split(' ').str[1].str.upper()

# The third and remaining term will be joined using " " and assigned to the car_spec
data["car_spec"] = data.name.apply(lambda x: str.upper(" ".join(x.split(" ")[2:])))


data.drop(columns = 'name', inplace=True)

data.car_make.nunique()

data.car_make.value_counts()

data.car_model.nunique()

data.car_model.value_counts()

data.car_spec.nunique()

data.location.nunique()

data.location.value_counts()

# Define a dictionary to map locations to regions
region_mapping = {
    'Chennai': 'South',
    'Jaipur': 'North',
    'Pune': 'West',
    'Mumbai': 'West',
    'Kolkata': 'East',
    'Delhi': 'North',
    'Ahmedabad': 'West',
    'Hyderabad': 'South',
    'Coimbatore': 'South',
    'Bangalore': 'South',
    'Kochi': 'South'
}

# Use the dictionary to map locations to regions
data['region'] = data['location'].map(region_mapping)

data.year.nunique()

data.year.value_counts()

data["car_age"]=2019-data.year


data.car_age.value_counts()

data.fuel_type.nunique()

data.fuel_type.value_counts()

data.transmission.nunique()

data.transmission.value_counts()

data.owner_type.nunique()

data.owner_type.value_counts()

# The mileage will be split by the " " separator
# The first term will be assigned to the mileage_no
data["mileage_no"] = data.mileage.str.split(' ').str[0]
# # The second term will be assigned to the mileage_unit
data["mileage_unit"] = data.mileage.str.split(' ').str[1]


data.mileage_unit.nunique()

data.mileage_unit.value_counts()

data[data.mileage_unit=='km/kg']

data[data.mileage_unit=='km/kg'].fuel_type.value_counts()

data[data.mileage_unit=='km/kg'].transmission.value_counts()

data.drop(columns='mileage',inplace=True)

data = data.rename(columns={'mileage_no': 'mileage'})

if data.mileage.dtypes != np.number:
    # This will convert all numeric strings to float.
    # If a value is non numeric it will set to NaN
    data['mileage'] = pd.to_numeric(data.mileage, errors='coerce')

# The engine will be split by the " " separator
# The first term will be assigned to the engine_disp
data["engine_disp"] = data.engine.str.split(' ').str[0]
# The second term will be assigned to the eng_disp_unit
data["eng_disp_unit"] = data.engine.str.split(' ').str[1]


data.eng_disp_unit.nunique()

data.drop(columns = 'eng_disp_unit', inplace=True)

data.drop(columns='engine',inplace=True)

data = data.rename(columns={'engine_disp': 'engine'})

if data.engine.dtypes != np.number:
    # This will convert all numeric strings to float.
    # If a value is non numeric it will set to NaN
    data['engine'] = pd.to_numeric(data.engine, errors='coerce')

# The engine will be split by the " " separator
# The first term will be assigned to the engine_disp
data["power_val"] = data.power.str.split(' ').str[0]
# The second term will be assigned to the eng_disp_unit
data["power_unit"] = data.power.str.split(' ').str[1]


data.power_unit.nunique()

data.drop(columns='power_unit', inplace=True)

data.drop(columns='power', inplace=True)

data = data.rename(columns={'power_val': 'power'})

if data.power.dtypes != np.number:
    # This will convert all numeric strings to float.
    # If a value is non numeric it will set to NaN
    data['power'] = pd.to_numeric(data.power, errors='coerce')

data.seats.nunique()

data.seats.value_counts()

data[data.seats==0]

audi_a4 = data[data.car_make=="AUDI"][data.car_model=="A4"]
print("The Audi A4 median seats = {}".format(audi_a4.seats.median()))

data.seats.replace(to_replace=0, value= 5.0, inplace=True)

if data.seats.min()!=0:
    print("The seats min value was updated")

data.new_price.nunique()

data.new_price.value_counts()

# The new_price will be split by the " " separator
# The first term will be assigned to the new_price_no
data["new_price_no"] = data.new_price.str.split(' ').str[0]
# The second term will be assigned to the new_price_unit
data["new_price_unit"] = data.new_price.str.split(' ').str[1]


data.new_price_unit.nunique()

data.new_price_unit.value_counts()

# Convert to a string to numeric
if data.new_price_no.dtypes != np.number:
    # This will convert all numeric strings to float.
    # If a value is non numeric it will set to NaN
    data['new_price_no'] = pd.to_numeric(data.new_price_no, errors='coerce')

# Conversion factor
Cr_conv = 100

# Multiplier function to convert instance of new_price_no in Cr to Lakh
data.loc[data['new_price_unit'] == 'Cr', ['new_price_no']] *= Cr_conv

# Drop 'new_price_unit' column
data = data.drop(columns='new_price_unit')

data.drop(columns='new_price', inplace=True)

data = data.rename(columns={'new_price_no': 'new_price'})

def df_duplicate_removal(data):
    """
    This function checks if there are any duplicated rows in the dataframe.
    If any, it displays the rows, keep the first occurence and drops the
    duplicates.

    The new dataframe shape is calculated and returned
    """
    # Check if duplicated rows exist
    if any(data.duplicated() == True):
        print("The following is/are the duplicated row(s) in the dataframe")
        # Displays the duplicated row(s)
        print(data[data.duplicated() == True])
        # Drops the duplicates inplace while keeping the first occurence
        data.drop_duplicates(keep="first", inplace=True)

        # Check and returns the shape of the new dataframe
        new_df_shape = data.shape
        n_rows = new_df_shape[0]
        n_cols = new_df_shape[1]
        print(
            f"The new dataframe  consists of '{n_rows}' rows and '{n_cols}' columns")
    else:
        print("There is/are no duplicated row(s) in the dataframe")

df_duplicate_removal(data)

# Convert variables with "object" type to "category" type
for i in data.columns:
    if data[i].dtypes == "object":
        data[i] = data[i].astype("category")

# Confirm if there no variables with "object" type
data.info()

data.describe().T

print("There are {} rows with '0' in the mileage".format(len(data[data.mileage==0])))

data[data.mileage==0]

data.mileage.replace(to_replace=0, value= np.nan, inplace=True)

if any(data.mileage!=0):
    print("There are no 0 values in the mileage column")

missing_val_chk(data)

data.drop(columns = 'new_price', inplace=True)

missing_val_chk(data)

data.dropna(subset=['price'], inplace=True)

missing_val_chk(data)

data['car_name'] = data[['car_make', 'car_model']].apply(lambda x: ' '.join(x), axis=1)

car_power = data[data.power.notnull()].filter(["car_name", "power"])

car_power = car_power.groupby("car_name").agg('mean')
car_power

data = data.set_index('car_name')

data = data.combine_first(car_power)

data = data.reset_index()

missing_val_chk(data)

data[data.power.isnull()]

data.power.fillna(data.power.mean(), inplace=True)

missing_val_chk(data)

car_mileage = data[data.mileage.notnull()].filter(["car_name", "mileage"])

car_mileage = car_mileage.groupby("car_name").agg('mean')
car_mileage

data = data.set_index('car_name')

data = data.combine_first(car_mileage)

data = data.reset_index()

missing_val_chk(data)

data[data.mileage.isnull()]

data.mileage.fillna(data.mileage.mean(), inplace=True)

missing_val_chk(data)

car_seats = data[data.seats.notnull()].filter(["car_name", "seats"])

car_seats = car_seats.groupby("car_name").agg('median')
car_seats

data= data.set_index('car_name')

data = data.combine_first(car_seats)

data = data.reset_index()

missing_val_chk(data)

data[data.seats.isnull()]

data.seats.fillna(data.seats.median(), inplace=True)

missing_val_chk(data)

car_engine = data[data.engine.notnull()].filter(["car_name", "engine"])

car_engine = car_engine.groupby("car_name").agg('mean')
car_engine

data = data.set_index('car_name')

data = data.combine_first(car_engine)

data = data.reset_index()

missing_val_chk(data)

data[data.mileage_unit.isnull()]

data[data.fuel_type=="Electric"]

data = data.dropna(subset=['mileage_unit'])

missing_val_chk(data)

data.describe(include='all').T

data.to_csv("cleaned_used_cars_data.csv")
