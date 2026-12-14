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

num_var= data.select_dtypes(include=np.number).columns.to_list()
print(num_var)

def histogram_overview(data):
    """
    Histogram Overview function

    This function below generates a subplots of  `histogram plots` &
    showing the `distribution of the numerical varible input`

    * Generates subplots for each numerical variable in a three column structure.
    * The function takes the Pandas dataframe as the input
    * The function selects the numerical variables from the applied dataframe.
    * It generates a vertical `line` to indicate the `mean`, `median` and `mode` on the histogram
    * `sns.set_style` - sets the Seaborn theme
    * `subplot_nrows` - calculated number of subplot rows
    * `subplot_ncols` - configures the three column structure subplots
    * `figsize` - indicates the size of the plot
    * `sns.reset_defaults()` - resets Seaborn themes and settings to default

    """
    num_vars = data.select_dtypes(include=np.number).columns.to_list()
    plt.figure(figsize=(10, 10))
    for i in range(len(num_vars)):
        # Set seaborn theme
        sns.set_style("darkgrid")
        # Subplot no of columns
        subplot_ncols = math.ceil(np.sqrt(len(num_vars)))
        # Subplot no of rows
        subplot_nrows = subplot_ncols

        plt.subplot(subplot_nrows, subplot_ncols, i + 1)

        plt.hist(data[num_vars[i]])
        #Plot vertical line for the mean
        plt.axvline(data[num_vars[i]].mean(),
                    color='green',
                    linestyle='--',
                    label="mean")
        #Plot vertical line for the median
        plt.axvline(data[num_vars[i]].median(),
                    color='red',
                    linestyle='-',
                    label="median")
        #Plot vertical line for the mode
        plt.axvline(data[num_vars[i]].mode()[0],
                    color='black',
                    linestyle='-',
                    label="mode")
        plt.legend()
        plt.tight_layout()
        plt.title(num_vars[i], fontsize=16)
    plt.show()
    # Reset seaborn theme

histogram_overview(data)

def boxplot_overview(data):
    """
    This function below generates a subplots of `box plots` &
    showing the `distribution of the numerical variable input with outliers`.

    * Generates subplots for each numerical variable in a three column structure.
    * The function takes the Pandas dataframe as the input
    * The function selects the numerical variables from the applied dataframe.
    * It shows the `mean` in the boxplot.
    * `sns.set_style` - sets the Seaborn theme
    * `subplot_nrows` - calculated number of subplot rows
    * `subplot_ncols` - configures the three column structure subplots
    * `figsize` - indicates the size of the plot
    * `sns.reset_defaults()` - resets Seaborn themes and settings to default
    """

    num_vars = data.select_dtypes(include=np.number).columns.to_list()
    plt.figure(figsize=(10, 10))
    for i in range(len(num_vars)):
        # Set seaborn theme
        sns.set_style("darkgrid")
        # Subplot no of columns
        subplot_ncols = math.ceil(np.sqrt(len(num_vars)) )
        # Subplot no of rows
        subplot_nrows = math.ceil(len(num_vars) / subplot_ncols)

        plt.subplot(subplot_nrows, subplot_ncols, i + 1)
        sns.boxplot(y=data[num_vars[i]], width=0.3, showmeans=True)
        plt.tight_layout()
        plt.title(num_vars[i], fontsize=16)
    plt.show()
    # Reset seaborn theme

boxplot_overview(data)

# Outlier check
def outlier_count(data):
    """
    This function checks the lower and upper
    outliers for all numerical variables.

    Outliers are found where data points exists either:
    - Greater than `1.5*IQR` above the 75th percentile
    - Less than `1.5*IQR` below the 25th percentile
    """
    numeric = data.select_dtypes(include=np.number).columns.to_list()
    for i in numeric:
        # Get name of series
        name = data[i].name
        # Calculate the IQR for all values and omit NaNs
        IQR = spy.stats.iqr(data[i], nan_policy="omit")
        # Calculate the boxplot upper fence
        upper_fence = data[i].quantile(0.75) + 1.5 * IQR
        # Calculate the boxplot lower fence
        lower_fence = data[i].quantile(0.25) - 1.5 * IQR
        # Calculate the count of outliers above upper fence
        upper_outliers = data[i][data[i] > upper_fence].count()
        # Calculate the count of outliers below lower fence
        lower_outliers = data[i][data[i] < lower_fence].count()
        # Check if there are no outliers
        if (upper_outliers == 0) & (lower_outliers == 0):
            continue
        print(
            f"The '{name}' distribution has '{lower_outliers}' lower outliers and '{upper_outliers}' upper outliers.\n"
        )

#Applying the Outlier check function
outlier_count(data)

# Display the skew summary for the numerical variables
for var in data.select_dtypes(include=np.number).columns.to_list():
    var_skew = data[var].skew()
    if var_skew > 1:
        print(f"The '{var}' distribution is highly right skewed.\n")
    elif var_skew < -1:
        print(f"The '{var}' distribution is highly left skewed.\n")
    elif (var_skew > 0.5) & (var_skew < 1):
        print(f"The '{var}' distribution is moderately right skewed.\n")
    elif (var_skew < -0.5) & (var_skew > -1):
        print(f"The '{var}' distribution is moderately left skewed.\n")
    else:
        print(f"The '{var}' distribution is fairly symmetrical.\n")

num_df = data.filter(num_var)

num_df = num_df.drop(columns='year')

oh_corr = num_df.corr()

annot_kws = {"fontsize": 12}

symmetric_matrix = (oh_corr + oh_corr.T) / 2

# Create a mask for the upper half of the matrix
mask = np.triu(np.ones_like(symmetric_matrix), k=1)

plt.figure(figsize=(16, 12))
sns.heatmap(oh_corr, annot=True, fmt=".2f", mask=mask,
            cmap='coolwarm', square=True, annot_kws=annot_kws)
plt.yticks(rotation=0)
plt.show()

cat_var = data.select_dtypes(exclude=np.number).columns.to_list()
print(cat_var)

for var in cat_var:
    if any(data[var].value_counts()==0):
        data[var] = data[var].cat.remove_unused_categories()

# Check the unique values
data[cat_var].nunique().to_frame().T

def bar_chart(data):
    """
    This function below generates a `bar chart` showing
    the `distribution of the categorical varible input`.
    * The function also `generates an image file` of the plot.
    * The function takes the Pandas series as the input.
    * It `computes the frequency of each unique element` and
      displays the distribution of the elements to in horizontal bars.
    * The `percentage of each bar` is also calculated and placed to
      the right end of each bar.
    * `sns.despine()` - removes the upper and right border of the chart
    * For each horizontal bar the width is calculated as a percentage of
      the entire quanta of datapoints.
    * The percentage is annotated to the each bar by plotting the cardinal locations.

    """

    # Create a horizontal count plot while sorting variables in descending order
    g = sns.countplot(y=data, order = data.astype(str).value_counts().index)
    # Remove the top and right spines from plot
    # length of the column
    col_length = len(data)
    for p in g.patches:
        # percentage of each class of the category
        percentage = '{:.1f}%'.format(100 * p.get_width()/col_length)
        # width of the plot
        x = p.get_x() + p.get_width() + 0.02
        # height of the plot
        y = p.get_y() + p.get_height()/2
        # annotate the percentage
        g.annotate(percentage, (x, y), size=12)
        plt.title("Distribution of {}".format(
            data.name), loc="center", fontsize=22)
    plt.show()
    # Line separator
#     print('--'*55)

top10_car_name = data.car_name.value_counts().nlargest(10)
sns.barplot(y = top10_car_name.index, x = top10_car_name)
plt.ylabel('Car Name')
plt.title("Distribution of top 10 Car Names",fontsize = 22)
plt.show()

bar_chart(data.car_make)

data.groupby(["car_make"])["price"].mean().sort_values(ascending=False)

price_ranges = [0.0, 10.0, 20.0, 50.0, float('inf')]
price_labels = ["Budget_Friendly", "Mid-Range", "Luxury_Cars", "Ultra_Luxury"]

# Create a new column "Price_Category" by binning the "Price" variable
data['car_category'] = pd.cut(data['price'], bins=price_ranges, labels=price_labels, right=False)

bar_chart(data.car_category)

bar_chart(data.fuel_type)

bar_chart(data.location)

bar_chart(data.region)

bar_chart(data.mileage_unit)

bar_chart(data.owner_type)

bar_chart(data.transmission)

df1 = copy.deepcopy(data)

df1_cols = df1.columns.to_list()
drop_cols = ['car_name', 'car_make', 'car_model', 'car_spec','location', 'year']
df1.drop(columns=drop_cols, inplace=True)

df1.drop(columns='power', inplace=True)

# For "kmpl"
x = df1[df1.mileage_unit == "kmpl"].mileage
x_min = x.min()
x_max = x.max()
df1["kmpl_temp"] = x.apply(lambda x: (x - x_min / (x_max - x_min)))

# For "km/kg"
y = df1[df1.mileage_unit == "km/kg"].mileage
y_min = y.min()
y_max = y.max()
df1["kmkg_temp"] = y.apply(lambda y: (y - y_min / (y_max - y_min)))

# Combining scaled mileage
df1["mileage_scaled"] = df1["kmpl_temp"].combine_first(df1["kmkg_temp"])

# Drop columns "kmpl_temp", "kmkg_temp", "mileage_unit" and "mileage"
df1.drop(["kmpl_temp", "kmkg_temp", "mileage_unit",
         "mileage"], axis=1, inplace=True)

missing_val_chk(df1)

# Column to Log transform
log_cols = ["engine", "kilometers_driven", "price",'mileage_scaled']

for col in log_cols:
    df1[col] = np.log(df1[col])

# Check the boxplot overview to see if any outliers still exist
boxplot_overview(df1)

# List of numeric variables
numeric = df1.select_dtypes(include=np.number).columns.to_list()
numeric.remove('seats')
numeric.remove('car_age')

for var in numeric:
    Q1 = df1[var].quantile(0.25)  # 25th quantile
    Q3 = df1[var].quantile(0.75)  # 75th quantile
    IQR = Q3-Q1
    Lower_Whisker = Q1 - 1.5*IQR
    Upper_Whisker = Q3 + 1.5*IQR
    df1[var] = np.clip(df1[var], Lower_Whisker, Upper_Whisker)

# Check the boxplot overview to see if any outliers still exist
boxplot_overview(df1)

# Get list of categorical values for onehot encoding
vars_req_encoding = df1.select_dtypes(exclude=np.number).columns.to_list()
vars_req_encoding

df1 = pd.get_dummies(df1, columns = vars_req_encoding, drop_first=True, dtype=float)

# Separating Independent and Dependent variables**
# Independant variables
x = df1.drop(['price'], axis=1)
# Dependent variable
y = df1[['price']]

# This adds the constant term beta0 to the Linear Regression.
# "sm.add_constant(x)" - adds a column of ones the shape of x
X_con = sm.add_constant(x)
X_train, X_test, Y_train, Y_test = train_test_split(X_con,
                                                    y,
                                                    test_size=0.30,
                                                    random_state=1)

print("Number of rows in train data =", X_train.shape[0])
print("Number of rows in train data =", X_test.shape[0])

ols_model = sm.OLS(Y_train, X_train).fit()
# OLS Summary

# Predictions on the training set
# X_train represents the feature variables for the training set
y_train_pred = ols_model.predict(X_train)

# Predictions on the test set
# X_test represents the feature variables for the test set
y_test_pred = ols_model.predict(X_test)

# Calculate RMSE, MAE, and MAPE for the training set
train_rmse = np.sqrt(mean_squared_error(Y_train, y_train_pred))
train_mae = mean_absolute_error(Y_train, y_train_pred)

# Calculate RMSE, MAE, and MAPE for the test set
test_rmse = np.sqrt(mean_squared_error(Y_test, y_test_pred))
test_mae = mean_absolute_error(Y_test, y_test_pred)

# Print the results
print("Train RMSE:", round(train_rmse, 3))
print("Test RMSE:", round(test_rmse, 3))
print("Train MAE:", round(train_mae, 3))
print("Test MAE:", round(test_mae, 3))

# Generate subplot
fig, ax = plt.subplots(figsize=(15, 6))
# Plot Actual Price values
sns.lineplot(x=Y_test.index,
             y=Y_test.price,
             label='Actuals',
             color='blue',
             ax=ax)
# Plot Price Prediction values
sns.lineplot(x=Y_test.index,
             y=y_test_pred,
             label='Predictions',
             color='red',
             ax=ax)
# Configure axes titles
ax.set_title('Price: Actuals vs Predictions')
ax.set_ylabel('Price')
ax.set_xlabel('Index')
plt.show()

from statsmodels.stats.outliers_influence import variance_inflation_factor

# create an empty dataframe
vif = pd.DataFrame()
# add "variables" series from the columns of X_train
vif['variables'] = X_train.columns
# calculate the VIF values for all elements from second row
vif['VIF'] = [variance_inflation_factor(X_train.values, i) for i in range(X_train.shape[1])]
# display vif dataframe
vif

model_residuals = ols_model.resid
print(f"The mean of the residuals are  '{round(model_residuals.mean())}'.")

import statsmodels.stats.api as sms
from statsmodels.compat import lzip

test_methods = ["F statistic", "p-value"]
test_function = sms.het_goldfeldquandt(model_residuals, X_train)
lzip(test_methods, test_function)

sns.set_style('darkgrid')
plt.figure(figsize=(6, 4))
sns.regplot(x=ols_model.predict(),
            y=Y_train,
            lowess=True,
            line_kws={'color': 'red'})
plt.title('Observed vs Predicted', fontsize=16)
plt.xlabel('Predicted', fontsize=13)
plt.ylabel('Observed', fontsize=13)
plt.show()

sns.set_style('darkgrid')
plt.figure(figsize=(6, 4))
sns.regplot(x=ols_model.predict(),
            y=ols_model.resid,
            lowess=True,
            line_kws={'color': 'red'})
plt.title('Residuals vs Predicted', fontsize=16)
plt.xlabel('Predicted', fontsize=13)
plt.ylabel('Residuals', fontsize=13)
plt.show()

sns.set_style("darkgrid")
sns.set(font_scale = 1.2)
sns.distplot(ols_model.resid, label='Skewness: %.2f' %ols_model.resid.skew())
plt.title("Distribution of Error Terms")
plt.xlabel("Residuals")
plt.tight_layout()
plt.legend()
plt.show()

import scipy.stats as stats
import pylab
stats.probplot(ols_model.resid, dist='norm', plot=plt)
plt.show()

# extract Regression Coeff from OLS model
coeff_table = ols_model.summary2().tables[1][["Coef."]]
# Rename columns name for ease of use
coeff_table = coeff_table.rename(columns={'Coef.': 'reg_coeff'})
# display regression coefficients
coeff_table

coeff_table.reg_coeff.nlargest(10).to_frame()

coeff_table.reg_coeff.nsmallest(10).to_frame()

coeff_table.sort_values(by="reg_coeff", ascending=False)

coeff_table['unit_price_increase (Lakh)'] = round(np.exp(coeff_table['reg_coeff'] ), 3)
coeff_table.sort_values(by="reg_coeff", ascending=False)
