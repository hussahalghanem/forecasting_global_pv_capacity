from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split, cross_val_predict, KFold
from sklearn.model_selection import cross_val_score
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import math
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
from matplotlib.ticker import ScalarFormatter
import sigfig
from sigfig import round 
import pycountry
import plotly.express as px
import matplotlib.ticker as ticker

def rename_columns_using_mapping(df):
    """
    Rename columns in a DataFrame based on the mapping dictionary.

    Parameters:
    - df (pd.DataFrame): DataFrame to rename columns.

    Returns:
    - pd.DataFrame: DataFrame with renamed columns.
    """
    # Dictionary of old and new column names 
    column_name_mapping = {
        'TIME': 'Year',
        'PV_cum_capacity MW last year': "Last year's PV cumulative capacity (MW)",
        'total_population': 'Population',
        'agri_land_area': 'Agricultural land (km^2)',
        'tertiary': 'Tertiary education',
        'electricity net consumption (billion kWh)': 'electricity net consumption (billion kWh)',
        'PV_cum_capacity MW last year^2': "Last year's PV cumulative capacity (MW)^2",
        'PV_cum_capacity MW last year total_population': "Last year's PV cumulative capacity (MW) Population",
        'PV_cum_capacity MW last year agri_land_area': "Last year's PV cumulative capacity (MW) Agricultural land (km^2)",
        'PV_cum_capacity MW last year tertiary': "Last year's PV cumulative capacity (MW) Tertiary education",
        'PV_cum_capacity MW last year electricity net consumption (billion kWh)': "Last year's PV cumulative capacity (MW) electricity net consumption (billion kWh)",
        'total_population^2': 'Population^2',
        'total_population agri_land_area': 'Population Agricultural land (km^2)',
        'total_population tertiary': 'Population Tertiary education',
        'total_population electricity net consumption (billion kWh)': 'Population electricity net consumption (billion kWh)',
        'agri_land_area^2': 'Agricultural land (km^2)^2',
        'agri_land_area tertiary': 'Agricultural land (km^2) Tertiary education',
        'agri_land_area electricity net consumption (billion kWh)': 'Agricultural land (km^2) electricity net consumption (billion kWh)',
        'tertiary^2': 'Tertiary education^2',
        'tertiary electricity net consumption (billion kWh)': 'Tertiary education electricity net consumption (billion kWh)',
        'electricity net consumption (billion kWh)^2': 'electricity net consumption (billion kWh)^2',
        'PV_capacity_additions_MW': 'PV added capacity (MW)',
        'set': 'set'
    }

    
    flipped_column_mapping = {v: k for k, v in column_name_mapping.items()}

    # Use the rename() method to rename the columns based on the mapping
    df.rename(columns=flipped_column_mapping, inplace=True)

    return df


def OLS(df, x_cols, y_col, n_splits=5, random_state=1):
    """
    Perform Ordinary Least Squares (OLS) regression with k-fold cross-validation.

    Parameters:
    - df (pandas.DataFrame): The input DataFrame.
    - x_cols (list): List of column names to be used as features (independent variables).
    - y_col (str): The column name to be used as the target variable (dependent variable).
    - n_splits (int, optional): Number of folds for k-fold cross-validation (default is 5).
    - random_state (int, optional): Seed for random number generation for reproducibility (default is 1).

    Returns:
    - float: Average mean squared error from k-fold cross-validation on the validation sets.
    - float: Average R-squared from k-fold cross-validation on the validation sets.
    """
    # Create a copy of the new data DataFrame
    df_copy = df.copy()
    
    # select training data
    df_train = df_copy[df_copy['set'] == 'train']
    df_test = df_copy[df_copy['set'] == 'test']
    
    # Split data into features (x) and target variable (y)
    x_train = df_train[x_cols]
    y_train = df_train[y_col]
    
    x_test = df_test[x_cols]
    y_test = df_test[y_col]

    # Initialize the Linear Regression model
    model = LinearRegression()

    # Fit the model on the training data
    model.fit(x_train, y_train)

    # Predict on the data
    y_pred = model.predict(x_train)
    df_train['Predicted_PV_capacity_additions_MW'] = model.predict(x_train)

    # Calculate R-squared scores
    r2_train = r2_score(y_train, y_pred)

    # Print R-squared scores
    print(f"R-squared (Train): {r2_train}")
    
    
    # Perform k-fold cross-validation on the training data
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    # Get cross-validated mean squared error and R-squared scores
    mse_scores = -cross_val_score(model, x_train, y_train, cv=kf, scoring='neg_mean_squared_error')
    r2_scores = cross_val_score(model, x_train, y_train, cv=kf, scoring='r2')

    # Calculate average mean squared error and R-squared
    avg_mse = np.mean(mse_scores)
    avg_r2 = np.mean(r2_scores)

    print(f"Average Mean Squared Error: {avg_mse}")
    print(f"Average R-squared: {avg_r2}")
    
    # print('weights: ')
    # print(model.coef_)
    # print('Intercept: ')
    # print(model.intercept_)
    # apply the model to the test set 
    
#     # Retrieve the coefficients (slope and intercept)
#     slope = model.coef_[0]
#     intercept = model.intercept_

#     # Print the equation in LaTeX format
#     print(f'y = {slope:.2f}x + {intercept:.2f}')
    
    # Assuming X is a pandas DataFrame
    feature_names = x_train.columns.tolist()

    # Retrieve the coefficients
    coefficients = model.coef_
    intercept = model.intercept_

    # Print the equation in LaTeX format
    # equation = f'y = {intercept:.2f}'
    # for i, coef in enumerate(coefficients):
    #     equation += f' + {coef:.2f}{feature_names[i]}'
    
    equation = f'y = {intercept}'
    for i, coef in enumerate(coefficients):
        equation += f' + {coef}{feature_names[i]}'
    print(equation)
    
    # Predict on the test data
    y_pred_test = model.predict(x_test)
    df_test['Predicted_PV_capacity_additions_MW'] = model.predict(x_test)
    
    # Calculate R-squared scores
    r2_test = r2_score(y_test, y_pred_test)

    # Print R-squared scores
    print(f"R-squared (Test): {r2_test}")

    # Concatenate the DataFrames vertically
    complete_df = pd.concat([df_train, df_test], ignore_index=True)
    
    return model, complete_df, r2_train, avg_mse, avg_r2


def ols_model(model, df, x_cols, predicted_col='Predicted_PV_capacity_additions_MW'):
    """
    Apply the OLS model to new data.

    Parameters:
    - model: The trained OLS model obtained from the OLS function.
    - new_data (pandas.DataFrame): The new data to make predictions on.
    - x_cols (list): List of column names to be used as features (independent variables).
    - predicted_col (str, optional): The column name for predicted values (default is 'Predicted_PV_capacity_additions_MW').

    Returns:
    - pandas.DataFrame: The new data DataFrame with an additional column for predicted values.
    """
    # Create a copy of the new data DataFrame
    df_copy = df.copy()
    
    # Extract features from the new data
    x_new = df_copy[x_cols]

    # Predict on the new data
    y_pred_new = model.predict(x_new)

    # Add a column for predicted values to the new data DataFrame
    df_copy[predicted_col] = y_pred_new

    return df_copy

#Neural network model
def NN_model(
    df: pd.DataFrame,
    output_col: str = "Predicted_PV_capacity_additions_MW",
) -> pd.DataFrame:
    """
    Vectorised translation of the provided JMP Neural score code (nn_5).
    Requires columns:
      - 'PV_cum_capacity MW last year'
      - 'agri_land_area'
      - 'electricity net consumption (billion kWh)'
      - 'tertiary'
      - 'total_population'
    Returns a copy of df with a new prediction column.
    """
    x = df.copy()

    H1_1_1 = np.tanh(
        (0.0505284579084083
         - 0.000000014107305082 * x["agri_land_area"]
         - 0.0000407366107479005 * x["electricity net consumption (billion kWh)"]
         - 0.0000127607633186903 * x["PV_cum_capacity MW last year"]
         - 0.0000000008309450398 * x["tertiary"]
         + 7.06770775381847e-11 * x["total_population"])
    )

    H1_2_1 = np.tanh(
        (0.053376244384152
         + 0.0000000183538995121 * x["agri_land_area"]
         - 0.000261905489432425 * x["electricity net consumption (billion kWh)"]
         + 0.0000025380118153617 * x["PV_cum_capacity MW last year"]
         - 0.000000001605192149 * x["tertiary"]
         + 6.01276590074364e-11 * x["total_population"])
    )

    H1_3_1 = np.tanh(
        (0.0966140940133305
         - 0.0000000222867258072 * x["agri_land_area"]
         + 0.0000639131447517252 * x["electricity net consumption (billion kWh)"]
         + 0.0000446525550874383 * x["PV_cum_capacity MW last year"]
         - 0.0000000027863068826 * x["tertiary"]
         + 1.61616257763659e-10 * x["total_population"])
    )

    H1_4_1 = np.tanh(
        (-0.0368452326266635
         + 0.0000000177586488827 * x["agri_land_area"]
         + 0.0000373778653890765 * x["electricity net consumption (billion kWh)"]
         + 0.0000132853831975495 * x["PV_cum_capacity MW last year"]
         + 0.0000000007144708967 * x["tertiary"]
         - 6.53642540043254e-11 * x["total_population"])
    )

    H1_5_1 = np.tanh(
        (0.0436601373325855
         + 0.000000140456545057 * x["agri_land_area"]
         - 0.000406689533939801 * x["electricity net consumption (billion kWh)"]
         - 0.000033912208852135 * x["PV_cum_capacity MW last year"]
         - 0.0000000014524673337 * x["tertiary"]
         + 1.15233565301186e-12 * x["total_population"])
    )

    pred = (7015.32849860688
            - 706501.9693979 * H1_1_1
            - 25613.9643266285 * H1_2_1
            + 31363.0818814729 * H1_3_1
            - 702484.103015556 * H1_4_1
            + 26063.6280817373 * H1_5_1)

    result = df.copy()
    result[output_col] = pred.values if hasattr(pred, "values") else pred
    return result


# Combined model
def combined_model(df):
    
    # Create a copy of the DataFrame
    df_copy = df.copy()
    
    H1 = np.tanh(0.5 * (0.000126863486953014 * df_copy['PV_cum_capacity MW last year'] +
                        -0.0000000015897058615 * df_copy['total_population'] +
                        0.0000001177719891956 * df_copy['agri_land_area'] +
                        -0.0000000026639139357 * df_copy['tertiary'] +
                        -0.00112664413941627 * df_copy['electricity net consumption (billion kWh)'] +
                        -0.000000002365991027 * df_copy['PV_cum_capacity MW last year^2'] +
                        1.100638785873e-13 * df_copy['PV_cum_capacity MW last year total_population'] +
                        4.51291593995693e-11 * df_copy['PV_cum_capacity MW last year agri_land_area'] +
                        2.67615596474969e-14 * df_copy['PV_cum_capacity MW last year tertiary'] +
                        -0.0000000391619683825 * df_copy['PV_cum_capacity MW last year electricity net consumption (billion kWh)'] +
                        7.21057859501489e-20 * df_copy['total_population^2'] +
                        1.34949730714095e-16 * df_copy['total_population agri_land_area'] +
                        2.8734232274674e-18 * df_copy['total_population tertiary'] +
                        2.44826945291447e-13 * df_copy['total_population electricity net consumption (billion kWh)'] +
                        -1.25964954204518e-13 * df_copy['agri_land_area^2'] +
                        9.98820873105133e-16 * df_copy['agri_land_area tertiary'] +
                        1.06500972411059e-10 * df_copy['agri_land_area electricity net consumption (billion kWh)'] +
                        1.30745956410631e-17 * df_copy['tertiary^2'] +
                        4.30341027811484e-13 * df_copy['tertiary electricity net consumption (billion kWh)'] +
                        -0.0000000591278392236 * df_copy['electricity net consumption (billion kWh)^2'] +
                        -0.296155444707167))

    H2 = np.tanh(0.5 * (-0.0000977521792326478 * df_copy['PV_cum_capacity MW last year'] +
                         -0.000000000604781217 * df_copy['total_population'] +
                         -0.0000000377939513501 * df_copy['agri_land_area'] +
                         -0.0000000061302853917 * df_copy['tertiary'] +
                         -0.00022902187347724 * df_copy['electricity net consumption (billion kWh)'] +
                         0.000000001241413108 * df_copy['PV_cum_capacity MW last year^2'] +
                         3.36151518309743e-14 * df_copy['PV_cum_capacity MW last year total_population'] +
                         6.51215865811433e-12 * df_copy['PV_cum_capacity MW last year agri_land_area'] +
                         7.53064430877896e-14 * df_copy['PV_cum_capacity MW last year tertiary'] +
                         0.0000000089681731447 * df_copy['PV_cum_capacity MW last year electricity net consumption (billion kWh)'] +
                         -2.94956174064961e-19 * df_copy['total_population^2'] +
                         2.05967723157106e-16 * df_copy['total_population agri_land_area'] +
                         -1.76855683207339e-18 * df_copy['total_population tertiary'] +
                         2.71354062341869e-13 * df_copy['total_population electricity net consumption (billion kWh)'] +
                         -1.84207864742007e-14 * df_copy['agri_land_area^2'] +
                         9.80399471700905e-17 * df_copy['agri_land_area tertiary'] +
                         1.08881831877871e-10 * df_copy['agri_land_area electricity net consumption (billion kWh)'] +
                         -8.71190026537734e-18 * df_copy['tertiary^2'] +
                         -3.79322499615014e-13 * df_copy['tertiary electricity net consumption (billion kWh)'] +
                         0.0000000660516422412 * df_copy['electricity net consumption (billion kWh)^2'] +
                         -0.441050458558439))

    H3 = np.tanh(0.5 * (0.0001142838751586 * df_copy['PV_cum_capacity MW last year'] +
                         -0.0000000009989835758 * df_copy['total_population'] +
                         -0.0000004269716695319 * df_copy['agri_land_area'] +
                         -0.0000000008378101285 * df_copy['tertiary'] +
                         0.0000845714760441621 * df_copy['electricity net consumption (billion kWh)'] +
                         -0.000000002530731586 * df_copy['PV_cum_capacity MW last year^2'] +
                         1.48168713613982e-14 * df_copy['PV_cum_capacity MW last year total_population'] +
                         -1.49914479624503e-11 * df_copy['PV_cum_capacity MW last year agri_land_area'] +
                         4.7237253694564e-14 * df_copy['PV_cum_capacity MW last year tertiary'] +
                         0.0000000042883137916 * df_copy['PV_cum_capacity MW last year electricity net consumption (billion kWh)'] +
                         -7.59005747734781e-19 * df_copy['total_population^2'] +
                         -1.51837398733756e-16 * df_copy['total_population agri_land_area'] +
                         -2.20641767235402e-18 * df_copy['total_population tertiary'] +
                         -1.1865999166366e-13 * df_copy['total_population electricity net consumption (billion kWh)'] +
                         7.02545850785395e-14 * df_copy['agri_land_area^2'] +
                         -6.68541646460578e-16 * df_copy['agri_land_area tertiary'] +
                         -7.37306757304976e-11 * df_copy['agri_land_area electricity net consumption (billion kWh)'] +
                         -4.87041773186352e-18 * df_copy['tertiary^2'] +
                         1.7993141632092e-13 * df_copy['tertiary electricity net consumption (billion kWh)'] +
                         0.0000000089580315416 * df_copy['electricity net consumption (billion kWh)^2'] +
                         0.163198466179031))

    H4 = np.tanh(0.5 * (-0.000134821120976129 * df_copy['PV_cum_capacity MW last year'] +
                         -0.0000000006232232636 * df_copy['total_population'] +
                         -0.0000000396388825441 * df_copy['agri_land_area'] +
                         -0.0000000027769425887 * df_copy['tertiary'] +
                         -0.0000277352686787995 * df_copy['electricity net consumption (billion kWh)'] +
                         0.0000000004699867634 * df_copy['PV_cum_capacity MW last year^2'] +
                         2.83335320862577e-15 * df_copy['PV_cum_capacity MW last year total_population'] +
                         4.54488660558863e-12 * df_copy['PV_cum_capacity MW last year agri_land_area'] +
                         -1.04510961760782e-14 * df_copy['PV_cum_capacity MW last year tertiary'] +
                         -0.0000000032970563671 * df_copy['PV_cum_capacity MW last year electricity net consumption (billion kWh)'] +
                         -7.17407260508378e-19 * df_copy['total_population^2'] +
                         -1.7206443222721e-16 * df_copy['total_population agri_land_area'] +
                         -2.43375205873187e-19 * df_copy['total_population tertiary'] +
                         -1.67056301155682e-14 * df_copy['total_population electricity net consumption (billion kWh)'] +
                         -3.17773563630055e-15 * df_copy['agri_land_area^2'] +
                         2.82505653226827e-17 * df_copy['agri_land_area tertiary'] +
                         2.02435290615452e-11 * df_copy['agri_land_area electricity net consumption (billion kWh)'] +
                         -2.07286491027015e-19 * df_copy['tertiary^2'] +
                         9.63182741493233e-14 * df_copy['tertiary electricity net consumption (billion kWh)'] +
                         0.0000000103308308397 * df_copy['electricity net consumption (billion kWh)^2'] +
                         -0.517489544041135))

    H5 = np.tanh(0.5 * (0.0000950745043247113 * df_copy['PV_cum_capacity MW last year'] +
                         -2.33703247528084e-10 * df_copy['total_population'] +
                         -0.0000004638148723527 * df_copy['agri_land_area'] +
                         -0.0000000035712730899 * df_copy['tertiary'] +
                         0.000404565757306633 * df_copy['electricity net consumption (billion kWh)'] +
                         0.0000000007537342804 * df_copy['PV_cum_capacity MW last year^2'] +
                         -1.718148626913e-16 * df_copy['PV_cum_capacity MW last year total_population'] +
                         2.54917266975063e-12 * df_copy['PV_cum_capacity MW last year agri_land_area'] +
                         2.87628571718513e-14 * df_copy['PV_cum_capacity MW last year tertiary'] +
                         -0.0000000026323721167 * df_copy['PV_cum_capacity MW last year electricity net consumption (billion kWh)'] +
                         3.62396247903318e-19 * df_copy['total_population^2'] +
                         1.31592716593391e-16 * df_copy['total_population agri_land_area'] +
                         1.35346401961134e-18 * df_copy['total_population tertiary'] +
                         1.32127428906212e-13 * df_copy['total_population electricity net consumption (billion kWh)'] +
                         -1.14896136182846e-14 * df_copy['agri_land_area^2'] +
                         -2.33294123516837e-16 * df_copy['agri_land_area tertiary'] +
                         6.88181392012085e-11 * df_copy['agri_land_area electricity net consumption (billion kWh)'] +
                         -9.74591333089174e-19 * df_copy['tertiary^2'] +
                         1.44266664477758e-13 * df_copy['tertiary electricity net consumption (billion kWh)'] +
                         0.0000000760755795999 * df_copy['electricity net consumption (billion kWh)^2'] +
                         0.110528889593336))

    HH1 = np.tanh(0.5 * (0.780248737206399 * H1 + -0.216276418120949 * H2 + 0.391339683603982 * H3 +
                         0.0570303799537834 * H4 + 0.287303386716677 * H5 + -0.107972401571361))

    HH2 = np.tanh(0.5 * (-0.531726211014146 * H1 + -0.87861905323589 * H2 + 0.71771256675092 * H3 +
                          -0.118378268337962 * H4 + 0.173599743047059 * H5 + 1.06634058201359))

    HH3 = np.tanh(0.5 * (-0.438413322064418 * H1 + 0.248282721333174 * H2 + -0.284305058218938 * H3 +
                          0.443236583207238 * H4 + -0.42370588402224 * H5 + -0.123820775950094))

    HH4 = np.tanh(0.5 * (-0.00405470565909489 * H1 + 0.0492513658606939 * H2 + -0.155332422611707 * H3 +
                          0.0678568111558966 * H4 + -0.014803173526397 * H5 + 0.00558635353543435))

    HH5 = np.tanh(0.5 * (-0.82583443708676 * H1 + -0.462977443559105 * H2 + 0.501610348607324 * H3 +
                          0.299119475529032 * H4 + -0.339206525599504 * H5 + -0.970359594626817))

    THETA1 = -15521.1880757344 * HH1 + -69042.8077872028 * HH2 + -62416.5052391983 * HH3 + \
             7501.51351162299 * HH4 + 53831.0800648976 * HH5 + 53545.5675300834

   
    # Response Mapping Code
    df_copy['Predicted_PV_capacity_additions_MW'] = THETA1

    return df_copy


def plot_actual_vs_predicted(df, legend=True, save_figure=False):
    """
    Plot actual vs predicted capacity additions from the DataFrame.

    Parameters:
    - df (pd.DataFrame): DataFrame containing the data.
    - legend (bool, optional): If True, display the legend. Default is True.
    - save_figure (bool, optional): If True, saves the figure with the specified file name. Default is False.

    """
    
    # Define a function to format the numbers with thousand comma separator
    def format_func(value, tick_number):
        return "{:,.0f}".format(value)

    # Linear plot
    sns.lmplot(x='PV_capacity_additions_MW', y='Predicted_PV_capacity_additions_MW', data=df, fit_reg=False,
               height=7, hue='set', hue_order=['train', 'test'], legend=False)
    plt.ylim(-5000, 70000)
    plt.xlim(-5000, 70000)
    line_coords = np.arange(-5000, 70000)
    plt.plot(line_coords, line_coords, color='darkorange', linestyle='--')

    # Set the formatter for both x and y axis
    plt.gca().xaxis.set_major_formatter(ticker.FuncFormatter(format_func))
    plt.gca().yaxis.set_major_formatter(ticker.FuncFormatter(format_func))

    plt.ylabel('Predicted Capacity Additions (MW)', fontweight='bold')
    plt.xlabel('Actual Capacity Additions (MW)', fontweight='bold')

    if legend:
        plt.legend(loc=2)

    if save_figure:
        plt.savefig('FIG3.svg', format='svg', bbox_inches="tight")

    plt.tight_layout()
    plt.show()
        
#     # Linear plot
#     sns.lmplot(x='PV_capacity_additions_MW', y='Predicted_PV_capacity_additions_MW', data=df, fit_reg=False,
#                height=7, hue='set', hue_order=['train', 'test'], legend=False)
#     plt.ylim(-5000, 70000)
#     plt.xlim(-5000, 70000)
#     line_coords = np.arange(-5000, 70000)
#     plt.plot(line_coords, line_coords, color='darkorange', linestyle='--')
#     # plt.plot(line_coords, line_coords, color='darkgray', linestyle='--')
#     # plt.ylabel('Predicted Capacity Additions (MW)', fontsize=14, fontweight='bold')
#     # plt.xlabel('Actual Capacity Additions (MW)', fontsize=14, fontweight='bold')
#     plt.ylabel('Predicted Capacity Additions (MW)', fontweight='bold')
#     plt.xlabel('Actual Capacity Additions (MW)', fontweight='bold')
    
#     if legend:
#         plt.legend(loc=2)
        
#     if save_figure:
#         # plt.savefig('FIG3.eps', format='eps', dpi=1200, bbox_inches="tight")
#         plt.savefig('FIG3.svg', format='svg', bbox_inches="tight")

#     plt.tight_layout()
#     plt.show()
    
    # Logarithmic plot
    sns.lmplot(x='PV_capacity_additions_MW', y='Predicted_PV_capacity_additions_MW', data=df, fit_reg=False,
               height=7, hue='set', hue_order=['train', 'test'], legend=False)

    plt.yscale("log")
    plt.xscale("log")
    plt.ylim(0.0001, 1000000)
    plt.xlim(0.0001, 1000000)
    line_coords = np.arange(0.0001, 1000000)
    plt.plot(line_coords, line_coords, color='darkorange', linestyle='--')
    # plt.ylabel('Predicted Capacity Additions (MW)', fontsize=14, fontweight='bold')
    # plt.xlabel('Actual Capacity Additions (MW)', fontsize=14, fontweight='bold')
    plt.ylabel('Predicted Capacity Additions (MW)', fontweight='bold')
    plt.xlabel('Actual Capacity Additions (MW)', fontweight='bold')
    
    if legend:
        plt.legend(loc=2)

    if save_figure:
        # plt.savefig('FIG4.eps', format='eps', dpi=1200, bbox_inches="tight")
        plt.savefig('FIG4.svg', format='svg', bbox_inches="tight")

    plt.tight_layout()
    plt.show()

    
    return 

def country_cumulative_error(df, save_figure=False):
    """
    Calculate the cumulative error per country and plot the country-wise error distribution.

    Parameters:
    - df (pd.DataFrame): DataFrame containing the data.
    - save_figure (bool, optional): If True, saves the figure with the specified file name. Default is False.

    """
    df['Cumulative_PV_Capacity_MW'] = df['PV_cum_capacity MW last year'] + df['PV_capacity_additions_MW']
    df['Predicted_Cumulative_PV_Capacity_MW'] = df['PV_cum_capacity MW last year'] + df['Predicted_PV_capacity_additions_MW']
    df['Cumulative_Residual'] = df['Cumulative_PV_Capacity_MW'] - df['Predicted_Cumulative_PV_Capacity_MW']

    countrymcap = df.groupby("Country")['Cumulative_PV_Capacity_MW'].mean().to_frame()

    # calculating the mean absolute error per country in the test set
    countrymae = df.groupby("Country")['Cumulative_Residual'].mean().to_frame()
    countrymcap = pd.concat([countrymcap, countrymae], axis=1)
    countrymcap = countrymcap.rename(columns={'Cumulative_PV_Capacity_MW': 'MCAP', 'Cumulative_Residual': 'MAE'})
    countrymcap['Country_Error'] = (countrymcap['MAE'] / countrymcap['MCAP']) * 100
    countrymcap = countrymcap.replace([np.inf, -np.inf], np.nan).dropna(axis=0)
    print(countrymcap)

    # Convert index to a column
    countrymcap.reset_index(inplace=True)

    # Rename the newly created column
    countrymcap.rename(columns={'index': 'Country'}, inplace=True)
    
    countrymcap['Country_Error_abs'] = countrymcap['Country_Error'].abs()
    countrymcap['Country_Error_log'] = np.log10(countrymcap['Country_Error_abs'])  # Apply log10 transformation
    
    # Fetch a list of all countries using pycountry
    all_countries = [country.name for country in pycountry.countries]

    # Find missing countries
    missing_countries = list(set(all_countries) - set(countrymcap['Country']))

    # Create a DataFrame for missing countries
    missing_df = pd.DataFrame({'Country': missing_countries})

    # Concatenate the original DataFrame with the DataFrame containing missing countries
    countrymcap = pd.concat([countrymcap, missing_df], ignore_index=True)

    # Drop rows where 'Country' is 'United Kingdom'
    countrymcap = countrymcap[countrymcap['Country'] != 'United Kingdom']
    
    # define error ranges
    error_ranges = [
        {'min': 0, 'max': 1, 'label': '< 1'},
        {'min': 1, 'max': 5, 'label': '1–5'},
        {'min': 5, 'max': 10, 'label': '5–10'},
        {'min': 10, 'max': 20, 'label': '10–20'},
        {'min': 20, 'max': 50, 'label': '20–50'},
        {'min': 50, 'max': 100, 'label': '50–100'},
        {'min': 100, 'max': 1000000, 'label': '≥ 100'},
    ]

    mcap_ranges = [
        {'min': 0, 'max': 1, 'label': '< 1'},
        {'min': 1, 'max': 10, 'label': '1–10'},
        {'min': 10, 'max': 100, 'label': '10–100'},
        {'min': 100, 'max': 1000, 'label': '100–1000'},
        {'min': 1000, 'max': 10000, 'label': '1000–10000'},
        {'min': 10000, 'max': 100000000, 'label': '≥ 10000'},
    ]


    # Function to assign label based on value
    def assign_label(value, ranges):
        for range_ in ranges:
            if range_['min'] <= value < range_['max']:
                return range_['label']
    
    # Apply the function to create a new column with labels
    countrymcap['Error_Range'] = countrymcap['Country_Error_abs'].apply(assign_label, ranges=error_ranges)
    countrymcap['MCAP_Range'] = countrymcap['MCAP'].apply(assign_label, ranges=mcap_ranges)

    # Plotting map with Plotly
    fig = px.choropleth(countrymcap, locations='Country', locationmode='country names', color='Error_Range',
                        hover_name='Country', hover_data=["Country_Error_abs", "MCAP"], 
                        fitbounds="locations", 
                        color_discrete_sequence=['#fde725', '#b5de2b', '#6ece58', '#1f9e89', '#31688e','#482878', '#440154'],
                        # px.colors.sequential.Viridis_r, 
                        category_orders = {
                            'Error_Range': [
                                '< 1',
                                '1–5',
                                '5–10',
                                '10–20',
                                '20–50',
                                '50–100',
                                '≥ 100',
                            ]}, labels={'Error_Range' : 'Error Range (%)',
                                'Country_Error_abs' : 'Country Error (%)',
                                         'MCAP': 'Mean Cumulative Capacity (MW)'}, 
                       )

    # Adjust map geo options
    fig.update_geos(showcountries=True, 
                    showcoastlines=True,
                    showland=False, 
                    fitbounds=False,
                    framewidth = 1,
                   )
    fig.update_layout(
    geo=dict(
        lataxis=dict(range=[-55, 80]), 
        lonaxis=dict(range=[-145, 180])
    ))
    

    # Adjust map layout styling
    fig.update_layout(
        showlegend=True,
        legend_title_text='<b>Country Error (%)</b>',
        autosize=False,
        margin = dict(
                    l=0,
                    r=0,
                    b=0,
                    t=0,
                    pad=4,
                    autoexpand=True
                ),
        legend=dict(orientation='v', x=0.02, y=0.05, yanchor="bottom", xanchor="left", bordercolor='black', borderwidth=1,),
        height = 450,
        width=1000, 
    )

    fig.show()
    
    # Plotting mean cumulative capacity with Plotly
    fig2 = px.choropleth(countrymcap, locations='Country', locationmode='country names', color='MCAP_Range',
                        hover_name='Country', hover_data=["Country_Error_abs", "MCAP"], 
                        color_discrete_sequence=['#fde725', '#b5de2b', '#1f9e89', '#31688e',  '#482878', '#440154'],
                        # px.colors.sequential.Viridis_r,
                        category_orders = {
                            'MCAP_Range': [
                                '< 1',
                                '1–10',
                                '10–100',
                                '100–1000',
                                '1000–10000',
                                '≥ 10000',
                            ]}, labels={'Error_Range' : 'Error Range (%)',
                                'Country_Error_abs' : 'Country Error (%)',
                                         'MCAP': 'Mean Cumulative Capacity (MW)'} )
    fig2.update_layout(
    geo=dict(
        lataxis=dict(range=[-55, 80]), 
        lonaxis=dict(range=[-145, 180])
    ))
    
    # Adjust map layout styling
    fig2.update_layout(
        showlegend=True,
        legend_title_text='<b>Mean Capacity (MW)</b>',
        autosize=False,
        margin = dict(
                    l=0,
                    r=0,
                    b=0,
                    t=0,
                    pad=4,
                    autoexpand=True
                ),
        legend=dict(orientation='v', x=0.02, y=0.05, yanchor="bottom", xanchor="left", bordercolor='black', borderwidth=1,),
        width=1000, 
        height = 450,
    )

    # Adjust map geo options
    fig2.update_geos(showcountries=True, 
                    showland=False, 
                    fitbounds=False,
                   )

    fig2.show()

    if save_figure:
        fig.write_image("FIG5.svg", format="svg", engine="orca")
        fig2.write_image("FIG10.svg", format="svg", engine="orca")

    return countrymcap

# def country_cumulative_error(df, save_figure=False):
#     """
#     Calculate the cumulative error per country and plot the country-wise error distribution.

#     Parameters:
#     - df (pd.DataFrame): DataFrame containing the data.
#     - save_figure (bool, optional): If True, saves the figure with the specified file name. Default is False.

#     """
#     df['Cumulative_PV_Capacity_MW'] = df['PV_cum_capacity MW last year'] + df['PV_capacity_additions_MW']
#     df['Predicted_Cumulative_PV_Capacity_MW'] = df['PV_cum_capacity MW last year'] + df['Predicted_PV_capacity_additions_MW']
#     df['Cumulative_Residual'] = df['Cumulative_PV_Capacity_MW'] - df['Predicted_Cumulative_PV_Capacity_MW']

#     countrymcap = df.groupby("Country")['Cumulative_PV_Capacity_MW'].mean().to_frame()

#     # calculating the mean absolute error per country in the test set
#     countrymae = df.groupby("Country")['Cumulative_Residual'].mean().to_frame()
#     countrymcap = pd.concat([countrymcap, countrymae], axis=1)
#     countrymcap = countrymcap.rename(columns={'Cumulative_PV_Capacity_MW': 'MCAP', 'Cumulative_Residual': 'MAE'})
#     countrymcap['Country_Error'] = (countrymcap['MAE'] / countrymcap['MCAP']) * 100
#     countrymcap = countrymcap.replace([np.inf, -np.inf], np.nan).dropna(axis=0)
#     print(countrymcap)

#     # Convert index to a column
#     countrymcap.reset_index(inplace=True)

#     # Rename the newly created column
#     countrymcap.rename(columns={'index': 'Country'}, inplace=True)
    
#     countrymcap['Country_Error_abs'] = countrymcap['Country_Error'].abs()
#     countrymcap['Country_Error_log'] = np.log10(countrymcap['Country_Error_abs'])  # Apply log10 transformation
    
#     # Fetch a list of all countries using pycountry
#     all_countries = [country.name for country in pycountry.countries]

#     # Find missing countries
#     missing_countries = list(set(all_countries) - set(countrymcap['Country']))

#     # Create a DataFrame for missing countries
#     missing_df = pd.DataFrame({'Country': missing_countries})

#     # Concatenate the original DataFrame with the DataFrame containing missing countries
#     countrymcap = pd.concat([countrymcap, missing_df], ignore_index=True)

#     # Drop rows where 'Country' is 'United Kingdom'
#     countrymcap = countrymcap[countrymcap['Country'] != 'United Kingdom']
    
#     # define error ranges
#     error_ranges = [
#     {'min': 0, 'max': 1, 'label': '< 1'},
#     {'min': 1, 'max': 5, 'label': '1-5'},
#     {'min': 5, 'max': 10, 'label': '5-10'},
#     {'min': 10, 'max': 20, 'label': '10 - 20'},
#     {'min': 20, 'max': 50, 'label': '20 - 50'},
#     {'min': 50, 'max': 100, 'label': '50 - 100'},
#     {'min': 100, 'max': 1000000, 'label': '≥ 100'},
# ]
    
#     mcap_ranges = [
#     {'min': 0, 'max': 1, 'label': '< 1'},
#     {'min': 1, 'max': 10, 'label': '1 - 10'},
#     {'min': 10, 'max': 100, 'label': '10 - 100'},
#     {'min': 100, 'max': 1000, 'label': '100 - 1000'},
#     {'min': 1000, 'max': 10000, 'label': '1000 - 10000'},
#     {'min': 10000, 'max': 100000000, 'label': '≥ 10000'},
# ]

#     # Function to assign label based on value
#     def assign_label(value, ranges):
#         for range_ in ranges:
#             if range_['min'] <= value < range_['max']:
#                 return range_['label']
    
#     # Apply the function to create a new column with labels
#     countrymcap['Error_Range'] = countrymcap['Country_Error_abs'].apply(assign_label, ranges=error_ranges)
#     countrymcap['MCAP_Range'] = countrymcap['MCAP'].apply(assign_label, ranges=mcap_ranges)

#     # Plotting map with Plotly
#     fig = px.choropleth(countrymcap, locations='Country', locationmode='country names', color='Error_Range',
#                         hover_name='Country', hover_data=["Country_Error_abs", "MCAP"], 
#                         fitbounds="locations", 
#                         color_discrete_sequence=['#fde725', '#b5de2b', '#6ece58', '#1f9e89', '#31688e','#482878', '#440154'],
#                         # px.colors.sequential.Viridis_r, 
#                         category_orders={
#                           'Error_Range' : [
#                               '< 1',
#                               '1-5',
#                               '5-10',
#                               '10 - 20',
#                               '20 - 50',
#                               '50 - 100',
#                               '≥ 100',
#                               ]}, labels={'Error_Range' : 'Error Range (%)',
#                                 'Country_Error_abs' : 'Country Error (%)',
#                                          'MCAP': 'Mean Cumulative Capacity (MW)'}, 
#                        )

#     # Adjust map geo options
#     fig.update_geos(showcountries=True, 
#                     showcoastlines=True,
#                     showland=False, 
#                     # showocean=True,
#                     fitbounds=False,
#                     # fitbounds="locations", 
#                     # visible=False,
#                     # subunitcolor='black'
#                     framewidth = 1,
#                     # oceancolor= '#F0FFFF',
#                     # landcolor = "#F0DC82"
#                    )
#     fig.update_layout(
#     geo=dict(
#         lataxis=dict(range=[-55, 80]), 
#         lonaxis=dict(range=[-145, 180])
#     ))
    
#     # fig.update_layout(
#     # geo=dict(
#     #     center=dict(lon=0, lat=0),  # Set the center
#     #     projection_scale=10,  # Adjust the zoom level as needed
#     # )
# # )
#     # Adjust map layout styling
#     fig.update_layout(
#         showlegend=True,
#         legend_title_text='<b>Country Error (%)</b>',
#         autosize=False,
#         margin = dict(
#                     l=0,
#                     r=0,
#                     b=0,
#                     t=0,
#                     pad=4,
#                     autoexpand=True
#                 ),
#         legend=dict(orientation='v', x=0.02, y=0.05, yanchor="bottom", xanchor="left", bordercolor='black', borderwidth=1,),
#         height = 450,
#         width=1000, 
#     )

#     fig.show()
    
#     # Plotting mean cumulative capacity with Plotly
#     fig2 = px.choropleth(countrymcap, locations='Country', locationmode='country names', color='MCAP_Range',
#                         hover_name='Country', hover_data=["Country_Error_abs", "MCAP"], 
#                         color_discrete_sequence=['#fde725', '#b5de2b', '#1f9e89', '#31688e',  '#482878', '#440154'],
#                         # px.colors.sequential.Viridis_r,
#                         category_orders={
#                           'MCAP_Range' : [
#                               '< 1',
#                               '1 - 10',
#                               '10 - 100',
#                               '100 - 1000',
#                               '1000 - 10000',
#                               '≥ 10000',
#                               ]}, labels={'Error_Range' : 'Error Range (%)',
#                                 'Country_Error_abs' : 'Country Error (%)',
#                                          'MCAP': 'Mean Cumulative Capacity (MW)'} )
#     fig2.update_layout(
#     geo=dict(
#         lataxis=dict(range=[-55, 80]), 
#         lonaxis=dict(range=[-145, 180])
#     ))
    
#     # Adjust map layout styling
#     fig2.update_layout(
#         showlegend=True,
#         legend_title_text='<b>Mean Capacity (MW)</b>',
#         autosize=False,
#         margin = dict(
#                     l=0,
#                     r=0,
#                     b=0,
#                     t=0,
#                     pad=4,
#                     autoexpand=True
#                 ),
#         legend=dict(orientation='v', x=0.02, y=0.05, yanchor="bottom", xanchor="left", bordercolor='black', borderwidth=1,),
#         width=1000, 
#         height = 450,
#     )

#     # Adjust map geo options
#     fig2.update_geos(showcountries=True, 
#                     showland=False, 
#                     fitbounds=False,
#                     # fitbounds="locations",
#                    )

#     fig2.show()

#     if save_figure:
#         # fig.write_image("FIG5.eps", format="eps", engine="orca", scale=1)
#         # fig2.write_image("FIG10.eps", format="eps", engine="orca", scale=1)
#         fig.write_image("FIG5.svg", format="svg", engine="orca")
#         fig2.write_image("FIG10.svg", format="svg", engine="orca")
#         # fig.write_image("FIG5.png", format="png", engine="orca", scale=1)
#         # fig2.write_image("FIG10.png", format="png", engine="orca", scale=1)
# #     # Plotting Country_Error as histogram
# #     plt.figure(figsize=(8, 20))
# #     countrymcap['Country_Error'].abs().sort_values().plot(kind='barh', legend=None)
# #     plt.xlabel('Country Error (%)')
# #     plt.ylabel('')
# #     plt.xscale('log')

# #     if save_figure:
# #         plt.savefig('FIG5.eps', format='eps', dpi=1200, bbox_inches="tight")

# #     plt.show()
#     return countrymcap

def yearly_error(df, save_figure=False):
    """
    Calculate the yearly error and plot the average cumulative capacity and yearly error over time.

    Parameters:
    - df (pd.DataFrame): DataFrame containing the data.
    - save_figure (bool, optional): If True, saves the figures with specified file names. Default is False.

    """
    
    df['Cumulative_PV_Capacity_MW'] = df['PV_cum_capacity MW last year'] + df['PV_capacity_additions_MW']
    df['Predicted_Cumulative_PV_Capacity_MW'] = df['PV_cum_capacity MW last year'] + df['Predicted_PV_capacity_additions_MW']
    df['Cumulative_Residual'] = df['Cumulative_PV_Capacity_MW'] - df['Predicted_Cumulative_PV_Capacity_MW']

    # To calculate the average capacity, mea, and normalized error per year
    yearlymcap = df.groupby("TIME")['Cumulative_PV_Capacity_MW'].mean().to_frame()
    yearlymae = df.groupby("TIME")['Cumulative_Residual'].mean().abs().to_frame()
    yearlymcap = pd.concat([yearlymcap, yearlymae], axis=1)
    yearlymcap = yearlymcap.rename(columns={'Cumulative_PV_Capacity_MW': 'MCAP', 'Cumulative_Residual': 'MAE'})
    yearlymcap['Yearly_Error'] = (yearlymcap['MAE'] / yearlymcap['MCAP']) * 100
    print(yearlymcap)

    # Plotting MCAP
    plt.figure(figsize=(8, 4))
    sns.scatterplot(data=yearlymcap, x="TIME", y="MCAP")
    plt.ylabel('Average Cumulative Capacity (MW)', fontweight='bold')
    plt.xlabel('Year', fontweight='bold')
    plt.yscale('log')

    if save_figure:
        # plt.savefig('FIG6.eps', format='eps', dpi=1200, bbox_inches='tight')
        plt.savefig('FIG6.svg', format='svg', bbox_inches="tight")

    plt.show()

    # Plotting Yearly_Error
    plt.figure(figsize=(8, 4))
    sns.scatterplot(data=yearlymcap, x="TIME", y="Yearly_Error")
    plt.ylabel('Yearly Error (%)', fontweight='bold')
    plt.xlabel('Year', fontweight='bold')
    plt.yscale('log')

    if save_figure:
        # plt.savefig('FIG7.eps', format='eps', dpi=1200, bbox_inches='tight')
        plt.savefig('FIG7.svg', format='svg', bbox_inches="tight")

    plt.show()

    return

def global_error(df, df_name):
    r2 = r2_score(df['PV_capacity_additions_MW'], df['Predicted_PV_capacity_additions_MW'])
    print(f"The R2 score for the {df_name} model is: {r2:.2f}")

    mae = mean_absolute_error(df['PV_capacity_additions_MW'], df['Predicted_PV_capacity_additions_MW'])
    print(f"The Mean Absolute Error for the {df_name} model is: {mae:.0f} MW")

    mse = mean_squared_error(df['PV_capacity_additions_MW'], df['Predicted_PV_capacity_additions_MW'])
    print(f"The Mean Squared Error for the {df_name} model is: {mse:.2e} MW²")

    rmse = np.sqrt(mse)
    print(f"The Root Mean Squared Error for the {df_name} model is: {rmse:.0f} MW")

    df['Cumulative_PV_Capacity_MW'] = df['PV_cum_capacity MW last year'] + df['PV_capacity_additions_MW']
    mean_cumulative_capacity = df['Cumulative_PV_Capacity_MW'].mean()
    global_error_cumulative = (mae / mean_cumulative_capacity) * 100

    print(f"The Global Error for the {df_name} model is: {global_error_cumulative:.1f} %")

    
    
    
# This function shares x and y axis names for subplots
# def plot_timeseries_by_country(df, selected_countries=None, columns=2, legend=True, save_figure=False):
#     """
#     Create time series plots of PV capacity additions and predicted capacity additions by country.

#     Parameters:
#     - df (pd.DataFrame): The input DataFrame containing the dataset.
#     - selected_countries (list, optional): A list of country names to plot. If None, all unique countries in the dataset
#       will be plotted.
#     - columns (int, optional): Number of columns in the subplot grid.
#     - legend (bool, optional): If True, display the legend. Default is True.
#     - save_figure (bool, optional): If True, saves the figure with the specified file name. Default is False.

#     Returns:
#     None

#     Example Usage:
#     >>> plot_timeseries_by_country(df)  # Plot for all unique countries in the dataset
#     >>> plot_timeseries_by_country(df, selected_countries=['Country A', 'Country B'])  # Plot for specific countries.
#     """
#     # Convert TIME column to datetime
#     df['TIME'] = pd.to_datetime(df['TIME'])
    
#     if selected_countries is None:
#         # If selected_countries is not provided, plot all unique countries
#         selected_countries = df['Country'].unique()

#     # Calculate the number of rows needed based on the number of selected countries
#     rows = math.ceil(len(selected_countries) / columns)

#     # Create a subplot grid
#     fig, axes = plt.subplots(rows, columns, figsize=(15, 4 * rows), sharex=False, sharey=False)

#     # Flatten the axes array for easy iteration
#     axes = axes.flatten()

#     for i, country in enumerate(selected_countries):
#         country_data = df[df['Country'] == country]

#         # Calculate row and column indices
#         row_index = i // columns
#         col_index = i % columns

#         # Select the current axis
#         ax = axes[i]

#         # Plot PV capacity additions
#         sns.lineplot(x='TIME', y='PV_capacity_additions_MW', data=country_data, label='Actual', ax=ax)
#         sns.scatterplot(x='TIME', y='PV_capacity_additions_MW', data=country_data, ax=ax)
#         # Plot Predicted PV capacity additions
#         sns.lineplot(x='TIME', y='Predicted_PV_capacity_additions_MW', data=country_data, label='Predicted', ax=ax)
#         sns.scatterplot(x='TIME', y='Predicted_PV_capacity_additions_MW', data=country_data, ax=ax)
        
#         # Set labels and title
#         ax.set_xlabel('Year', fontweight='bold')
#         ax.set_ylabel('Capacity Additions (MW)', fontweight='bold')
#         ax.set_title(f'{country}', fontweight='bold')

#         if legend:
#             # If legend is True, show legend
#             ax.legend(loc=2)
#         else:
#             # If legend is False, remove legend
#             ax.legend().remove()
        
        
#         # Remove y-axis title for plots in the second column
#         if col_index == 1:
#             ax.set_ylabel('')
        
#         # Remove x-axis title for plots not in the last row of all columns
#         if row_index != rows - 1:
#             ax.set_xlabel('')

#     # Adjust layout for better spacing
#     plt.tight_layout()
    
#     if save_figure:
#         # plt.savefig('FIG9.eps', format='eps', dpi=1200, bbox_inches="tight")
#         plt.savefig('FIG9.svg', format='svg', bbox_inches="tight")
#     # Show the plot
#     plt.show()
    

#     return 

def plot_timeseries_by_country(df, selected_countries=None, columns=2, legend=True, save_figure=False):
    """
    Create time series plots of PV capacity additions and predicted capacity additions by country.

    Parameters:
    - df (pd.DataFrame): The input DataFrame containing the dataset.
    - selected_countries (list, optional): A list of country names to plot. If None, all unique countries in the dataset
      will be plotted.
    - columns (int, optional): Number of columns in the subplot grid.
    - legend (bool, optional): If True, display the legend. Default is True.
    - save_figure (bool, optional): If True, saves the figure with the specified file name. Default is False.

    Returns:
    None

    Example Usage:
    >>> plot_timeseries_by_country(df)  # Plot for all unique countries in the dataset
    >>> plot_timeseries_by_country(df, selected_countries=['Country A', 'Country B'])  # Plot for specific countries.
    """
    # Convert TIME column to datetime
    df['TIME'] = pd.to_datetime(df['TIME'])
    
    if selected_countries is None:
        # If selected_countries is not provided, plot all unique countries
        selected_countries = df['Country'].unique()

    # Calculate the number of rows needed based on the number of selected countries
    rows = math.ceil(len(selected_countries) / columns)

    # Create a subplot grid
    fig, axes = plt.subplots(rows, columns, figsize=(15, 4 * rows), sharex=False, sharey=False)

    # Flatten the axes array for easy iteration
    axes = axes.flatten()

    for i, country in enumerate(selected_countries):
        country_data = df[df['Country'] == country]

        # Calculate row and column indices
        row_index = i // columns
        col_index = i % columns

        # Select the current axis
        ax = axes[i]

        # Plot PV capacity additions
        sns.lineplot(x='TIME', y='PV_capacity_additions_MW', data=country_data, label='Actual', ax=ax)
        sns.scatterplot(x='TIME', y='PV_capacity_additions_MW', data=country_data, ax=ax)
        # Plot Predicted PV capacity additions
        sns.lineplot(x='TIME', y='Predicted_PV_capacity_additions_MW', data=country_data, label='Predicted', ax=ax)
        sns.scatterplot(x='TIME', y='Predicted_PV_capacity_additions_MW', data=country_data, ax=ax)
        
        # Set labels and title
        ax.set_xlabel('Year', fontweight='bold')
        ax.set_ylabel('Capacity Additions (MW)', fontweight='bold')
        ax.set_title(f'{country}', fontweight='bold')

        if legend:
            # If legend is True, show legend
            ax.legend(loc=2)
        else:
            # If legend is False, remove legend
            ax.legend().remove()
        
        # Formatting y-axis ticks using ScalarFormatter
        def format_func(value, tick_number):
            if value >= 10000:  # Add commas for numbers with five or more digits
                return '{:,.0f}'.format(value)
            else:
                return '{:.0f}'.format(value)
        
        formatter = plt.FuncFormatter(format_func)
        ax.yaxis.set_major_formatter(formatter)
        
        # Remove y-axis title for plots in the second column
        if col_index == 1:
            ax.set_ylabel('')
        
        # Remove x-axis title for plots not in the last row of all columns
        if row_index != rows - 1:
            ax.set_xlabel('')

    # Adjust layout for better spacing
    plt.tight_layout()
    
    if save_figure:
        plt.savefig('FIG9.svg', format='svg', bbox_inches="tight")
        
    # Show the plot
    plt.show()

    return

# This function plots each subplot seperately 
def plot_timeseries_by_country_sep_axis(df, selected_countries=None, columns=2):
    """
    Create time series plots of PV capacity additions and predicted capacity additions by country.

    Parameters:
    - df (pd.DataFrame): The input DataFrame containing the dataset.
    - selected_countries (list, optional): A list of country names to plot. If None, all unique countries in the dataset
      will be plotted.
    - columns (int, optional): Number of columns in the subplot grid.

    Returns:
    None

    Example Usage:
    >>> plot_timeseries_by_country(df)  # Plot for all unique countries in the dataset
    >>> plot_timeseries_by_country(df, selected_countries=['Country A', 'Country B'])  # Plot for specific countries.
    """
    # Convert TIME column to datetime
    df['TIME'] = pd.to_datetime(df['TIME'])
    
    if selected_countries is None:
        # If selected_countries is not provided, plot all unique countries
        selected_countries = df['Country'].unique()

    # Calculate the number of rows needed based on the number of selected countries
    rows = math.ceil(len(selected_countries) / columns)

    # Create a subplot grid
    fig, axes = plt.subplots(rows, columns, figsize=(15, 4 * rows), sharex=False, sharey=False)

    # Flatten the axes array for easy iteration
    axes = axes.flatten()

    for i, country in enumerate(selected_countries):
        country_data = df[df['Country'] == country]

        # Select the current axis
        ax = axes[i]

        # Plot PV capacity additions
        sns.lineplot(x='TIME', y='PV_capacity_additions_MW', data=country_data, label='PV Capacity Additions', ax=ax)
        sns.scatterplot(x='TIME', y='PV_capacity_additions_MW', data=country_data, ax=ax)
        # Plot Predicted PV capacity additions
        sns.lineplot(x='TIME', y='Predicted_PV_capacity_additions_MW', data=country_data, label='Predicted Capacity Additions', ax=ax)
        sns.scatterplot(x='TIME', y='Predicted_PV_capacity_additions_MW', data=country_data, ax=ax)
        
        # Set labels and title
        ax.set_xlabel('Year')
        ax.set_ylabel('Capacity Additions (MW)')
        ax.set_title(f'{country}')

        # Show legend
        ax.legend()

    # Adjust layout for better spacing
    plt.tight_layout()

    # Show the plot
    plt.show()


    

def calculate_and_plot_capacity_difference(df, start_year, end_year, save_figure=False):
    """
    Calculate the sum of 'Predicted_PV_capacity_additions_MW' and 'PV_capacity_additions_MW' for each country
    within a specified continuous year range and then visualize the capacity difference.

    Parameters:
    - df (DataFrame): The input DataFrame containing columns 'Country', 'TIME',
                     'Predicted_PV_capacity_additions_MW', and 'PV_capacity_additions_MW'.
    - start_year (int): The start year of the desired continuous year range.
    - end_year (int): The end year of the desired continuous year range.
    - save_figure (bool, optional): If True, saves the figure with the specified file name. Default is False.

    Returns:
    - DataFrame: A DataFrame with the sum of capacities for each country within the specified year range.
                 It includes the country name, the sum of 'Predicted_PV_capacity_additions_MW',
                 the sum of 'PV_capacity_additions_MW', and the capacity difference between the two.

    Example:
    >>> result = calculate_and_plot_capacity_difference(df, start_year=2010, end_year=2018, save_figure=True)
    >>> print(result)
                  Predicted_PV_capacity_additions_MW  PV_capacity_additions_MW  Capacity_Difference
    Country                                                                                         
    Country_A                                1234.56                    789.01              -445.55
    Country_B                                5678.90                   1234.56             -4444.34
    ...

    """
        
    # Convert 'TIME' to datetime format
    df['TIME'] = pd.to_datetime(df['TIME'])

    # Sort the DataFrame by 'Country' and 'TIME'
    df = df.sort_values(by=['Country', 'TIME'])

    # Create a new column for the year
    df['Year'] = df['TIME'].dt.year

    # Filter the DataFrame based on the chosen year range
    filtered_df = df[(df['Year'] >= start_year -1) & (df['Year'] <= end_year)]

    # Identify continuous time series for each country based on years only
    continuous_mask = filtered_df.groupby('Country')['Year'].diff() == 1

    # Select continuous time series data
    continuous_data = filtered_df[continuous_mask]

    # Check if the number of unique years is less than end_year - start_year
    country_years_count = continuous_data.groupby('Country')['Year'].nunique()
    countries_to_drop = country_years_count[country_years_count <= (end_year - start_year)].index
    continuous_data = continuous_data[~continuous_data['Country'].isin(countries_to_drop)]

    # Calculate the sum of 'Predicted_PV_capacity_additions_MW' and 'PV_capacity_additions_MW' for each country
    sum_by_country = continuous_data.groupby('Country')[['Predicted_PV_capacity_additions_MW', 'PV_capacity_additions_MW']].sum()
   
    # Calculate the difference between the sums
    sum_by_country['Capacity_Difference'] = sum_by_country['PV_capacity_additions_MW'] - sum_by_country['Predicted_PV_capacity_additions_MW'] 

    # Print country name and capacity difference for each country
    for country, diff in zip(sum_by_country.index, sum_by_country['Capacity_Difference']):
        print(f"Country: {country}, Capacity Difference: {diff / 1000:.1f} GW")
        # print(f"Country: {country}, Capacity Difference: {diff:.2f} MW")
    # # Print country name, capacity difference, and Year values for each country
    # for country, diff, years in zip(sum_by_country.index, sum_by_country['Capacity_Difference'], continuous_data.groupby('Country')['Year'].unique()):
    #     print(f"Country: {country}, Capacity Difference: {diff:.2f}, Continuous Years: {years}")
     # Plot the histogram of capacity differences per country
    
    # # Plotting Country_Error
    # plt.figure(figsize=(8, 20))
    # sum_by_country['Capacity_Difference'].sort_values().div(1000).plot(kind='barh', legend=None)
    # plt.xlabel('Solar PV Capacity Performance Rank (GW)')
    # plt.ylabel('')
    # # plt.xscale('symlog')
    
    plt.figure(figsize=(8, 20))
    sum_by_country['Capacity_Difference'].sort_values().plot(kind='barh', legend=None)
    plt.xlabel('SPVDI (MW)', fontweight='bold')
    plt.ylabel('')
    plt.xscale('symlog')
    plt.yticks(fontweight='bold')

    # Define a custom tick formatter to use commas for numbers with five or more digits
    def format_func(value, tick_number):
        if abs(value) >= 10000:  # Add commas for numbers with five or more digits
            return '{:,.0f}'.format(value)
        else:
            return '{:.0f}'.format(value)

    # Formatting x-axis ticks using the custom formatter
    plt.gca().xaxis.set_major_formatter(ScalarFormatter(useOffset=False, useMathText=True))
    plt.gca().xaxis.set_major_formatter(plt.FuncFormatter(format_func))

    if save_figure:
        plt.savefig('FIG8.svg', format='svg', bbox_inches="tight")

    plt.show()

#     plt.figure(figsize=(8, 20))
#     sum_by_country['Capacity_Difference'].sort_values().plot(kind='barh', legend=None)
#     plt.xlabel('SPVDI (MW)', fontweight='bold')
#     plt.ylabel('')
#     plt.xscale('symlog')
#     plt.yticks(fontweight='bold')
    
#     # Formatting x-axis ticks using ScalarFormatter
#     formatter = ScalarFormatter()
#     formatter.set_scientific(False)  # Disable scientific notation
#     plt.gca().xaxis.set_major_formatter(formatter)
    
#     if save_figure:
#         # plt.savefig('FIG8.eps', format='eps', dpi=1200, bbox_inches="tight")
#         plt.savefig('FIG8.svg', format='svg', bbox_inches="tight")
        
#     plt.show()

    return sum_by_country



def calculate_capacity_difference(df, start_year, end_year, country):
    """
    Calculate the sum of 'Predicted_PV_capacity_additions_MW' and 'PV_capacity_additions_MW' for a specified country
    within a specified continuous year range and then return the capacity difference.

    Parameters:
    - df (DataFrame): The input DataFrame containing columns 'Country', 'TIME',
                     'Predicted_PV_capacity_additions_MW', and 'PV_capacity_additions_MW'.
    - start_year (int): The start year of the desired continuous year range.
    - end_year (int): The end year of the desired continuous year range.
    - country (str): The name of the country for which the capacity difference is calculated.

    Returns:
    - float: The capacity difference for the specified country within the specified year range.

    Example:
    >>> result = calculate_capacity_difference(df, start_year=2010, end_year=2018, country='Country_A')
    >>> print(result)
    -445.55
    """
    
    # Convert 'TIME' to datetime format
    df['TIME'] = pd.to_datetime(df['TIME'])

    # Sort the DataFrame by 'Country' and 'TIME'
    df = df.sort_values(by=['Country', 'TIME'])

    # Create a new column for the year
    df['Year'] = df['TIME'].dt.year

    # Filter the DataFrame based on the chosen year range and country
    filtered_df = df[(df['Year'] >= start_year) & (df['Year'] <= end_year) & (df['Country'] == country)]

    # Calculate the sum of 'Predicted_PV_capacity_additions_MW' and 'PV_capacity_additions_MW' for the specified country
    sum_capacity = filtered_df[['Predicted_PV_capacity_additions_MW', 'PV_capacity_additions_MW']].sum()

    # Calculate the difference between the sums
    capacity_difference = sum_capacity['PV_capacity_additions_MW'] - sum_capacity['Predicted_PV_capacity_additions_MW']
    
    # Determine the unit based on the magnitude of the capacity difference
    unit = 'MW' if abs(capacity_difference) < 100 else 'GW'
    
    # Convert the capacity difference to the appropriate unit
    if unit == 'GW':
        capacity_difference /= 1000  # Convert to GW
    
    # Print result
    print(f"Capacity difference for {country} between {start_year} and {end_year}: {round(capacity_difference, decimals=1)} {unit}")

    return 


def mse_outlier_report(df, y_col, pred_col, k=3, id_cols=None, label="model"):
    """
    Summarize how much the largest squared errors drive MSE/RMSE.

    Parameters
    ----------
    df : DataFrame with y and predictions
    y_col, pred_col : column names for actual and predicted
    k : number of largest-squared-error rows to inspect (e.g., 3)
    id_cols : list of identifier columns to include in the outlier table (optional)
    label : name shown in the summary

    Returns
    -------
    summary : pd.Series with counts and metrics (all vs excluding top-k)
    topk    : pd.DataFrame with the top-k rows by squared error
    """
    d = df[[y_col, pred_col] + (id_cols or [])].copy().dropna()
    d["_resid"] = d[y_col] - d[pred_col]
    d["_abs"]   = d["_resid"].abs()
    d["_sq"]    = d["_resid"] ** 2

    n = len(d)
    if n == 0:
        raise ValueError("No rows after dropping NaNs.")

    # Overall metrics
    total_sq = d["_sq"].sum()
    rmse_all = np.sqrt(total_sq / n)
    mae_all  = d["_abs"].mean()

    # Top-k by squared error
    k = max(1, min(k, n))
    topk = d.nlargest(k, "_sq").copy()
    topk["mse_share"] = topk["_sq"] / total_sq
    topk = topk.reset_index().rename(columns={"index": "row_index"})

    # Metrics excluding the top-k
    mask_top = d.index.isin(topk["row_index"])
    n_wo = max(1, n - k)
    rmse_wo = np.sqrt(d.loc[~mask_top, "_sq"].sum() / n_wo)
    mae_wo  = d.loc[~mask_top, "_abs"].mean()

    # Shares
    share_topk = topk["_sq"].sum() / total_sq

    summary = pd.Series({
        "label": label,
        "n": n,
        "k": k,
        "k_pct": k / n,
        "MAE_all": mae_all,
        "RMSE_all": rmse_all,
        "MAE_wo_topk": mae_wo,
        "RMSE_wo_topk": rmse_wo,
        "RMSE_drop_pct": (1 - (rmse_wo / rmse_all)) if rmse_all > 0 else np.nan,
        "topk_MSE_share": share_topk
    }, name=label)

    # Neat columns for the top-k table
    show_cols = (["row_index"] + (id_cols or []) +
                 [y_col, pred_col, "_resid", "_abs", "_sq", "mse_share"])
    topk = topk[show_cols].rename(columns={
        "_resid": "residual",
        "_abs": "abs_residual",
        "_sq": "squared_error",
        "mse_share": "mse_share_frac"
    })

    return summary, topk
