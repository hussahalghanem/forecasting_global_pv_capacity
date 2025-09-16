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


# Pretty -> Raw mapping (optional convenience)
_PRETTY_TO_RAW = {
    "Year": "TIME",
    "Last year's PV cumulative capacity (MW)": "PV_cum_capacity MW last year",
    "Population": "total_population",
    "Agricultural land (km^2)": "agri_land_area",
    "Tertiary education": "tertiary",
    "electricity net consumption (billion kWh)": "electricity net consumption (billion kWh)",
    "Last year's PV cumulative capacity (MW)^2": "PV_cum_capacity MW last year^2",
    "Last year's PV cumulative capacity (MW) Population": "PV_cum_capacity MW last year total_population",
    "Last year's PV cumulative capacity (MW) Agricultural land (km^2)": "PV_cum_capacity MW last year agri_land_area",
    "Last year's PV cumulative capacity (MW) Tertiary education": "PV_cum_capacity MW last year tertiary",
    "Last year's PV cumulative capacity (MW) electricity net consumption (billion kWh)": "PV_cum_capacity MW last year electricity net consumption (billion kWh)",
    "Population^2": "total_population^2",
    "Population Agricultural land (km^2)": "total_population agri_land_area",
    "Population Tertiary education": "total_population tertiary",
    "Population electricity net consumption (billion kWh)": "total_population electricity net consumption (billion kWh)",
    "Agricultural land (km^2)^2": "agri_land_area^2",
    "Agricultural land (km^2) Tertiary education": "agri_land_area tertiary",
    "Agricultural land (km^2) electricity net consumption (billion kWh)": "agri_land_area electricity net consumption (billion kWh)",
    "Tertiary education^2": "tertiary^2",
    "Tertiary education electricity net consumption (billion kWh)": "tertiary electricity net consumption (billion kWh)",
    "electricity net consumption (billion kWh)^2": "electricity net consumption (billion kWh)^2",
    "PV added capacity (MW)": "PV_capacity_additions_MW",
    "set": "set",
}

_REQUIRED_RAW = [
    "PV_cum_capacity MW last year",
    "PV_cum_capacity MW last year agri_land_area",
    "PV_cum_capacity MW last year electricity net consumption (billion kWh)",
    "PV_cum_capacity MW last year tertiary",
    "PV_cum_capacity MW last year total_population",
    "PV_cum_capacity MW last year^2",
    "agri_land_area",
    "agri_land_area electricity net consumption (billion kWh)",
    "agri_land_area tertiary",
    "agri_land_area^2",
    "electricity net consumption (billion kWh)",
    "electricity net consumption (billion kWh)^2",
    "tertiary",
    "tertiary electricity net consumption (billion kWh)",
    "tertiary^2",
    "total_population",
    "total_population agri_land_area",
    "total_population electricity net consumption (billion kWh)",
    "total_population tertiary",
    "total_population^2",
]

def combined_1(
    df: pd.DataFrame,
    output_col: str = "Predicted PV_added_capacity_MW_1",
    allow_pretty_names: bool = True,
) -> pd.DataFrame:
    """
    Vectorised translation of your JMP score() block.
    Adds `output_col` to a copy of df and returns it.
    """
    # Work on a copy; optionally map pretty -> raw names
    x = df.copy()
    if allow_pretty_names:
        to_raw = {k: v for k, v in _PRETTY_TO_RAW.items() if k in x.columns}
        if to_raw:
            x.rename(columns=to_raw, inplace=True)

    # Check required columns
    missing = [c for c in _REQUIRED_RAW if c not in x.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Hidden unit (exactly as in JMP: tanh of linear combination; no 0.5 scaling)
    H1_1_1 = np.tanh(
        (-0.149723307734991
         - 0.0000000016267791023 * x["agri_land_area"]
         - 2.97917986099567e-11 * x["agri_land_area electricity net consumption (billion kWh)"]
         + 4.91688572043751e-17 * x["agri_land_area tertiary"]
         + 2.19093850952819e-15 * x["agri_land_area^2"]
         + 0.0000122863790378115 * x["electricity net consumption (billion kWh)"]
         + 0.0000000285604436666 * x["electricity net consumption (billion kWh)^2"]
         + 0.0000014532516503993 * x["PV_cum_capacity MW last year"]
         - 3.10475388912532e-14 * x["PV_cum_capacity MW last year agri_land_area"]
         + 0.0000000077973999643 * x["PV_cum_capacity MW last year electricity net consumption (billion kWh)"]
         - 5.77516289100254e-14 * x["PV_cum_capacity MW last year tertiary"]
         + 1.73641025010303e-14 * x["PV_cum_capacity MW last year total_population"]
         - 8.21874623787102e-11 * x["PV_cum_capacity MW last year^2"]
         + 1.3863690418125e-10 * x["tertiary"]
         - 3.7859080476717e-13 * x["tertiary electricity net consumption (billion kWh)"]
         - 7.46494328776225e-19 * x["tertiary^2"]
         - 1.18227498116321e-11 * x["total_population"]
         + 2.65258973491865e-18 * x["total_population agri_land_area"]
         + 9.22804426547603e-14 * x["total_population electricity net consumption (billion kWh)"]
         + 3.16900333819224e-19 * x["total_population tertiary"]
         - 5.78638739001013e-20 * x["total_population^2"])
    )

    # Output (exact)
    pred = 7627.07859729991 + 51393.3649270944 * H1_1_1

    result = df.copy()  # preserve original column names
    result[output_col] = pred.values if hasattr(pred, "values") else pred
    return result



def combined_2(
    df: pd.DataFrame,
    output_col: str = "Predicted_PV_capacity_additions_MW",
) -> pd.DataFrame:
    """
    Vectorised translation of JMP Neural score code.
    Adds `output_col` to a copy of df and returns it.
    """

    x = df.copy()

    # ----- Hidden nodes -----
    H1_1_1 = np.tanh(
        (-0.0277329600943675
         + 0.0000000202333019775 * x["agri_land_area"]
         + 2.50288628873922e-11 * x["agri_land_area electricity net consumption (billion kWh)"]
         - 6.7648357460026e-17 * x["agri_land_area tertiary"]
         - 8.01330314138964e-14 * x["agri_land_area^2"]
         - 0.00148095770124635 * x["electricity net consumption (billion kWh)"]
         + 0.0000000604424514776 * x["electricity net consumption (billion kWh)^2"]
         - 0.0000026291467991104 * x["PV_cum_capacity MW last year"]
         + 3.13047943924463e-11 * x["PV_cum_capacity MW last year agri_land_area"]
         - 0.0000000547327560913 * x["PV_cum_capacity MW last year electricity net consumption (billion kWh)"]
         - 2.4847262388232e-13 * x["PV_cum_capacity MW last year tertiary"]
         - 1.74764654358741e-13 * x["PV_cum_capacity MW last year total_population"]
         + 0.0000000030113593026 * x["PV_cum_capacity MW last year^2"]
         + 0.0000000015855566585 * x["tertiary"]
         - 8.55753167327012e-13 * x["tertiary electricity net consumption (billion kWh)"]
         - 8.43957448478814e-18 * x["tertiary^2"]
         + 0.0000000012292157288 * x["total_population"]
         + 1.62367136566524e-17 * x["total_population agri_land_area"]
         - 2.2696187850677e-13 * x["total_population electricity net consumption (billion kWh)"]
         + 1.15600631179379e-18 * x["total_population tertiary"]
         + 7.47156218533161e-19 * x["total_population^2"])
    )

    H1_2_1 = np.tanh(
        (0.783659846995777
         - 0.000000002453929219 * x["agri_land_area"]
         + 3.31172464614087e-11 * x["agri_land_area electricity net consumption (billion kWh)"]
         - 1.10355972749027e-16 * x["agri_land_area tertiary"]
         + 2.16582059997042e-14 * x["agri_land_area^2"]
         + 0.000438473519326178 * x["electricity net consumption (billion kWh)"]
         - 0.0000000893454949384 * x["electricity net consumption (billion kWh)^2"]
         - 0.0000074417316993088 * x["PV_cum_capacity MW last year"]
         - 9.19265971423631e-12 * x["PV_cum_capacity MW last year agri_land_area"]
         - 0.0000000241846675184 * x["PV_cum_capacity MW last year electricity net consumption (billion kWh)"]
         + 3.33039786512781e-13 * x["PV_cum_capacity MW last year tertiary"]
         - 5.87631877023974e-14 * x["PV_cum_capacity MW last year total_population"]
         - 1.07781162025802e-10 * x["PV_cum_capacity MW last year^2"]
         - 0.0000000005371846534 * x["tertiary"]
         + 6.03062524122288e-13 * x["tertiary electricity net consumption (billion kWh)"]
         + 3.82317940018489e-18 * x["tertiary^2"]
         - 0.0000000003773138167 * x["total_population"]
         - 2.64565363730451e-17 * x["total_population agri_land_area"]
         - 2.44714319813393e-13 * x["total_population electricity net consumption (billion kWh)"]
         - 1.02243374166653e-18 * x["total_population tertiary"]
         + 1.82221189950897e-19 * x["total_population^2"])
    )

    # ----- Output -----
    pred = (18775.2711534644
            - 4954.53467156501 * H1_1_1
            - 28871.3109606937 * H1_2_1)

    result = df.copy()
    result[output_col] = pred.values if hasattr(pred, "values") else pred
    return result


def combined_3(
    df: pd.DataFrame,
    output_col: str = "Predicted_PV_capacity_additions_MW",
) -> pd.DataFrame:
    """
    Vectorised translation of the provided JMP Neural score code.
    Requires the DataFrame to contain the raw JMP column names.
    Returns a copy of df with a new prediction column.
    """

    x = df.copy()

    # --- Hidden nodes (exactly as in JMP score code) ---
    H1_1_1 = np.tanh(
        (0.435570745394872
         + 0.0000000175936482607 * x["agri_land_area"]
         + 1.05684162710719e-11 * x["agri_land_area electricity net consumption (billion kWh)"]
         + 1.05873533708717e-16 * x["agri_land_area tertiary"]
         + 3.08655232974986e-15 * x["agri_land_area^2"]
         - 0.0000457510488549815 * x["electricity net consumption (billion kWh)"]
         - 0.0000000306019440186 * x["electricity net consumption (billion kWh)^2"]
         - 0.0000016265679688783 * x["PV_cum_capacity MW last year"]
         + 1.1444462527609e-12 * x["PV_cum_capacity MW last year agri_land_area"]
         - 0.0000000067914598354 * x["PV_cum_capacity MW last year electricity net consumption (billion kWh)"]
         + 8.70989522028008e-15 * x["PV_cum_capacity MW last year tertiary"]
         - 4.95073492219606e-15 * x["PV_cum_capacity MW last year total_population"]
         + 9.52028821664403e-11 * x["PV_cum_capacity MW last year^2"]
         + 2.05619365677339e-11 * x["tertiary"]
         - 2.86173630020399e-15 * x["tertiary electricity net consumption (billion kWh)"]
         + 2.42820406117281e-18 * x["tertiary^2"]
         + 2.5144036743797e-11 * x["total_population"]
         + 8.23419255488347e-18 * x["total_population agri_land_area"]
         - 4.19696288606482e-14 * x["total_population electricity net consumption (billion kWh)"]
         - 2.39413254854918e-20 * x["total_population tertiary"]
         + 2.50852251585783e-20 * x["total_population^2"])
    )

    H1_2_1 = np.tanh(
        (0.170083030079896
         - 0.0000000160137504586 * x["agri_land_area"]
         + 1.72849667644733e-11 * x["agri_land_area electricity net consumption (billion kWh)"]
         - 2.2732450461918e-17 * x["agri_land_area tertiary"]
         - 2.68713244366632e-15 * x["agri_land_area^2"]
         + 0.0000575344993673908 * x["electricity net consumption (billion kWh)"]
         + 0.0000000228276661452 * x["electricity net consumption (billion kWh)^2"]
         + 0.0000035329033077532 * x["PV_cum_capacity MW last year"]
         - 8.52801330270897e-13 * x["PV_cum_capacity MW last year agri_land_area"]
         - 0.0000000024479923325 * x["PV_cum_capacity MW last year electricity net consumption (billion kWh)"]
         - 9.43870828324781e-15 * x["PV_cum_capacity MW last year tertiary"]
         - 7.48168620577669e-15 * x["PV_cum_capacity MW last year total_population"]
         + 1.88171157848584e-10 * x["PV_cum_capacity MW last year^2"]
         - 2.85008317711526e-10 * x["tertiary"]
         + 8.25126000400156e-14 * x["tertiary electricity net consumption (billion kWh)"]
         - 5.90533514484157e-19 * x["tertiary^2"]
         - 3.97289286088881e-11 * x["total_population"]
         - 1.05043411702866e-17 * x["total_population agri_land_area"]
         + 3.23160618825916e-14 * x["total_population electricity net consumption (billion kWh)"]
         - 3.13153443979113e-19 * x["total_population tertiary"]
         - 3.4607946519658e-20 * x["total_population^2"])
    )

    H1_3_1 = np.tanh(
        (0.197743605453055
         - 0.0000000243041577707 * x["agri_land_area"]
         + 3.00871919417282e-12 * x["agri_land_area electricity net consumption (billion kWh)"]
         - 1.49833715945104e-16 * x["agri_land_area tertiary"]
         - 8.80866060474695e-15 * x["agri_land_area^2"]
         + 0.0000060597919520677 * x["electricity net consumption (billion kWh)"]
         + 0.0000000106647107017 * x["electricity net consumption (billion kWh)^2"]
         - 0.0000040644224595259 * x["PV_cum_capacity MW last year"]
         - 2.35927146623973e-12 * x["PV_cum_capacity MW last year agri_land_area"]
         - 0.0000000035304869965 * x["PV_cum_capacity MW last year electricity net consumption (billion kWh)"]
         - 3.23898535968848e-14 * x["PV_cum_capacity MW last year tertiary"]
         - 2.0588419255128e-14 * x["PV_cum_capacity MW last year total_population"]
         + 4.33045336716729e-11 * x["PV_cum_capacity MW last year^2"]
         - 2.94057424530408e-10 * x["tertiary"]
         - 8.55977301589554e-14 * x["tertiary electricity net consumption (billion kWh)"]
         - 1.92544232741748e-18 * x["tertiary^2"]
         + 4.81873387858756e-11 * x["total_population"]
         - 2.11397938957528e-17 * x["total_population agri_land_area"]
         - 2.71737949538577e-16 * x["total_population electricity net consumption (billion kWh)"]
         - 2.76324074955534e-19 * x["total_population tertiary"]
         + 4.47198209243412e-20 * x["total_population^2"])
    )

    # --- Output (linear combination of hidden nodes) ---
    pred = (15767.6357936682
            - 29731.5391106301 * H1_1_1
            - 10129.7160398027 * H1_2_1
            - 9568.88805597087 * H1_3_1)

    result = df.copy()
    result[output_col] = pred.values if hasattr(pred, "values") else pred
    return result



def combined_4(
    df: pd.DataFrame,
    output_col: str = "Predicted_PV_capacity_additions_MW",
) -> pd.DataFrame:
    """
    Vectorised translation of the provided JMP Neural score code.
    Requires the DataFrame to contain the raw JMP column names.
    Returns a copy of df with a new prediction column.
    """

    x = df.copy()

    # --- Hidden nodes (exactly as in JMP score code) ---
    H1_1_1 = np.tanh(
        (-0.1271301515211
         + 0.0000002028894870245 * x["agri_land_area"]
         + 3.47167548254013e-12 * x["agri_land_area electricity net consumption (billion kWh)"]
         + 1.56915641455202e-16 * x["agri_land_area tertiary"]
         + 9.40797412789081e-15 * x["agri_land_area^2"]
         - 0.0000037914599228108 * x["electricity net consumption (billion kWh)"]
         - 0.000000033358251418 * x["electricity net consumption (billion kWh)^2"]
         + 0.0000071204008673676 * x["PV_cum_capacity MW last year"]
         + 8.42963880294524e-12 * x["PV_cum_capacity MW last year agri_land_area"]
         - 0.0000000087902977874 * x["PV_cum_capacity MW last year electricity net consumption (billion kWh)"]
         + 3.23804152982171e-14 * x["PV_cum_capacity MW last year tertiary"]
         - 9.27907482410025e-15 * x["PV_cum_capacity MW last year total_population"]
         - 0.0000000004504898979 * x["PV_cum_capacity MW last year^2"]
         + 0.0000000014020456284 * x["tertiary"]
         - 4.15517926696169e-13 * x["tertiary electricity net consumption (billion kWh)"]
         + 4.1483555949908e-19 * x["tertiary^2"]
         - 6.51913073255552e-11 * x["total_population"]
         - 2.28914341397096e-17 * x["total_population agri_land_area"]
         - 8.61353532289166e-14 * x["total_population electricity net consumption (billion kWh)"]
         + 4.45970871832319e-19 * x["total_population tertiary"]
         + 9.78560938801697e-20 * x["total_population^2"])
    )

    H1_2_1 = np.tanh(
        (0.0777488963128846
         + 0.0000001340702872573 * x["agri_land_area"]
         - 1.03017192860729e-11 * x["agri_land_area electricity net consumption (billion kWh)"]
         - 2.89141067167885e-17 * x["agri_land_area tertiary"]
         + 3.26600638803938e-14 * x["agri_land_area^2"]
         - 0.0000775134396510343 * x["electricity net consumption (billion kWh)"]
         - 0.0000000065682376738 * x["electricity net consumption (billion kWh)^2"]
         - 0.0000096504871814312 * x["PV_cum_capacity MW last year"]
         - 2.26023067855739e-12 * x["PV_cum_capacity MW last year agri_land_area"]
         + 0.0000000055745318753 * x["PV_cum_capacity MW last year electricity net consumption (billion kWh)"]
         - 2.75278809425772e-14 * x["PV_cum_capacity MW last year tertiary"]
         + 4.80095197650068e-16 * x["PV_cum_capacity MW last year total_population"]
         + 6.86333123885445e-11 * x["PV_cum_capacity MW last year^2"]
         - 2.30584851279194e-10 * x["tertiary"]
         + 7.53351087476013e-14 * x["tertiary electricity net consumption (billion kWh)"]
         - 1.53798535279225e-18 * x["tertiary^2"]
         + 6.26639598521161e-11 * x["total_population"]
         + 3.4396788560155e-17 * x["total_population agri_land_area"]
         - 1.65164580096442e-14 * x["total_population electricity net consumption (billion kWh)"]
         - 6.11729415028616e-19 * x["total_population tertiary"]
         - 1.41230853360768e-19 * x["total_population^2"])
    )

    H1_3_1 = np.tanh(
        (-0.0831894852074346
         - 0.0000000249311372024 * x["agri_land_area"]
         + 9.52570611647922e-12 * x["agri_land_area electricity net consumption (billion kWh)"]
         + 1.2878247349842e-16 * x["agri_land_area tertiary"]
         + 3.12199477361039e-14 * x["agri_land_area^2"]
         - 0.000140048265274254 * x["electricity net consumption (billion kWh)"]
         + 0.0000000160288425266 * x["electricity net consumption (billion kWh)^2"]
         - 0.0000442286138518912 * x["PV_cum_capacity MW last year"]
         - 3.00248826706057e-12 * x["PV_cum_capacity MW last year agri_land_area"]
         + 0.0000000026666696616 * x["PV_cum_capacity MW last year electricity net consumption (billion kWh)"]
         + 2.25578762041403e-14 * x["PV_cum_capacity MW last year tertiary"]
         - 3.9873440063146e-14 * x["PV_cum_capacity MW last year total_population"]
         + 0.0000000006829343603 * x["PV_cum_capacity MW last year^2"]
         - 0.0000000008856132168 * x["tertiary"]
         + 1.16907337109066e-13 * x["tertiary electricity net consumption (billion kWh)"]
         + 2.31149364699994e-18 * x["tertiary^2"]
         + 1.18249309523886e-10 * x["total_population"]
         + 1.84043290111057e-17 * x["total_population agri_land_area"]
         - 3.12959617204626e-14 * x["total_population electricity net consumption (billion kWh)"]
         - 3.0181632708703e-19 * x["total_population tertiary"]
         - 3.22262515920509e-19 * x["total_population^2"])
    )

    H1_4_1 = np.tanh(
        (-0.0785006764238505
         - 0.0000000710548677339 * x["agri_land_area"]
         + 9.02223133089155e-12 * x["agri_land_area electricity net consumption (billion kWh)"]
         - 1.55372817687931e-16 * x["agri_land_area tertiary"]
         - 2.80750101774726e-14 * x["agri_land_area^2"]
         + 0.0000803137716337023 * x["electricity net consumption (billion kWh)"]
         + 0.0000000450865261587 * x["electricity net consumption (billion kWh)^2"]
         + 0.0000270980397060991 * x["PV_cum_capacity MW last year"]
         + 1.10469505571442e-13 * x["PV_cum_capacity MW last year agri_land_area"]
         - 0.0000000023340087016 * x["PV_cum_capacity MW last year electricity net consumption (billion kWh)"]
         - 3.17131676805935e-14 * x["PV_cum_capacity MW last year tertiary"]
         - 4.53637331747045e-14 * x["PV_cum_capacity MW last year total_population"]
         + 2.20552140014859e-10 * x["PV_cum_capacity MW last year^2"]
         - 0.0000000007896579833 * x["tertiary"]
         - 2.18723071853455e-13 * x["tertiary electricity net consumption (billion kWh)"]
         - 4.55895649952598e-18 * x["tertiary^2"]
         - 9.74842367349134e-12 * x["total_population"]
         - 8.02795903335533e-19 * x["total_population agri_land_area"]
         - 2.95828562047404e-14 * x["total_population electricity net consumption (billion kWh)"]
         - 3.73085658087575e-19 * x["total_population tertiary"]
         + 2.30012921595727e-19 * x["total_population^2"])
    )

    # --- Output (linear combination of hidden nodes) ---
    pred = (-9684.45039013123
            - 27756.3951698069 * H1_1_1
            + 22563.0583153419 * H1_2_1
            - 29520.9006620882 * H1_3_1
            - 25082.067313012 * H1_4_1)

    result = df.copy()
    result[output_col] = pred.values if hasattr(pred, "values") else pred
    return result


def combined_5(
    df: pd.DataFrame,
    output_col: str = "Predicted_PV_capacity_additions_MW",
) -> pd.DataFrame:
    """
    Vectorised translation of the provided JMP Neural score code (combined_5).
    Expects the raw JMP column names to be present in `df`.
    Returns a copy of df with a new prediction column.
    """

    x = df.copy()

    # --- Hidden nodes (exactly as in JMP score code) ---
    H1_1_1 = np.tanh(
        (-0.184957985168206
         + 0.0000001277312280172 * x["agri_land_area"]
         - 2.91891132423544e-11 * x["agri_land_area electricity net consumption (billion kWh)"]
         - 2.15363112548703e-16 * x["agri_land_area tertiary"]
         + 3.52356661559255e-15 * x["agri_land_area^2"]
         + 0.000108382524817636 * x["electricity net consumption (billion kWh)"]
         - 0.0000000568033459525 * x["electricity net consumption (billion kWh)^2"]
         - 0.0000066204432336431 * x["PV_cum_capacity MW last year"]
         + 6.47704814542919e-13 * x["PV_cum_capacity MW last year agri_land_area"]
         + 0.0000000162809171893 * x["PV_cum_capacity MW last year electricity net consumption (billion kWh)"]
         - 6.35105440900326e-14 * x["PV_cum_capacity MW last year tertiary"]
         + 7.81369757773496e-15 * x["PV_cum_capacity MW last year total_population"]
         + 1.32697639716221e-10 * x["PV_cum_capacity MW last year^2"]
         + 6.36080282056837e-11 * x["tertiary"]
         + 5.12315741326083e-13 * x["tertiary electricity net consumption (billion kWh)"]
         - 4.24331596409656e-18 * x["tertiary^2"]
         + 1.78996187718819e-10 * x["total_population"]
         + 3.36099575296662e-18 * x["total_population agri_land_area"]
         + 1.03380868729545e-13 * x["total_population electricity net consumption (billion kWh)"]
         - 7.97723927459633e-19 * x["total_population tertiary"]
         + 9.1828425952309e-21 * x["total_population^2"])
    )

    H1_2_1 = np.tanh(
        (-0.0975046886647035
         - 0.0000001263712817154 * x["agri_land_area"]
         - 3.69455807466318e-11 * x["agri_land_area electricity net consumption (billion kWh)"]
         + 2.99330386970652e-16 * x["agri_land_area tertiary"]
         - 2.52159788544705e-14 * x["agri_land_area^2"]
         - 0.000108490276887711 * x["electricity net consumption (billion kWh)"]
         - 0.0000000690414255629 * x["electricity net consumption (billion kWh)^2"]
         - 0.0000131420404224276 * x["PV_cum_capacity MW last year"]
         - 1.15298526019426e-11 * x["PV_cum_capacity MW last year agri_land_area"]
         + 8.98754816263269e-11 * x["PV_cum_capacity MW last year electricity net consumption (billion kWh)"]
         + 1.4055015806118e-14 * x["PV_cum_capacity MW last year tertiary"]
         + 9.14208706443117e-14 * x["PV_cum_capacity MW last year total_population"]
         - 0.0000000012764937225 * x["PV_cum_capacity MW last year^2"]
         + 0.0000000015230813279 * x["tertiary"]
         + 1.12187963677313e-12 * x["tertiary electricity net consumption (billion kWh)"]
         + 9.87991199009354e-18 * x["tertiary^2"]
         + 3.00628661929854e-10 * x["total_population"]
         + 5.9243148885433e-17 * x["total_population agri_land_area"]
         - 1.20798990749759e-14 * x["total_population electricity net consumption (billion kWh)"]
         + 1.22583944742098e-20 * x["total_population tertiary"]
         - 1.39110426799695e-20 * x["total_population^2"])
    )

    H1_3_1 = np.tanh(
        (0.0754451627666345
         + 0.0000000320438787376 * x["agri_land_area"]
         - 2.99370040795523e-11 * x["agri_land_area electricity net consumption (billion kWh)"]
         + 4.84564702053983e-16 * x["agri_land_area tertiary"]
         - 7.9614749032268e-15 * x["agri_land_area^2"]
         - 0.0000357468137454845 * x["electricity net consumption (billion kWh)"]
         - 0.0000000409512222828 * x["electricity net consumption (billion kWh)^2"]
         - 0.0000099095713538853 * x["PV_cum_capacity MW last year"]
         + 3.83950118961665e-12 * x["PV_cum_capacity MW last year agri_land_area"]
         - 0.0000000044553276544 * x["PV_cum_capacity MW last year electricity net consumption (billion kWh)"]
         + 3.52642999837842e-14 * x["PV_cum_capacity MW last year tertiary"]
         - 4.86854539869192e-14 * x["PV_cum_capacity MW last year total_population"]
         - 2.3358592971435e-10 * x["PV_cum_capacity MW last year^2"]
         + 0.0000000029423458407 * x["tertiary"]
         - 4.25467447813424e-13 * x["tertiary electricity net consumption (billion kWh)"]
         + 8.12940415510066e-18 * x["tertiary^2"]
         + 1.19130077324841e-10 * x["total_population"]
         - 5.05745856228361e-18 * x["total_population agri_land_area"]
         - 2.35154927861272e-13 * x["total_population electricity net consumption (billion kWh)"]
         + 1.77430977221387e-18 * x["total_population tertiary"]
         - 7.72225193467383e-20 * x["total_population^2"])
    )

    H1_4_1 = np.tanh(
        (0.0965395445051204
         - 0.0000000482760176609 * x["agri_land_area"]
         - 4.48719212912318e-12 * x["agri_land_area electricity net consumption (billion kWh)"]
         - 1.41045728545092e-16 * x["agri_land_area tertiary"]
         - 1.2768263544574e-14 * x["agri_land_area^2"]
         - 0.0000452413506966081 * x["electricity net consumption (billion kWh)"]
         + 0.0000000063330760071 * x["electricity net consumption (billion kWh)^2"]
         - 0.0000014463459023808 * x["PV_cum_capacity MW last year"]
         - 3.4819703839802e-13 * x["PV_cum_capacity MW last year agri_land_area"]
         - 0.0000000014126247345 * x["PV_cum_capacity MW last year electricity net consumption (billion kWh)"]
         - 4.84534376814963e-15 * x["PV_cum_capacity MW last year tertiary"]
         - 1.20159994563282e-14 * x["PV_cum_capacity MW last year total_population"]
         + 2.38667275816545e-10 * x["PV_cum_capacity MW last year^2"]
         - 0.0000000006169532608 * x["tertiary"]
         - 2.07119806783669e-13 * x["tertiary electricity net consumption (billion kWh)"]
         - 2.05583865381543e-18 * x["tertiary^2"]
         - 1.7529120752504e-10 * x["total_population"]
         - 4.9495419848449e-17 * x["total_population agri_land_area"]
         - 4.60637039760007e-14 * x["total_population electricity net consumption (billion kWh)"]
         - 4.5447845792003e-19 * x["total_population tertiary"]
         - 1.38678442416977e-19 * x["total_population^2"])
    )

    H1_5_1 = np.tanh(
        (-0.0154576353477691
         + 0.0000000476710161589 * x["agri_land_area"]
         + 5.01627669457791e-11 * x["agri_land_area electricity net consumption (billion kWh)"]
         - 2.35777269364092e-16 * x["agri_land_area tertiary"]
         - 1.88406085111901e-14 * x["agri_land_area^2"]
         + 0.0000273318322217484 * x["electricity net consumption (billion kWh)"]
         + 0.000000092464968207 * x["electricity net consumption (billion kWh)^2"]
         - 0.000045664448008802 * x["PV_cum_capacity MW last year"]
         - 3.13496188887089e-13 * x["PV_cum_capacity MW last year agri_land_area"]
         - 0.0000000010798531951 * x["PV_cum_capacity MW last year electricity net consumption (billion kWh)"]
         - 4.16223529252842e-14 * x["PV_cum_capacity MW last year tertiary"]
         - 1.11159623501826e-13 * x["PV_cum_capacity MW last year total_population"]
         + 0.0000000014331996433 * x["PV_cum_capacity MW last year^2"]
         - 0.000000001380923093 * x["tertiary"]
         - 7.19606233424126e-13 * x["tertiary electricity net consumption (billion kWh)"]
         - 7.8998435158565e-18 * x["tertiary^2"]
         + 0.0000000006430968549 * x["total_population"]
         - 2.76256974765656e-17 * x["total_population agri_land_area"]
         + 8.92787446407032e-14 * x["total_population electricity net consumption (billion kWh)"]
         + 9.82978761745208e-20 * x["total_population tertiary"]
         + 4.78343149970403e-19 * x["total_population^2"])
    )

    # --- Output (linear combination of hidden nodes) ---
    pred = (4884.48038561411
            + 16040.7702407435 * H1_1_1
            + 11286.8211436421 * H1_2_1
            - 10986.4000379091 * H1_3_1
            - 1471.40256205549 * H1_4_1
            - 7163.22205407617 * H1_5_1)

    result = df.copy()
    result[output_col] = pred.values if hasattr(pred, "values") else pred
    return result



def combined_5_1(
    df: pd.DataFrame,
    output_col: str = "Predicted_PV_capacity_additions_MW",
) -> pd.DataFrame:
    """
    Vectorised translation of the provided JMP Neural score code (combined_5_1).
    Expects the DataFrame to contain the raw JMP column names.
    Returns a copy of df with a new prediction column.
    """

    x = df.copy()

    # --- Hidden layer 2 ---
    H2_1_1 = np.tanh(
        (0.636400097214222
         + 0.0000006321895454537 * x["agri_land_area"]
         - 1.02170753301212e-10 * x["agri_land_area electricity net consumption (billion kWh)"]
         + 4.95553229649901e-16 * x["agri_land_area tertiary"]
         - 1.81248918043729e-13 * x["agri_land_area^2"]
         - 0.000204980565644441 * x["electricity net consumption (billion kWh)"]
         - 0.0000002934051172256 * x["electricity net consumption (billion kWh)^2"]
         - 0.0000005779165818583 * x["PV_cum_capacity MW last year"]
         + 5.58457519147818e-12 * x["PV_cum_capacity MW last year agri_land_area"]
         + 0.0000000099887840781 * x["PV_cum_capacity MW last year electricity net consumption (billion kWh)"]
         - 1.47056486449773e-14 * x["PV_cum_capacity MW last year tertiary"]
         - 1.74437497431234e-13 * x["PV_cum_capacity MW last year total_population"]
         + 2.95236467611011e-10 * x["PV_cum_capacity MW last year^2"]
         - 0.0000000115747891329 * x["tertiary"]
         + 5.10829966850425e-12 * x["tertiary electricity net consumption (billion kWh)"]
         - 2.30360170467738e-18 * x["tertiary^2"]
         + 0.0000000018689321284 * x["total_population"]
         + 4.70946399460062e-16 * x["total_population agri_land_area"]
         - 4.02508034791071e-13 * x["total_population electricity net consumption (billion kWh)"]
         + 9.9061275195212e-19 * x["total_population tertiary"]
         + 9.48876852372533e-19 * x["total_population^2"])
    )

    # --- Hidden layer 1 ---
    H1_1_1 = np.tanh((-0.333337221397319 + -0.204338148448839 * H2_1_1))
    H1_2_1 = np.tanh((-0.941517427688381 + 0.0737305583125338 * H2_1_1))
    H1_3_1 = np.tanh((0.0839933033982035 + 0.728496638071841 * H2_1_1))
    H1_4_1 = np.tanh((-0.160706807913932 + 0.232994004127797 * H2_1_1))
    H1_5_1 = np.tanh((-0.502503861840357 + 0.37940861904773 * H2_1_1))

    # --- Output (linear combination of hidden nodes) ---
    pred = (-81548723.0024041
            + 40642404.0739064 * H1_1_1
            - 134517021.723526 * H1_2_1
            - 1304250.97492598 * H1_3_1
            + 81587822.481154 * H1_4_1
            - 18825431.8471405 * H1_5_1)

    result = df.copy()
    result[output_col] = pred.values if hasattr(pred, "values") else pred
    return result



def combined_5_2(
    df: pd.DataFrame,
    output_col: str = "Predicted_PV_capacity_additions_MW",
) -> pd.DataFrame:
    """
    Vectorised translation of the provided JMP Neural score code (combined_5_2).
    Expects the DataFrame to contain the raw JMP column names.
    Returns a copy of df with a new prediction column.
    """

    x = df.copy()

    # --- Hidden layer 2 ---
    H2_1_1 = np.tanh(
        (-0.586787488628938
         - 0.0000000661316078342 * x["agri_land_area"]
         - 1.79611316050645e-11 * x["agri_land_area electricity net consumption (billion kWh)"]
         - 1.77330741168982e-15 * x["agri_land_area tertiary"]
         - 1.09889835359348e-14 * x["agri_land_area^2"]
         + 0.000177673050209109 * x["electricity net consumption (billion kWh)"]
         - 0.0000000212810233525 * x["electricity net consumption (billion kWh)^2"]
         + 0.0000127473527532875 * x["PV_cum_capacity MW last year"]
         - 4.31887711690603e-12 * x["PV_cum_capacity MW last year agri_land_area"]
         + 0.0000000223027169601 * x["PV_cum_capacity MW last year electricity net consumption (billion kWh)"]
         + 5.79098785999299e-15 * x["PV_cum_capacity MW last year tertiary"]
         + 1.11378379428655e-15 * x["PV_cum_capacity MW last year total_population"]
         - 0.0000000010551156316 * x["PV_cum_capacity MW last year^2"]
         - 6.5022701671685e-11 * x["tertiary"]
         - 5.9588864923578e-13 * x["tertiary electricity net consumption (billion kWh)"]
         + 1.24217112399953e-18 * x["tertiary^2"]
         + 2.44366215584349e-10 * x["total_population"]
         + 1.04869534100376e-17 * x["total_population agri_land_area"]
         + 7.82416128198211e-13 * x["total_population electricity net consumption (billion kWh)"]
         - 6.43178703783793e-19 * x["total_population tertiary"]
         + 1.04011623624223e-19 * x["total_population^2"])
    )

    H2_2_1 = np.tanh(
        (-0.491315731109668
         + 0.0000001237056137537 * x["agri_land_area"]
         - 2.59425061505021e-11 * x["agri_land_area electricity net consumption (billion kWh)"]
         + 1.01787616926339e-15 * x["agri_land_area tertiary"]
         + 1.01615193701229e-14 * x["agri_land_area^2"]
         - 0.000221076693042239 * x["electricity net consumption (billion kWh)"]
         - 0.0000000804815221468 * x["electricity net consumption (billion kWh)^2"]
         - 0.0000097218526402788 * x["PV_cum_capacity MW last year"]
         + 1.92596920950605e-12 * x["PV_cum_capacity MW last year agri_land_area"]
         + 0.000000013581763649 * x["PV_cum_capacity MW last year electricity net consumption (billion kWh)"]
         + 1.25850666377495e-15 * x["PV_cum_capacity MW last year tertiary"]
         - 2.75852080970125e-14 * x["PV_cum_capacity MW last year total_population"]
         + 0.0000000006632529638 * x["PV_cum_capacity MW last year^2"]
         + 0.0000000006878482953 * x["tertiary"]
         + 6.54927614947414e-13 * x["tertiary electricity net consumption (billion kWh)"]
         + 1.04974165329838e-17 * x["tertiary^2"]
         - 0.0000000004233078558 * x["total_population"]
         + 1.23516964194479e-16 * x["total_population agri_land_area"]
         - 1.75168568181912e-13 * x["total_population electricity net consumption (billion kWh)"]
         - 1.18474331632582e-18 * x["total_population tertiary"]
         - 6.2715457850402e-19 * x["total_population^2"])
    )

    # --- Hidden layer 1 ---
    H1_1_1 = np.tanh((-0.441319775526698 + 0.159564193337391 * H2_1_1 + 0.0307718459089173 * H2_2_1))
    H1_2_1 = np.tanh((0.490169790348498 - 0.17970957505881 * H2_1_1 - 0.154084369382429 * H2_2_1))
    H1_3_1 = np.tanh((0.450037416856011 - 0.222434768283301 * H2_1_1 - 0.112125214988923 * H2_2_1))
    H1_4_1 = np.tanh((-1.00474324899403 + 0.629337546913512 * H2_1_1 + 0.356561668625615 * H2_2_1))
    H1_5_1 = np.tanh((-0.655631280369793 + 0.40027268843961 * H2_1_1 + 0.193982794483978 * H2_2_1))

    # --- Output (linear combination of hidden nodes) ---
    pred = (109840.359513699
            + 52610.6851428419 * H1_1_1
            - 59112.295509221 * H1_2_1
            + 144231.042033653 * H1_3_1
            + 55736.5890902143 * H1_4_1
            + 106248.457587054 * H1_5_1)

    result = df.copy()
    result[output_col] = pred.values if hasattr(pred, "values") else pred
    return result



def combined_5_3(
    df: pd.DataFrame,
    output_col: str = "Predicted_PV_capacity_additions_MW",
) -> pd.DataFrame:
    """
    Vectorised translation of the provided JMP Neural score code (combined_5_3).
    Expects the DataFrame to contain the raw JMP column names.
    Returns a copy of df with a new prediction column.
    """
    x = df.copy()

    # --- Hidden layer 2 (from inputs) ---
    H2_1_1 = np.tanh(
        (0.0567082427381685
         - 0.0000000721158725059 * x["agri_land_area"]
         - 9.35206762171337e-11 * x["agri_land_area electricity net consumption (billion kWh)"]
         - 1.97379913541934e-15 * x["agri_land_area tertiary"]
         - 2.92627962143683e-13 * x["agri_land_area^2"]
         - 0.000543862499786704 * x["electricity net consumption (billion kWh)"]
         + 0.000000618007233037 * x["electricity net consumption (billion kWh)^2"]
         - 0.000713837320386626 * x["PV_cum_capacity MW last year"]
         + 3.96953294448913e-11 * x["PV_cum_capacity MW last year agri_land_area"]
         + 0.0000000154478393598 * x["PV_cum_capacity MW last year electricity net consumption (billion kWh)"]
         + 4.84851953863432e-13 * x["PV_cum_capacity MW last year tertiary"]
         + 1.58569779620176e-13 * x["PV_cum_capacity MW last year total_population"]
         - 0.000000001606563079 * x["PV_cum_capacity MW last year^2"]
         - 0.0000000017440780971 * x["tertiary"]
         + 1.50529967251156e-12 * x["tertiary electricity net consumption (billion kWh)"]
         - 1.11397292761922e-17 * x["tertiary^2"]
         - 0.0000000009793541059 * x["total_population"]
         - 2.98473614764022e-17 * x["total_population agri_land_area"]
         - 1.59780262289234e-13 * x["total_population electricity net consumption (billion kWh)"]
         + 1.93176388548351e-18 * x["total_population tertiary"]
         + 4.22004757113938e-19 * x["total_population^2"])
    )

    H2_2_1 = np.tanh(
        (-1.18681312978648
         - 0.0000006445206202344 * x["agri_land_area"]
         + 4.13629562435638e-11 * x["agri_land_area electricity net consumption (billion kWh)"]
         - 2.35590816065687e-16 * x["agri_land_area tertiary"]
         - 2.1558093767281e-14 * x["agri_land_area^2"]
         + 0.000418610330406867 * x["electricity net consumption (billion kWh)"]
         + 0.0000004388517349745 * x["electricity net consumption (billion kWh)^2"]
         - 0.000128199801518209 * x["PV_cum_capacity MW last year"]
         + 8.44611658896353e-12 * x["PV_cum_capacity MW last year agri_land_area"]
         + 0.0000000200172661217 * x["PV_cum_capacity MW last year electricity net consumption (billion kWh)"]
         + 3.19568415587608e-13 * x["PV_cum_capacity MW last year tertiary"]
         + 2.05044651751402e-13 * x["PV_cum_capacity MW last year total_population"]
         + 0.0000000020314174525 * x["PV_cum_capacity MW last year^2"]
         + 0.0000000047469345388 * x["tertiary"]
         + 1.10900545728181e-12 * x["tertiary electricity net consumption (billion kWh)"]
         - 1.44027064775037e-17 * x["tertiary^2"]
         - 0.0000000015414645622 * x["total_population"]
         + 3.64260073080321e-16 * x["total_population agri_land_area"]
         - 1.35245321604274e-12 * x["total_population electricity net consumption (billion kWh)"]
         - 1.65205472877006e-19 * x["total_population tertiary"]
         - 4.5623164502277e-19 * x["total_population^2"])
    )

    H2_3_1 = np.tanh(
        (1.01688634302429
         - 0.0000014312696569178 * x["agri_land_area"]
         - 7.96026824819112e-11 * x["agri_land_area electricity net consumption (billion kWh)"]
         - 1.30805972342752e-15 * x["agri_land_area tertiary"]
         - 5.11072171510655e-14 * x["agri_land_area^2"]
         + 0.000787050028417914 * x["electricity net consumption (billion kWh)"]
         - 0.0000000996116838671 * x["electricity net consumption (billion kWh)^2"]
         + 0.0000415383474908457 * x["PV_cum_capacity MW last year"]
         - 2.74357733662688e-12 * x["PV_cum_capacity MW last year agri_land_area"]
         - 0.0000000342726358746 * x["PV_cum_capacity MW last year electricity net consumption (billion kWh)"]
         + 3.5076239296469e-14 * x["PV_cum_capacity MW last year tertiary"]
         - 4.79115502646738e-14 * x["PV_cum_capacity MW last year total_population"]
         + 0.0000000033437170251 * x["PV_cum_capacity MW last year^2"]
         + 0.0000000051446800097 * x["tertiary"]
         + 4.0347931304102e-12 * x["tertiary electricity net consumption (billion kWh)"]
         + 1.28179875317023e-17 * x["tertiary^2"]
         - 0.0000000045445758398 * x["total_population"]
         - 4.07287355124523e-16 * x["total_population agri_land_area"]
         - 1.2631721372135e-12 * x["total_population electricity net consumption (billion kWh)"]
         - 1.19307409444899e-17 * x["total_population tertiary"]
         - 2.765770619345e-18 * x["total_population^2"])
    )

    # --- Hidden layer 1 (from H2_*) ---
    H1_1_1 = np.tanh((0.799603692136313 - 2.36018926174455 * H2_1_1 - 1.43519063358733 * H2_2_1 + 0.742564879424809 * H2_3_1))
    H1_2_1 = np.tanh((0.921328002530556 + 0.721959675012379 * H2_1_1 + 0.666500909708605 * H2_2_1 - 0.0717134832586247 * H2_3_1))
    H1_3_1 = np.tanh((1.89332116378967 - 0.176527132627871 * H2_1_1 + 0.376003946775513 * H2_2_1 + 0.174911374099335 * H2_3_1))
    H1_4_1 = np.tanh((0.572466806691927 - 0.0727659474935002 * H2_1_1 + 0.624336493391937 * H2_2_1 + 0.015781955644296 * H2_3_1))
    H1_5_1 = np.tanh((-0.121337667083853 + 1.36609302436447 * H2_1_1 + 0.818617922219474 * H2_2_1 - 0.721212098542506 * H2_3_1))

    # --- Output ---
    pred = (35742.3722494837
            - 24041.8582335398 * H1_1_1
            - 1215.29229722332 * H1_2_1
            - 14609.422057407 * H1_3_1
            + 9956.28605293544 * H1_4_1
            - 1671.47196746189 * H1_5_1)

    result = df.copy()
    result[output_col] = pred.values if hasattr(pred, "values") else pred
    return result



def combined_5_4(
    df: pd.DataFrame,
    output_col: str = "Predicted_PV_capacity_additions_MW",
) -> pd.DataFrame:
    """
    Vectorised translation of the provided JMP Neural score code (combined_5_4).
    Expects the DataFrame to contain the raw JMP column names.
    Returns a copy of df with a new prediction column.
    """
    x = df.copy()

    # --- Hidden layer 2 (from inputs) ---
    H2_1_1 = np.tanh(
        (-0.121420494359133
         - 0.000000016937614218 * x["agri_land_area"]
         - 2.20500558771438e-11 * x["agri_land_area electricity net consumption (billion kWh)"]
         + 1.84957800334565e-16 * x["agri_land_area tertiary"]
         + 2.39870676760466e-14 * x["agri_land_area^2"]
         - 0.000219626738357369 * x["electricity net consumption (billion kWh)"]
         - 0.0000001020862819976 * x["electricity net consumption (billion kWh)^2"]
         + 0.0000104391357163517 * x["PV_cum_capacity MW last year"]
         - 4.7092129005044e-12 * x["PV_cum_capacity MW last year agri_land_area"]
         - 0.0000000035833807996 * x["PV_cum_capacity MW last year electricity net consumption (billion kWh)"]
         - 4.08310224384103e-14 * x["PV_cum_capacity MW last year tertiary"]
         - 3.55829161023178e-14 * x["PV_cum_capacity MW last year total_population"]
         + 3.11335484639542e-10 * x["PV_cum_capacity MW last year^2"]
         - 2.87162235062439e-10 * x["tertiary"]
         - 6.1138529617657e-13 * x["tertiary electricity net consumption (billion kWh)"]
         - 3.00577345275642e-18 * x["tertiary^2"]
         + 0.0000000004180574281 * x["total_population"]
         + 2.36992583974714e-16 * x["total_population agri_land_area"]
         - 1.53051884288134e-13 * x["total_population electricity net consumption (billion kWh)"]
         - 3.32064882591859e-19 * x["total_population tertiary"]
         + 3.12561016032393e-19 * x["total_population^2"])
    )

    H2_2_1 = np.tanh(
        (-0.134843329897543
         + 0.0000000664577349003 * x["agri_land_area"]
         - 1.128653026033e-11 * x["agri_land_area electricity net consumption (billion kWh)"]
         + 1.30778452282693e-17 * x["agri_land_area tertiary"]
         - 4.71253157234668e-16 * x["agri_land_area^2"]
         + 0.0000127446957595741 * x["electricity net consumption (billion kWh)"]
         + 0.0000000059080608032 * x["electricity net consumption (billion kWh)^2"]
         - 0.0000118085645605742 * x["PV_cum_capacity MW last year"]
         - 1.02051894836591e-12 * x["PV_cum_capacity MW last year agri_land_area"]
         + 0.0000000024197773329 * x["PV_cum_capacity MW last year electricity net consumption (billion kWh)"]
         + 1.70772752015681e-14 * x["PV_cum_capacity MW last year tertiary"]
         + 8.41079143890694e-15 * x["PV_cum_capacity MW last year total_population"]
         - 0.0000000005637849261 * x["PV_cum_capacity MW last year^2"]
         + 0.0000000026177215886 * x["tertiary"]
         + 1.42582954669682e-13 * x["tertiary electricity net consumption (billion kWh)"]
         + 1.14937859485783e-18 * x["tertiary^2"]
         + 0.0000000004409864104 * x["total_population"]
         - 2.57741194157222e-17 * x["total_population agri_land_area"]
         + 2.20925904467411e-15 * x["total_population electricity net consumption (billion kWh)"]
         + 5.47297047295867e-19 * x["total_population tertiary"]
         + 1.14817912230308e-19 * x["total_population^2"])
    )

    H2_3_1 = np.tanh(
        (-0.608077836676492
         - 0.0000001294905400384 * x["agri_land_area"]
         + 1.65158400503344e-11 * x["agri_land_area electricity net consumption (billion kWh)"]
         - 2.84396226938293e-16 * x["agri_land_area tertiary"]
         - 2.66595211763625e-14 * x["agri_land_area^2"]
         + 0.0000587000606888836 * x["electricity net consumption (billion kWh)"]
         + 0.0000001178904144909 * x["electricity net consumption (billion kWh)^2"]
         + 0.0000159331516184074 * x["PV_cum_capacity MW last year"]
         - 4.66932199644305e-12 * x["PV_cum_capacity MW last year agri_land_area"]
         + 0.0000000071796802286 * x["PV_cum_capacity MW last year electricity net consumption (billion kWh)"]
         - 2.32056634674063e-15 * x["PV_cum_capacity MW last year tertiary"]
         + 2.00000125164218e-14 * x["PV_cum_capacity MW last year total_population"]
         + 2.91527649449653e-11 * x["PV_cum_capacity MW last year^2"]
         - 0.000000000565849994 * x["tertiary"]
         + 3.33162111018116e-13 * x["tertiary electricity net consumption (billion kWh)"]
         - 5.67056892006234e-18 * x["tertiary^2"]
         - 2.05256383305684e-10 * x["total_population"]
         - 6.52419315419343e-17 * x["total_population agri_land_area"]
         + 1.58543091032696e-13 * x["total_population electricity net consumption (billion kWh)"]
         - 9.7258382184804e-19 * x["total_population tertiary"]
         - 1.45930999607881e-19 * x["total_population^2"])
    )

    H2_4_1 = np.tanh(
        (0.255548733389349
         - 0.0000001364078977843 * x["agri_land_area"]
         + 6.39814701329611e-11 * x["agri_land_area electricity net consumption (billion kWh)"]
         + 1.71200760621709e-16 * x["agri_land_area tertiary"]
         - 4.27984138152504e-14 * x["agri_land_area^2"]
         + 0.000285800005568424 * x["electricity net consumption (billion kWh)"]
         + 0.0000000594701888495 * x["electricity net consumption (billion kWh)^2"]
         - 0.0000043283359427644 * x["PV_cum_capacity MW last year"]
         - 1.65632649406878e-12 * x["PV_cum_capacity MW last year agri_land_area"]
         - 0.0000000065348168816 * x["PV_cum_capacity MW last year electricity net consumption (billion kWh)"]
         - 6.84725538222781e-14 * x["PV_cum_capacity MW last year tertiary"]
         - 5.90676743681988e-14 * x["PV_cum_capacity MW last year total_population"]
         + 0.0000000008874828372 * x["PV_cum_capacity MW last year^2"]
         - 1.0118558244002e-10 * x["tertiary"]
         + 2.0076158925143e-13 * x["tertiary electricity net consumption (billion kWh)"]
         + 2.20122592638977e-18 * x["tertiary^2"]
         - 0.000000000318490195 * x["total_population"]
         - 8.5547775245172e-17 * x["total_population agri_land_area"]
         + 9.12919882063981e-14 * x["total_population electricity net consumption (billion kWh)"]
         - 4.8129000350606e-20 * x["total_population tertiary"]
         - 3.52687363961021e-19 * x["total_population^2"])
    )

    # --- Hidden layer 1 (from H2_*) ---
    H1_1_1 = np.tanh((0.213881998436094 - 0.217463565585007 * H2_1_1 + 0.254684318294036 * H2_2_1 - 0.0105580215393757 * H2_3_1 + 0.0738534415349271 * H2_4_1))
    H1_2_1 = np.tanh((-0.132825699453311 - 0.0431025950042954 * H2_1_1 - 0.0726155803645835 * H2_2_1 - 0.10142114879095 * H2_3_1 + 0.137071002565 * H2_4_1))
    H1_3_1 = np.tanh((0.00666054275167851 + 0.000431159123618013 * H2_1_1 + 0.00472007506447602 * H2_2_1 + 0.00104399104426726 * H2_3_1 - 0.0095278772154378 * H2_4_1))
    H1_4_1 = np.tanh((-0.0538574127101514 - 0.0258101445325014 * H2_1_1 - 0.0284600673585396 * H2_2_1 + 0.397849649167684 * H2_3_1 - 0.268338614960146 * H2_4_1))
    H1_5_1 = np.tanh((0.00145224499239481 + 0.161238528831786 * H2_1_1 - 0.08663769129281 * H2_2_1 - 0.445143753934031 * H2_3_1 + 0.1751186060403 * H2_4_1))

    # --- Output ---
    pred = (7097.95824009339
            + 10844.5339451047 * H1_1_1
            - 5397.26798013133 * H1_2_1
            + 107.919051218661 * H1_3_1
            + 13936.1854074905 * H1_4_1
            - 19393.7219161958 * H1_5_1)

    result = df.copy()
    result[output_col] = pred.values if hasattr(pred, "values") else pred
    return result


# def combined_5_5(
#     df: pd.DataFrame,
#     output_col: str = "Predicted_PV_capacity_additions_MW",
# ):
    
#     # Create a copy of the DataFrame
#     df_copy = df.copy()
    
#     H1 = np.tanh(0.5 * (0.000126863486953014 * df_copy['PV_cum_capacity MW last year'] +
#                         -0.0000000015897058615 * df_copy['total_population'] +
#                         0.0000001177719891956 * df_copy['agri_land_area'] +
#                         -0.0000000026639139357 * df_copy['tertiary'] +
#                         -0.00112664413941627 * df_copy['electricity net consumption (billion kWh)'] +
#                         -0.000000002365991027 * df_copy['PV_cum_capacity MW last year^2'] +
#                         1.100638785873e-13 * df_copy['PV_cum_capacity MW last year total_population'] +
#                         4.51291593995693e-11 * df_copy['PV_cum_capacity MW last year agri_land_area'] +
#                         2.67615596474969e-14 * df_copy['PV_cum_capacity MW last year tertiary'] +
#                         -0.0000000391619683825 * df_copy['PV_cum_capacity MW last year electricity net consumption (billion kWh)'] +
#                         7.21057859501489e-20 * df_copy['total_population^2'] +
#                         1.34949730714095e-16 * df_copy['total_population agri_land_area'] +
#                         2.8734232274674e-18 * df_copy['total_population tertiary'] +
#                         2.44826945291447e-13 * df_copy['total_population electricity net consumption (billion kWh)'] +
#                         -1.25964954204518e-13 * df_copy['agri_land_area^2'] +
#                         9.98820873105133e-16 * df_copy['agri_land_area tertiary'] +
#                         1.06500972411059e-10 * df_copy['agri_land_area electricity net consumption (billion kWh)'] +
#                         1.30745956410631e-17 * df_copy['tertiary^2'] +
#                         4.30341027811484e-13 * df_copy['tertiary electricity net consumption (billion kWh)'] +
#                         -0.0000000591278392236 * df_copy['electricity net consumption (billion kWh)^2'] +
#                         -0.296155444707167))

#     H2 = np.tanh(0.5 * (-0.0000977521792326478 * df_copy['PV_cum_capacity MW last year'] +
#                          -0.000000000604781217 * df_copy['total_population'] +
#                          -0.0000000377939513501 * df_copy['agri_land_area'] +
#                          -0.0000000061302853917 * df_copy['tertiary'] +
#                          -0.00022902187347724 * df_copy['electricity net consumption (billion kWh)'] +
#                          0.000000001241413108 * df_copy['PV_cum_capacity MW last year^2'] +
#                          3.36151518309743e-14 * df_copy['PV_cum_capacity MW last year total_population'] +
#                          6.51215865811433e-12 * df_copy['PV_cum_capacity MW last year agri_land_area'] +
#                          7.53064430877896e-14 * df_copy['PV_cum_capacity MW last year tertiary'] +
#                          0.0000000089681731447 * df_copy['PV_cum_capacity MW last year electricity net consumption (billion kWh)'] +
#                          -2.94956174064961e-19 * df_copy['total_population^2'] +
#                          2.05967723157106e-16 * df_copy['total_population agri_land_area'] +
#                          -1.76855683207339e-18 * df_copy['total_population tertiary'] +
#                          2.71354062341869e-13 * df_copy['total_population electricity net consumption (billion kWh)'] +
#                          -1.84207864742007e-14 * df_copy['agri_land_area^2'] +
#                          9.80399471700905e-17 * df_copy['agri_land_area tertiary'] +
#                          1.08881831877871e-10 * df_copy['agri_land_area electricity net consumption (billion kWh)'] +
#                          -8.71190026537734e-18 * df_copy['tertiary^2'] +
#                          -3.79322499615014e-13 * df_copy['tertiary electricity net consumption (billion kWh)'] +
#                          0.0000000660516422412 * df_copy['electricity net consumption (billion kWh)^2'] +
#                          -0.441050458558439))

#     H3 = np.tanh(0.5 * (0.0001142838751586 * df_copy['PV_cum_capacity MW last year'] +
#                          -0.0000000009989835758 * df_copy['total_population'] +
#                          -0.0000004269716695319 * df_copy['agri_land_area'] +
#                          -0.0000000008378101285 * df_copy['tertiary'] +
#                          0.0000845714760441621 * df_copy['electricity net consumption (billion kWh)'] +
#                          -0.000000002530731586 * df_copy['PV_cum_capacity MW last year^2'] +
#                          1.48168713613982e-14 * df_copy['PV_cum_capacity MW last year total_population'] +
#                          -1.49914479624503e-11 * df_copy['PV_cum_capacity MW last year agri_land_area'] +
#                          4.7237253694564e-14 * df_copy['PV_cum_capacity MW last year tertiary'] +
#                          0.0000000042883137916 * df_copy['PV_cum_capacity MW last year electricity net consumption (billion kWh)'] +
#                          -7.59005747734781e-19 * df_copy['total_population^2'] +
#                          -1.51837398733756e-16 * df_copy['total_population agri_land_area'] +
#                          -2.20641767235402e-18 * df_copy['total_population tertiary'] +
#                          -1.1865999166366e-13 * df_copy['total_population electricity net consumption (billion kWh)'] +
#                          7.02545850785395e-14 * df_copy['agri_land_area^2'] +
#                          -6.68541646460578e-16 * df_copy['agri_land_area tertiary'] +
#                          -7.37306757304976e-11 * df_copy['agri_land_area electricity net consumption (billion kWh)'] +
#                          -4.87041773186352e-18 * df_copy['tertiary^2'] +
#                          1.7993141632092e-13 * df_copy['tertiary electricity net consumption (billion kWh)'] +
#                          0.0000000089580315416 * df_copy['electricity net consumption (billion kWh)^2'] +
#                          0.163198466179031))

#     H4 = np.tanh(0.5 * (-0.000134821120976129 * df_copy['PV_cum_capacity MW last year'] +
#                          -0.0000000006232232636 * df_copy['total_population'] +
#                          -0.0000000396388825441 * df_copy['agri_land_area'] +
#                          -0.0000000027769425887 * df_copy['tertiary'] +
#                          -0.0000277352686787995 * df_copy['electricity net consumption (billion kWh)'] +
#                          0.0000000004699867634 * df_copy['PV_cum_capacity MW last year^2'] +
#                          2.83335320862577e-15 * df_copy['PV_cum_capacity MW last year total_population'] +
#                          4.54488660558863e-12 * df_copy['PV_cum_capacity MW last year agri_land_area'] +
#                          -1.04510961760782e-14 * df_copy['PV_cum_capacity MW last year tertiary'] +
#                          -0.0000000032970563671 * df_copy['PV_cum_capacity MW last year electricity net consumption (billion kWh)'] +
#                          -7.17407260508378e-19 * df_copy['total_population^2'] +
#                          -1.7206443222721e-16 * df_copy['total_population agri_land_area'] +
#                          -2.43375205873187e-19 * df_copy['total_population tertiary'] +
#                          -1.67056301155682e-14 * df_copy['total_population electricity net consumption (billion kWh)'] +
#                          -3.17773563630055e-15 * df_copy['agri_land_area^2'] +
#                          2.82505653226827e-17 * df_copy['agri_land_area tertiary'] +
#                          2.02435290615452e-11 * df_copy['agri_land_area electricity net consumption (billion kWh)'] +
#                          -2.07286491027015e-19 * df_copy['tertiary^2'] +
#                          9.63182741493233e-14 * df_copy['tertiary electricity net consumption (billion kWh)'] +
#                          0.0000000103308308397 * df_copy['electricity net consumption (billion kWh)^2'] +
#                          -0.517489544041135))

#     H5 = np.tanh(0.5 * (0.0000950745043247113 * df_copy['PV_cum_capacity MW last year'] +
#                          -2.33703247528084e-10 * df_copy['total_population'] +
#                          -0.0000004638148723527 * df_copy['agri_land_area'] +
#                          -0.0000000035712730899 * df_copy['tertiary'] +
#                          0.000404565757306633 * df_copy['electricity net consumption (billion kWh)'] +
#                          0.0000000007537342804 * df_copy['PV_cum_capacity MW last year^2'] +
#                          -1.718148626913e-16 * df_copy['PV_cum_capacity MW last year total_population'] +
#                          2.54917266975063e-12 * df_copy['PV_cum_capacity MW last year agri_land_area'] +
#                          2.87628571718513e-14 * df_copy['PV_cum_capacity MW last year tertiary'] +
#                          -0.0000000026323721167 * df_copy['PV_cum_capacity MW last year electricity net consumption (billion kWh)'] +
#                          3.62396247903318e-19 * df_copy['total_population^2'] +
#                          1.31592716593391e-16 * df_copy['total_population agri_land_area'] +
#                          1.35346401961134e-18 * df_copy['total_population tertiary'] +
#                          1.32127428906212e-13 * df_copy['total_population electricity net consumption (billion kWh)'] +
#                          -1.14896136182846e-14 * df_copy['agri_land_area^2'] +
#                          -2.33294123516837e-16 * df_copy['agri_land_area tertiary'] +
#                          6.88181392012085e-11 * df_copy['agri_land_area electricity net consumption (billion kWh)'] +
#                          -9.74591333089174e-19 * df_copy['tertiary^2'] +
#                          1.44266664477758e-13 * df_copy['tertiary electricity net consumption (billion kWh)'] +
#                          0.0000000760755795999 * df_copy['electricity net consumption (billion kWh)^2'] +
#                          0.110528889593336))

#     HH1 = np.tanh(0.5 * (0.780248737206399 * H1 + -0.216276418120949 * H2 + 0.391339683603982 * H3 +
#                          0.0570303799537834 * H4 + 0.287303386716677 * H5 + -0.107972401571361))

#     HH2 = np.tanh(0.5 * (-0.531726211014146 * H1 + -0.87861905323589 * H2 + 0.71771256675092 * H3 +
#                           -0.118378268337962 * H4 + 0.173599743047059 * H5 + 1.06634058201359))

#     HH3 = np.tanh(0.5 * (-0.438413322064418 * H1 + 0.248282721333174 * H2 + -0.284305058218938 * H3 +
#                           0.443236583207238 * H4 + -0.42370588402224 * H5 + -0.123820775950094))

#     HH4 = np.tanh(0.5 * (-0.00405470565909489 * H1 + 0.0492513658606939 * H2 + -0.155332422611707 * H3 +
#                           0.0678568111558966 * H4 + -0.014803173526397 * H5 + 0.00558635353543435))

#     HH5 = np.tanh(0.5 * (-0.82583443708676 * H1 + -0.462977443559105 * H2 + 0.501610348607324 * H3 +
#                           0.299119475529032 * H4 + -0.339206525599504 * H5 + -0.970359594626817))

#     THETA1 = -15521.1880757344 * HH1 + -69042.8077872028 * HH2 + -62416.5052391983 * HH3 + \
#              7501.51351162299 * HH4 + 53831.0800648976 * HH5 + 53545.5675300834

   
#     # Response Mapping Code
#     df_copy['Predicted_PV_capacity_additions_MW'] = THETA1

#     return df_copy



def combined_5_5(
    df: pd.DataFrame,
    output_col: str = "Predicted_PV_capacity_additions_MW",
) -> pd.DataFrame:
    """
    Vectorised translation of the provided JMP Neural score code (combined_5_5).
    Expects the DataFrame to contain the raw JMP column names.
    Returns a copy of df with a new prediction column.
    """
    x = df.copy()

    # --- Hidden layer 2 (from inputs) ---
    H2_1_1 = np.tanh(
        (-0.148077722353583
         + 0.0000000588859945978 * x["agri_land_area"]
         + 5.32504862055294e-11 * x["agri_land_area electricity net consumption (billion kWh)"]
         + 4.99410436552566e-16 * x["agri_land_area tertiary"]
         - 6.29824771022591e-14 * x["agri_land_area^2"]
         - 0.000563322069708134 * x["electricity net consumption (billion kWh)"]
         - 0.0000000295639196118 * x["electricity net consumption (billion kWh)^2"]
         + 0.0000634317434765068 * x["PV_cum_capacity MW last year"]
         + 2.25645796997847e-11 * x["PV_cum_capacity MW last year agri_land_area"]
         - 0.0000000195809841912 * x["PV_cum_capacity MW last year electricity net consumption (billion kWh)"]
         + 1.33807798237485e-14 * x["PV_cum_capacity MW last year tertiary"]
         + 5.50319392936501e-14 * x["PV_cum_capacity MW last year total_population"]
         - 0.0000000011829955135 * x["PV_cum_capacity MW last year^2"]
         - 0.0000000013319569679 * x["tertiary"]
         + 2.15170513905742e-13 * x["tertiary electricity net consumption (billion kWh)"]
         + 6.53729782053154e-18 * x["tertiary^2"]
         - 0.0000000007948529308 * x["total_population"]
         + 6.74748653570475e-17 * x["total_population agri_land_area"]
         + 1.22413472645724e-13 * x["total_population electricity net consumption (billion kWh)"]
         + 1.4367116137337e-18 * x["total_population tertiary"]
         + 3.60528929750744e-20 * x["total_population^2"])
    )

    H2_2_1 = np.tanh(
        (-0.220525229279219
         - 0.000000018896975675 * x["agri_land_area"]
         + 5.44409159389355e-11 * x["agri_land_area electricity net consumption (billion kWh)"]
         + 4.90199735850452e-17 * x["agri_land_area tertiary"]
         - 9.21039323710036e-15 * x["agri_land_area^2"]
         - 0.00011451093673862 * x["electricity net consumption (billion kWh)"]
         + 0.0000000330258211206 * x["electricity net consumption (billion kWh)^2"]
         - 0.0000488760896163239 * x["PV_cum_capacity MW last year"]
         + 3.25607932905717e-12 * x["PV_cum_capacity MW last year agri_land_area"]
         + 0.0000000044840865724 * x["PV_cum_capacity MW last year electricity net consumption (billion kWh)"]
         + 3.76532215438948e-14 * x["PV_cum_capacity MW last year tertiary"]
         + 1.68075759154872e-14 * x["PV_cum_capacity MW last year total_population"]
         + 0.000000000620706554 * x["PV_cum_capacity MW last year^2"]
         - 0.0000000030651426959 * x["tertiary"]
         - 1.89661249807507e-13 * x["tertiary electricity net consumption (billion kWh)"]
         - 4.35595013268867e-18 * x["tertiary^2"]
         - 3.02390608490849e-10 * x["total_population"]
         + 1.02983861578553e-16 * x["total_population agri_land_area"]
         + 1.35677031170935e-13 * x["total_population electricity net consumption (billion kWh)"]
         - 8.84278416036697e-19 * x["total_population tertiary"]
         - 1.4747808703248e-19 * x["total_population^2"])
    )

    H2_3_1 = np.tanh(
        (0.0815992330895154
         - 0.0000002134858347659 * x["agri_land_area"]
         - 3.68653378652488e-11 * x["agri_land_area electricity net consumption (billion kWh)"]
         - 3.34270823230289e-16 * x["agri_land_area tertiary"]
         + 3.51272925392697e-14 * x["agri_land_area^2"]
         + 0.000042285738022081 * x["electricity net consumption (billion kWh)"]
         + 0.0000000044790157708 * x["electricity net consumption (billion kWh)^2"]
         + 0.0000571419375793 * x["PV_cum_capacity MW last year"]
         - 7.49572398122515e-12 * x["PV_cum_capacity MW last year agri_land_area"]
         + 0.0000000021441568958 * x["PV_cum_capacity MW last year electricity net consumption (billion kWh)"]
         + 2.3618626847282e-14 * x["PV_cum_capacity MW last year tertiary"]
         + 7.40843568069911e-15 * x["PV_cum_capacity MW last year total_population"]
         - 0.000000001265365793 * x["PV_cum_capacity MW last year^2"]
         - 0.0000000004189050643 * x["tertiary"]
         + 8.99657081604598e-14 * x["tertiary electricity net consumption (billion kWh)"]
         - 2.43520886593176e-18 * x["tertiary^2"]
         - 0.0000000004994917879 * x["total_population"]
         - 7.59186993668779e-17 * x["total_population agri_land_area"]
         - 5.93299958318299e-14 * x["total_population electricity net consumption (billion kWh)"]
         - 1.10320883617701e-18 * x["total_population tertiary"]
         - 3.7950287386739e-19 * x["total_population^2"])
    )

    H2_4_1 = np.tanh(
        (-0.258744772020567
         - 0.0000000198194412721 * x["agri_land_area"]
         + 1.01217645307726e-11 * x["agri_land_area electricity net consumption (billion kWh)"]
         + 1.41252826613413e-17 * x["agri_land_area tertiary"]
         - 1.58886781815028e-15 * x["agri_land_area^2"]
         - 0.0000138676343393997 * x["electricity net consumption (billion kWh)"]
         + 0.0000000051654154199 * x["electricity net consumption (billion kWh)^2"]
         - 0.0000674105604880647 * x["PV_cum_capacity MW last year"]
         + 2.27244330279431e-12 * x["PV_cum_capacity MW last year agri_land_area"]
         - 0.0000000016485281835 * x["PV_cum_capacity MW last year electricity net consumption (billion kWh)"]
         - 5.22554808803909e-15 * x["PV_cum_capacity MW last year tertiary"]
         + 1.41667660431288e-15 * x["PV_cum_capacity MW last year total_population"]
         + 2.34993381695295e-10 * x["PV_cum_capacity MW last year^2"]
         - 0.0000000013884712944 * x["tertiary"]
         + 4.81591370746617e-14 * x["tertiary electricity net consumption (billion kWh)"]
         - 1.03643245513507e-19 * x["tertiary^2"]
         - 3.11611631795814e-10 * x["total_population"]
         - 8.60322161136048e-17 * x["total_population agri_land_area"]
         - 8.35281505778409e-15 * x["total_population electricity net consumption (billion kWh)"]
         - 1.21687602936593e-19 * x["total_population tertiary"]
         - 3.58703630254189e-19 * x["total_population^2"])
    )

    H2_5_1 = np.tanh(
        (0.0552644447966678
         - 0.0000002319074361763 * x["agri_land_area"]
         + 3.44090696006042e-11 * x["agri_land_area electricity net consumption (billion kWh)"]
         - 1.16647061758418e-16 * x["agri_land_area tertiary"]
         - 5.7448068091423e-15 * x["agri_land_area^2"]
         + 0.000202282878653316 * x["electricity net consumption (billion kWh)"]
         + 0.0000000380377897999 * x["electricity net consumption (billion kWh)^2"]
         + 0.0000475372521623557 * x["PV_cum_capacity MW last year"]
         + 1.27458633487531e-12 * x["PV_cum_capacity MW last year agri_land_area"]
         - 0.0000000013161860583 * x["PV_cum_capacity MW last year electricity net consumption (billion kWh)"]
         + 1.43814285859257e-14 * x["PV_cum_capacity MW last year tertiary"]
         - 8.59074313456498e-17 * x["PV_cum_capacity MW last year total_population"]
         + 0.0000000003768671402 * x["PV_cum_capacity MW last year^2"]
         - 0.000000001785636545 * x["tertiary"]
         + 7.21333322388789e-14 * x["tertiary electricity net consumption (billion kWh)"]
         - 4.87295666544587e-19 * x["tertiary^2"]
         - 1.16851623764042e-10 * x["total_population"]
         + 6.57963582966955e-17 * x["total_population agri_land_area"]
         + 6.60637144531061e-14 * x["total_population electricity net consumption (billion kWh)"]
         + 6.76732009805671e-19 * x["total_population tertiary"]
         + 1.81198123951659e-19 * x["total_population^2"])
    )

    # --- Hidden layer 1 (from H2_*) ---
    H1_1_1 = np.tanh((-0.0539862007856807 + 0.390124368603199 * H2_1_1 - 0.108138209060474 * H2_2_1 + 0.195669841801991 * H2_3_1 + 0.0285151899768917 * H2_4_1 + 0.143651693358339 * H2_5_1))
    H1_2_1 = np.tanh((0.533170291006793 - 0.265863105507073 * H2_1_1 - 0.439309526617945 * H2_2_1 + 0.35885628337546 * H2_3_1 - 0.059189134168981 * H2_4_1 + 0.0867998715235297 * H2_5_1))
    H1_3_1 = np.tanh((-0.0619103879750471 - 0.219206661032209 * H2_1_1 + 0.124141360666587 * H2_2_1 - 0.142152529109469 * H2_3_1 + 0.221618291603619 * H2_4_1 - 0.21185294201112 * H2_5_1))
    H1_4_1 = np.tanh((0.00279317676771718 - 0.00202735282954745 * H2_1_1 + 0.024625682930347 * H2_2_1 - 0.0776662113058534 * H2_3_1 + 0.0339284055779483 * H2_4_1 - 0.00740158676319848 * H2_5_1))
    H1_5_1 = np.tanh((-0.485179797313408 - 0.41291721854338 * H2_1_1 - 0.231488721779553 * H2_2_1 + 0.250805174303662 * H2_3_1 + 0.149559737764516 * H2_4_1 - 0.169603262799752 * H2_5_1))

    # --- Output ---
    pred = (53545.5675300834
            - 15521.1880757344 * H1_1_1
            - 69042.8077872028 * H1_2_1
            - 62416.5052391983 * H1_3_1
            + 7501.51351162299 * H1_4_1
            + 53831.0800648976 * H1_5_1)

    result = df.copy()
    result[output_col] = pred.values if hasattr(pred, "values") else pred
    return result



def nn_1(
    df: pd.DataFrame,
    output_col: str = "Predicted_PV_capacity_additions_MW",
) -> pd.DataFrame:
    """
    Vectorised translation of the provided JMP Neural score code (nn_1).
    Expects the DataFrame to contain these columns:
      - 'PV_cum_capacity MW last year'
      - 'agri_land_area'
      - 'electricity net consumption (billion kWh)'
      - 'tertiary'
      - 'total_population'
    Returns a copy of df with a new prediction column.
    """
    x = df.copy()

    H1_1_1 = np.tanh(
        (-3.07180841254188
         - 0.0000020895318543924 * x["agri_land_area"]
         + 0.00212648890812272 * x["electricity net consumption (billion kWh)"]
         + 0.000000912043566161 * x["PV_cum_capacity MW last year"]
         - 0.0000000033627082357 * x["tertiary"]
         + 0.0000000033249833782 * x["total_population"])
    )

    pred = 30453.7155664377 + 30516.4606812415 * H1_1_1

    result = df.copy()
    result[output_col] = pred.values if hasattr(pred, "values") else pred
    return result



def nn_2(
    df: pd.DataFrame,
    output_col: str = "Predicted_PV_capacity_additions_MW",
) -> pd.DataFrame:
    """
    Vectorised translation of the provided JMP Neural score code (nn_2).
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
        (-0.0032659343171285
         - 0.00000000116675008 * x["agri_land_area"]
         + 0.0000054628994587227 * x["electricity net consumption (billion kWh)"]
         + 0.0000015636205342867 * x["PV_cum_capacity MW last year"]
         + 1.40869726349028e-10 * x["tertiary"]
         + 1.22776609818624e-11 * x["total_population"])
    )

    H1_2_1 = np.tanh(
        (-0.0310428254895073
         - 0.0000000082859531944 * x["agri_land_area"]
         + 0.0000491638087915351 * x["electricity net consumption (billion kWh)"]
         + 0.000010917396523504 * x["PV_cum_capacity MW last year"]
         + 0.0000000008648459801 * x["tertiary"]
         + 1.16132966463428e-10 * x["total_population"])
    )

    pred = (-369.104740657192
            + 428550.310355362 * H1_1_1
            - 57526.8882109027 * H1_2_1)

    result = df.copy()
    result[output_col] = pred.values if hasattr(pred, "values") else pred
    return result



def nn_3(
    df: pd.DataFrame,
    output_col: str = "Predicted_PV_capacity_additions_MW",
) -> pd.DataFrame:
    """
    Vectorised translation of the provided JMP Neural score code (nn_3).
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
        (0.0960075648764137
         + 0.000000002943366357 * x["agri_land_area"]
         + 0.0000007598645419582 * x["electricity net consumption (billion kWh)"]
         - 0.0000343545249878418 * x["PV_cum_capacity MW last year"]
         + 3.08215999672811e-10 * x["tertiary"]
         + 1.7872569778652e-10 * x["total_population"])
    )

    H1_2_1 = np.tanh(
        (-0.146688378535528
         - 0.000000043101481218 * x["agri_land_area"]
         + 0.0000515866933044626 * x["electricity net consumption (billion kWh)"]
         - 0.0000023252450579078 * x["PV_cum_capacity MW last year"]
         + 0.0000000004602919514 * x["tertiary"]
         - 6.7149544217988e-11 * x["total_population"])
    )

    H1_3_1 = np.tanh(
        (-0.0187521944867354
         + 0.0000000287582446064 * x["agri_land_area"]
         - 0.0000369512410420891 * x["electricity net consumption (billion kWh)"]
         + 0.0000318445629510419 * x["PV_cum_capacity MW last year"]
         - 0.000000000597867666 * x["tertiary"]
         - 9.67720904392606e-11 * x["total_population"])
    )

    pred = (16824.6746321633
            + 317257.81276368 * H1_1_1
            + 276846.26146502 * H1_2_1
            + 369361.469045444 * H1_3_1)

    result = df.copy()
    result[output_col] = pred.values if hasattr(pred, "values") else pred
    return result



def nn_4(
    df: pd.DataFrame,
    output_col: str = "Predicted_PV_capacity_additions_MW",
) -> pd.DataFrame:
    """
    Vectorised translation of the provided JMP Neural score code (nn_4).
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
        (0.415248342741458
         - 0.0000001028469615855 * x["agri_land_area"]
         + 0.00035129131375813 * x["electricity net consumption (billion kWh)"]
         + 0.0000147742442330302 * x["PV_cum_capacity MW last year"]
         + 0.0000000018672507337 * x["tertiary"]
         - 3.08429680270621e-10 * x["total_population"])
    )

    H1_2_1 = np.tanh(
        (0.870611160390965
         + 0.0000001560427248938 * x["agri_land_area"]
         + 0.00128703035661595 * x["electricity net consumption (billion kWh)"]
         - 0.000080340821741318 * x["PV_cum_capacity MW last year"]
         + 0.0000000066941758873 * x["tertiary"]
         - 0.0000000006365178222 * x["total_population"])
    )

    H1_3_1 = np.tanh(
        (-0.119000053878189
         - 0.0000001243445799103 * x["agri_land_area"]
         + 0.00014419897927508 * x["electricity net consumption (billion kWh)"]
         + 0.0000221198127297631 * x["PV_cum_capacity MW last year"]
         - 0.0000000011025375853 * x["tertiary"]
         + 4.78395729601786e-11 * x["total_population"])
    )

    H1_4_1 = np.tanh(
        (0.593350410836512
         - 0.0000000593583631788 * x["agri_land_area"]
         - 0.000152932537331076 * x["electricity net consumption (billion kWh)"]
         + 0.0000083281044397714 * x["PV_cum_capacity MW last year"]
         - 0.0000000043146581988 * x["tertiary"]
         + 0.000000000494548538 * x["total_population"])
    )

    pred = (26971.825705289
            - 36140.3405147507 * H1_1_1
            + 6803.59725749172 * H1_2_1
            + 39743.1869592641 * H1_3_1
            - 24136.2708643513 * H1_4_1)

    result = df.copy()
    result[output_col] = pred.values if hasattr(pred, "values") else pred
    return result


def nn_5(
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


def nn_5_1(
    df: pd.DataFrame,
    output_col: str = "Predicted_PV_capacity_additions_MW",
) -> pd.DataFrame:
    """
    Vectorised translation of the provided JMP Neural score code (nn_5_1).
    Requires columns:
      - 'PV_cum_capacity MW last year'
      - 'agri_land_area'
      - 'electricity net consumption (billion kWh)'
      - 'tertiary'
      - 'total_population'
    Returns a copy of df with a new prediction column.
    """
    x = df.copy()

    # Second hidden layer from inputs (single unit)
    H2_1_1 = np.tanh(
        (-0.00945220309420218
         - 0.0000002246852312829 * x["agri_land_area"]
         + 0.00021526519994976 * x["electricity net consumption (billion kWh)"]
         + 0.0000038469685317988 * x["PV_cum_capacity MW last year"]
         + 0.0000000007975992384 * x["tertiary"]
         + 1.63092706346337e-10 * x["total_population"])
    )

    # First hidden layer from H2_1_1
    H1_1_1 = np.tanh(-0.364373085816435 - 0.246238724963397 * H2_1_1)
    H1_2_1 = np.tanh( 0.4108816435874   + 0.191249694912778 * H2_1_1)
    H1_3_1 = np.tanh(-0.0760890717868007 - 0.0878542387273525 * H2_1_1)
    H1_4_1 = np.tanh( 0.0594491663366567 + 0.139146330439634 * H2_1_1)
    H1_5_1 = np.tanh(-0.267962362558177 - 0.90159658904049 * H2_1_1)

    # Output layer
    pred = (
        -11694114.5560502
        + 49939514.5754881 * H1_1_1
        + 71809560.596439  * H1_2_1
        - 40684194.4095412 * H1_3_1
        - 33436393.5011441 * H1_4_1
        -   275234.730748911 * H1_5_1
    )

    result = df.copy()
    result[output_col] = pred.values if hasattr(pred, "values") else pred
    return result


def nn_5_2(
    df: pd.DataFrame,
    output_col: str = "Predicted_PV_capacity_additions_MW",
) -> pd.DataFrame:
    """
    Vectorised translation of the provided JMP Neural score code (nn_5_2).
    Requires columns:
      - 'PV_cum_capacity MW last year'
      - 'agri_land_area'
      - 'electricity net consumption (billion kWh)'
      - 'tertiary'
      - 'total_population'
    Returns a copy of df with a new prediction column.
    """
    x = df.copy()

    # Second hidden layer from inputs (2 units)
    H2_1_1 = np.tanh(
        (2.84203075738623
         - 0.0000001399221176463 * x["agri_land_area"]
         - 0.000518936032916567  * x["electricity net consumption (billion kWh)"]
         - 0.0000308921035531989 * x["PV_cum_capacity MW last year"]
         - 0.0000000028795757858 * x["tertiary"]
         + 0.0000000018989003822 * x["total_population"])
    )

    H2_2_1 = np.tanh(
        (1.67319307258444
         + 0.0000020900341067467 * x["agri_land_area"]
         - 0.000981448817408915  * x["electricity net consumption (billion kWh)"]
         - 0.000000249469056156  * x["PV_cum_capacity MW last year"]
         - 0.0000000279405322916 * x["tertiary"]
         + 0.0000000040173261689 * x["total_population"])
    )

    # First hidden layer from H2_*
    H1_1_1 = np.tanh(0.352935947437557 + 2.13221056460925 * H2_1_1 - 1.39127820243453 * H2_2_1)
    H1_2_1 = np.tanh(-0.942294998425913 - 1.72176358520888 * H2_1_1 + 1.26413955398696 * H2_2_1)
    H1_3_1 = np.tanh(-2.49636390944543 - 3.76230578860594 * H2_1_1 + 1.58550778154218 * H2_2_1)
    H1_4_1 = np.tanh(-0.16686811007987 - 0.015333876464026 * H2_1_1 + 0.128608428402924 * H2_2_1)
    H1_5_1 = np.tanh(0.682576090181451 - 0.755119699504875 * H2_1_1 - 1.30302816947218 * H2_2_1)

    # Output layer
    pred = (
        114896.2357428
        + 45072.0951738102  * H1_1_1
        + 173903.921214181  * H1_2_1
        + 24590.9445930737  * H1_3_1
        - 223324.120837767  * H1_4_1
        - 17709.7643260583  * H1_5_1
    )

    result = df.copy()
    result[output_col] = pred.values if hasattr(pred, "values") else pred
    return result


def nn_5_3(
    df: pd.DataFrame,
    output_col: str = "Predicted_PV_capacity_additions_MW",
) -> pd.DataFrame:
    """
    Vectorised translation of the provided JMP Neural score code (nn_5_3).
    Requires columns:
      - 'PV_cum_capacity MW last year'
      - 'agri_land_area'
      - 'electricity net consumption (billion kWh)'
      - 'tertiary'
      - 'total_population'
    Returns a copy of df with a new prediction column.
    """
    x = df.copy()

    # Second hidden layer (3 units) from inputs
    H2_1_1 = np.tanh(
        (-1.11585599390517
         - 0.0000029568084815973 * x["agri_land_area"]
         + 0.00289708289425215  * x["electricity net consumption (billion kWh)"]
         - 0.0000133616535240758 * x["PV_cum_capacity MW last year"]
         - 0.0000000039075556204 * x["tertiary"]
         + 0.0000000028330711671 * x["total_population"])
    )

    H2_2_1 = np.tanh(
        (1.11241058510768
         - 0.0000017382032570754 * x["agri_land_area"]
         - 0.00157871037654855  * x["electricity net consumption (billion kWh)"]
         - 0.000309400875411476  * x["PV_cum_capacity MW last year"]
         - 0.0000000087412462844 * x["tertiary"]
         - 0.0000000024824164888 * x["total_population"])
    )

    H2_3_1 = np.tanh(
        (2.59097099867595
         - 0.0000019193799569647 * x["agri_land_area"]
         + 0.00164012703053014  * x["electricity net consumption (billion kWh)"]
         - 0.0000306422019673049 * x["PV_cum_capacity MW last year"]
         - 0.0000000134148979217 * x["tertiary"]
         + 0.0000000022077437514 * x["total_population"])
    )

    # First hidden layer (5 units) from H2_*
    H1_1_1 = np.tanh(1.58909905955268 + 0.688094693124283 * H2_1_1 + 0.240331172742594 * H2_2_1 + 0.420384320212739 * H2_3_1)
    H1_2_1 = np.tanh(-0.701013426352287 + 1.92075230843882 * H2_1_1 + 0.162413510649919 * H2_2_1 - 1.5838377190037 * H2_3_1)
    H1_3_1 = np.tanh(-0.225505393347266 + 0.20459724186202 * H2_1_1 + 0.645929535725757 * H2_2_1 + 0.865771168238536 * H2_3_1)
    H1_4_1 = np.tanh(1.03201791692064 + 0.250459489744801 * H2_1_1 - 1.1275559279597 * H2_2_1 - 0.200036084260755 * H2_3_1)
    H1_5_1 = np.tanh(-0.580896763626086 + 0.0297751136672043 * H2_1_1 + 0.33834931309769 * H2_2_1 + 0.422570431186872 * H2_3_1)

    # Output layer
    pred = (
        2288.63261790752
        + 12412.2655999497 * H1_1_1
        + 17104.3601602187 * H1_2_1
        + 5122.17764255563 * H1_3_1
        - 4526.30764535688 * H1_4_1
        - 21513.0360599958 * H1_5_1
    )

    result = df.copy()
    result[output_col] = pred.values if hasattr(pred, "values") else pred
    return result


def nn_5_4(
    df: pd.DataFrame,
    output_col: str = "Predicted_PV_capacity_additions_MW",
) -> pd.DataFrame:
    """
    Vectorised translation of the provided JMP Neural score code (nn_5_4).
    Requires columns:
      - 'PV_cum_capacity MW last year'
      - 'agri_land_area'
      - 'electricity net consumption (billion kWh)'
      - 'tertiary'
      - 'total_population'
    Returns a copy of df with a new prediction column.
    """
    x = df.copy()

    # Second hidden layer (4 units) from inputs
    H2_1_1 = np.tanh(
        (-0.229751388660957
         - 0.0000004548272079608 * x["agri_land_area"]
         + 0.000346983450169254  * x["electricity net consumption (billion kWh)"]
         + 0.0000426961326812553 * x["PV_cum_capacity MW last year"]
         - 0.0000000061347823296 * x["tertiary"]
         - 0.0000000008590806265 * x["total_population"])
    )

    H2_2_1 = np.tanh(
        (-0.711304942118679
         + 0.0000006384076655389 * x["agri_land_area"]
         - 0.000281325325123295  * x["electricity net consumption (billion kWh)"]
         - 0.000179760486962894  * x["PV_cum_capacity MW last year"]
         + 0.0000000078758829714 * x["tertiary"]
         + 0.0000000025747950784 * x["total_population"])
    )

    H2_3_1 = np.tanh(
        (1.4333673388225
         + 0.000001320309854635 * x["agri_land_area"]
         - 0.00139926947414167   * x["electricity net consumption (billion kWh)"]
         - 0.0000105484672415817 * x["PV_cum_capacity MW last year"]
         + 0.0000000040263873357 * x["tertiary"]
         - 0.0000000024324828182 * x["total_population"])
    )

    H2_4_1 = np.tanh(
        (0.566119992819384
         + 0.0000001856546029497 * x["agri_land_area"]
         - 0.000606969870355595   * x["electricity net consumption (billion kWh)"]
         + 0.0000913101781491717  * x["PV_cum_capacity MW last year"]
         - 0.0000000144757109538  * x["tertiary"]
         - 0.0000000014641567106  * x["total_population"])
    )

    # First hidden layer (5 units) from H2_*
    H1_1_1 = np.tanh(0.591133144551894 - 0.427338366440141 * H2_1_1 - 0.414137457418665 * H2_2_1 - 1.69129496101642 * H2_3_1 + 0.450258508264206 * H2_4_1)
    H1_2_1 = np.tanh(-1.15539298366415 - 1.28766388211274 * H2_1_1 - 0.970394442949883 * H2_2_1 - 1.75582777357321 * H2_3_1 - 0.136397073982459 * H2_4_1)
    H1_3_1 = np.tanh(0.280497984447731 + 1.41427402173225 * H2_1_1 + 0.42216539391664 * H2_2_1 + 0.410545982524633 * H2_3_1 + 0.728879860847887 * H2_4_1)
    H1_4_1 = np.tanh(1.35750530908771 - 1.31044816974979 * H2_1_1 - 0.646416206721069 * H2_2_1 + 0.0747023426749076 * H2_3_1 - 0.0783601590790596 * H2_4_1)
    H1_5_1 = np.tanh(0.548222071949942 - 0.878832571671166 * H2_1_1 - 0.713515864438435 * H2_2_1 - 1.36333360644432 * H2_3_1 - 0.591807567499693 * H2_4_1)

    # Output layer
    pred = (
        19789.0414519133
        + 7791.36662186678 * H1_1_1
        + 20958.5737439775 * H1_2_1
        - 5423.928753841   * H1_3_1
        + 3726.19570910421 * H1_4_1
        - 4424.45524149968 * H1_5_1
    )

    result = df.copy()
    result[output_col] = pred.values if hasattr(pred, "values") else pred
    return result



def nn_5_5(
    df: pd.DataFrame,
    output_col: str = "Predicted_PV_capacity_additions_MW",
) -> pd.DataFrame:
    """
    Vectorised translation of the provided JMP Neural score code (nn_5_5).
    Requires columns:
      - 'PV_cum_capacity MW last year'
      - 'agri_land_area'
      - 'electricity net consumption (billion kWh)'
      - 'tertiary'
      - 'total_population'
    Returns a copy of df with a new prediction column.
    """
    x = df.copy()

    # Second hidden layer (5 units) from inputs
    H2_1_1 = np.tanh(
        (0.0997774558484027
         + 0.0000003235293604031 * x["agri_land_area"]
         - 0.000360252945787862  * x["electricity net consumption (billion kWh)"]
         - 0.000015644725886397  * x["PV_cum_capacity MW last year"]
         + 0.0000000011536367467 * x["tertiary"]
         - 0.0000000003786106517 * x["total_population"])
    )

    H2_2_1 = np.tanh(
        (0.0920979795941888
         - 0.0000001419928131933 * x["agri_land_area"]
         + 0.000208544990966873  * x["electricity net consumption (billion kWh)"]
         + 0.0000035592779251479 * x["PV_cum_capacity MW last year"]
         - 0.0000000015813052558 * x["tertiary"]
         - 8.823752287414e-11    * x["total_population"])
    )

    H2_3_1 = np.tanh(
        (-0.120030648637092
         + 0.0000005337980581553 * x["agri_land_area"]
         - 0.000625996930584211  * x["electricity net consumption (billion kWh)"]
         - 0.0000301478015603195 * x["PV_cum_capacity MW last year"]
         - 0.000000001684484175  * x["tertiary"]
         - 2.48262160994625e-10  * x["total_population"])
    )

    H2_4_1 = np.tanh(
        (0.20568976897169
         - 0.0000002410299024384 * x["agri_land_area"]
         - 0.00073140792323532   * x["electricity net consumption (billion kWh)"]
         + 0.0000630423506639117 * x["PV_cum_capacity MW last year"]
         + 0.0000000027792744631 * x["tertiary"]
         - 6.09027225602468e-11  * x["total_population"])
    )

    H2_5_1 = np.tanh(
        (-0.11350201415536
         + 0.0000002496798864977 * x["agri_land_area"]
         + 0.000247841166296665  * x["electricity net consumption (billion kWh)"]
         - 0.0000325725375544429 * x["PV_cum_capacity MW last year"]
         + 0.000000000574648118  * x["tertiary"]
         - 2.1770840207215e-10   * x["total_population"])
    )

    # First hidden layer (5 units) from H2_*
    H1_1_1 = np.tanh(0.126762772149863 + 0.0630220303488962 * H2_1_1 - 0.00672037586199256 * H2_2_1
                     - 0.0267113616319684 * H2_3_1 - 0.0101347162893345 * H2_4_1 - 0.0528000706696654 * H2_5_1)
    H1_2_1 = np.tanh(-0.0278578841867826 + 0.0390108435137467 * H2_1_1 - 0.0112964402409976 * H2_2_1
                     + 0.043251527675004 * H2_3_1 - 0.0331294535298068 * H2_4_1 - 0.0419140109053256 * H2_5_1)
    H1_3_1 = np.tanh(0.00633445615540145 + 0.0203697676381388 * H2_1_1 - 0.0017385063483339 * H2_2_1
                     - 0.00789907190731115 * H2_3_1 + 0.00331609292869784 * H2_4_1 - 0.0328097373721833 * H2_5_1)
    H1_4_1 = np.tanh(0.00251127509402878 + 0.0147647782260372 * H2_1_1 - 0.00552185183146711 * H2_2_1
                     - 0.0111239345369327 * H2_3_1 + 0.00236112321311144 * H2_4_1 - 0.0336414907540126 * H2_5_1)
    H1_5_1 = np.tanh(0.00472400324687638 - 0.0522174645307498 * H2_1_1 + 0.00885340612533332 * H2_2_1
                     + 0.00897175974141279 * H2_3_1 + 0.0412189156452735 * H2_4_1 + 0.0423224997815048 * H2_5_1)

    # Output layer
    pred = (
        14832.8208337347
        - 53311.6103639804 * H1_1_1
        + 106855.183544346 * H1_2_1
        - 272834.815677263 * H1_3_1
        - 243982.859187825 * H1_4_1
        + 666670.247386171 * H1_5_1
    )

    result = df.copy()
    result[output_col] = pred.values if hasattr(pred, "values") else pred
    return result



