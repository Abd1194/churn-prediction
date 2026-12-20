import pandas as pd
from config import DATA_PATH, TARGET

def manipulate(df):
    #check for duplicate
    if df.duplicated().any():
        print(f"there are {df.duplicated().sum()} duplicated rows")
    else:
        print("there are no duplicated rows")

    # remove extra space from begin and end and convert string values to lowercase
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]):# check if column type is string or not
            df[col] = df[col].str.strip().str.lower() # convert string to lowercase and remove extra spaces

    # Check for inconsistant values(space or None or nan)
    for col in df.columns:
        na=df[col].isna()
        space=(df[col] == '')
        if (na.any() | space.any()):
            print(f"column {col} has {na.sum()} null values and {space.sum()} empty cells")

    #display tha records that has TptalCharge = " "
    df[df["TotalCharges"] == " "]
    #I notice that all these records are refered to new customers because tenure=0
    # so I will replace " " by zero

    num = pd.to_numeric(df["TotalCharges"], errors="coerce")
    empty = df["TotalCharges"].astype(str).str.strip().eq("")
    df["TotalCharges"] = num.mask(empty, 0)
    print('11 empty cells handled')

    #delete the customer_id because it is not usable
    df = df.drop(columns="customerID", errors="ignore")
    print("id deleted")

    #convert a string caterogical columns to numeric datatype columns
    df["gender"] = df["gender"].map({"male": 0, "female": 1}).astype("Int64")
    df["Partner"] = df["Partner"].map({"no": 0, "yes": 1}).astype("Int64")
    df["Dependents"] = df["Dependents"].map({"no": 0, "yes": 1}).astype("Int64")
    df["PhoneService"] = df["PhoneService"].map({"no": 0, "yes": 1}).astype("Int64")
    df["MultipleLines"] = df["MultipleLines"].map({"no phone service":0,"no": 1, "yes": 2}).astype("Int64")
    df["InternetService"] = df["InternetService"].map({"no": 0, "dsl": 1,"fiber optic": 2}).astype("Int64")
    df["OnlineSecurity"] = df["OnlineSecurity"].map({"no internet service":0,"no": 1, "yes": 2}).astype("Int64")
    df["OnlineBackup"] = df["OnlineBackup"].map({"no internet service":0,"no": 1, "yes": 2}).astype("Int64")
    df["DeviceProtection"] = df["DeviceProtection"].map({"no internet service":0,"no": 1, "yes": 2}).astype("Int64")
    df["TechSupport"] = df["TechSupport"].map({"no internet service":0,"no": 1, "yes": 2}).astype("Int64")
    df["StreamingTV"] = df["StreamingTV"].map({"no internet service":0,"no": 1, "yes": 2}).astype("Int64")
    df["StreamingMovies"] = df["StreamingMovies"].map({"no internet service":0,"no": 1, "yes": 2}).astype("Int64")
    df["Contract"] = df["Contract"].map({"month-to-month":0,"one year": 1, "two year": 2}).astype("Int64")
    df["PaperlessBilling"] = df["PaperlessBilling"].map({"no": 0, "yes": 1}).astype("Int64")
    df["PaymentMethod"] = df["PaymentMethod"].map({"electronic check":0,"mailed check": 1, "bank transfer (automatic)": 2,"credit card (automatic)":3}).astype("Int64")
    df["Churn"] = df["Churn"].map({"no": 0, "yes": 1}).astype("Int64")

    #convert a string column to float column
    df["TotalCharges"] = df["TotalCharges"].astype("float64")
    print("data is numeric now")
    print("dataframe become consistent and manipulated")
    return df


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    df=pd.read_csv(path)
    print(df.head()) #check if data loaded well
    x,y=df.shape
    print(f"dataframe has {y} columns and {x} records")
    print(df.dtypes)#display the data type of columns
    print(df.sample(10))# display 10 random records from the dataframe
    df=manipulate(df)# 
    return df

load_data("E:/SVU Assignment/S26 Assignments/MLT/official Assignment/churn-prediction/data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

