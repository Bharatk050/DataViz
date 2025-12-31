import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from datetime import datetime


def preprocess_data(
    data: pd.DataFrame,
    target_column: str = None,
    scaling_method: str = 'standard',
    encoding_method: str = 'onehot',
    drop_columns: list = None,
    date_columns: list = None,
    handle_missing: str = 'drop',
    verbose: bool = True
) -> tuple:
    """
    Comprehensive data preprocessing function for analysis and predictions.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Input dataframe to preprocess
    target_column : str, optional
        Name of the target variable column (will be separated from features)
    scaling_method : str
        'standard' for StandardScaler, 'minmax' for MinMaxScaler, 'none' for no scaling
    encoding_method : str
        'onehot' for OneHotEncoding, 'label' for LabelEncoding
    drop_columns : list, optional
        List of columns to drop before processing
    date_columns : list, optional
        List of date columns to extract features from
    handle_missing : str
        'drop' to drop rows with missing values, 'fill' to fill with mean/mode
    verbose : bool
        Print processing information
        
    Returns:
    --------
    tuple: (processed_df, target_series, preprocessing_info)
    """
    
    df = data.copy()
    preprocessing_info = {
        'original_shape': df.shape,
        'dropped_columns': [],
        'encoded_columns': [],
        'scaled_columns': [],
        'date_features_created': [],
        'duplicates_removed': 0,
        'missing_handled': 0
    }
    
    if verbose:
        print("=" * 60)
        print("DATA PREPROCESSING PIPELINE")
        print("=" * 60)
        print(f"\n📊 Original data shape: {df.shape}")
    
    # =========================================================================
    # STEP 1: Drop unnecessary columns
    # =========================================================================
    if drop_columns:
        existing_cols = [col for col in drop_columns if col in df.columns]
        df = df.drop(columns=existing_cols)
        preprocessing_info['dropped_columns'] = existing_cols
        if verbose:
            print(f"\n🗑️  Dropped columns: {existing_cols}")
    
    # =========================================================================
    # STEP 2: Handle date columns - extract useful features
    # =========================================================================
    if date_columns:
        for col in date_columns:
            if col in df.columns:
                try:
                    # Try parsing with different date formats
                    df[col] = pd.to_datetime(df[col], dayfirst=True, errors='coerce')
                    
                    # Extract useful date features
                    df[f'{col}_year'] = df[col].dt.year
                    df[f'{col}_month'] = df[col].dt.month
                    df[f'{col}_day'] = df[col].dt.day
                    df[f'{col}_dayofweek'] = df[col].dt.dayofweek
                    df[f'{col}_quarter'] = df[col].dt.quarter
                    
                    preprocessing_info['date_features_created'].extend([
                        f'{col}_year', f'{col}_month', f'{col}_day', 
                        f'{col}_dayofweek', f'{col}_quarter'
                    ])
                    
                    # Drop original date column
                    df = df.drop(columns=[col])
                    if verbose:
                        print(f"\n📅 Extracted features from '{col}'")
                except Exception as e:
                    if verbose:
                        print(f"\n⚠️  Could not parse date column '{col}': {e}")
    
    # =========================================================================
    # STEP 3: Remove duplicates
    # =========================================================================
    initial_rows = len(df)
    df = df.drop_duplicates()
    duplicates_removed = initial_rows - len(df)
    preprocessing_info['duplicates_removed'] = duplicates_removed
    
    if verbose:
        print(f"\n🔄 Duplicates removed: {duplicates_removed}")
    
    # =========================================================================
    # STEP 4: Handle missing values
    # =========================================================================
    missing_before = df.isnull().sum().sum()
    
    if handle_missing == 'drop':
        df = df.dropna()
    elif handle_missing == 'fill':
        # Fill numerical columns with median
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            df[col] = df[col].fillna(df[col].median())
        
        # Fill categorical columns with mode
        cat_cols = df.select_dtypes(include=['object', 'category']).columns
        for col in cat_cols:
            df[col] = df[col].fillna(df[col].mode().iloc[0] if not df[col].mode().empty else 'Unknown')
    
    preprocessing_info['missing_handled'] = missing_before
    
    if verbose:
        print(f"\n🧹 Missing values handled: {missing_before}")
    
    # =========================================================================
    # STEP 5: Separate target variable if specified
    # =========================================================================
    target = None
    if target_column and target_column in df.columns:
        target = df[target_column].copy()
        df = df.drop(columns=[target_column])
        if verbose:
            print(f"\n🎯 Target column separated: '{target_column}'")
    
    # =========================================================================
    # STEP 6: Identify column types
    # =========================================================================
    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = df.select_dtypes(include=['object', 'category']).columns.tolist()
    
    if verbose:
        print(f"\n📈 Numeric columns ({len(numeric_columns)}): {numeric_columns}")
        print(f"📝 Categorical columns ({len(categorical_columns)}): {categorical_columns}")
    
    # =========================================================================
    # STEP 7: Encode categorical data
    # =========================================================================
    encoded_df = df.copy()
    label_encoders = {}
    
    if categorical_columns:
        if encoding_method == 'label':
            for col in categorical_columns:
                le = LabelEncoder()
                encoded_df[col] = le.fit_transform(encoded_df[col].astype(str))
                label_encoders[col] = le
            preprocessing_info['encoded_columns'] = categorical_columns
            
        elif encoding_method == 'onehot':
            # Use pandas get_dummies for cleaner one-hot encoding
            encoded_df = pd.get_dummies(encoded_df, columns=categorical_columns, drop_first=True)
            preprocessing_info['encoded_columns'] = categorical_columns
        
        if verbose:
            print(f"\n🔢 Encoded {len(categorical_columns)} categorical columns using {encoding_method} encoding")
    
    # =========================================================================
    # STEP 8: Feature scaling
    # =========================================================================
    # Get updated numeric columns after encoding
    numeric_cols_to_scale = encoded_df.select_dtypes(include=[np.number]).columns.tolist()
    
    scaler = None
    if scaling_method != 'none' and numeric_cols_to_scale:
        if scaling_method == 'standard':
            scaler = StandardScaler()
        elif scaling_method == 'minmax':
            scaler = MinMaxScaler()
        
        if scaler:
            encoded_df[numeric_cols_to_scale] = scaler.fit_transform(encoded_df[numeric_cols_to_scale])
            preprocessing_info['scaled_columns'] = numeric_cols_to_scale
            
            if verbose:
                print(f"\n⚖️  Scaled {len(numeric_cols_to_scale)} numeric columns using {scaling_method} scaling")
    
    # =========================================================================
    # Final info
    # =========================================================================
    preprocessing_info['final_shape'] = encoded_df.shape
    
    if verbose:
        print(f"\n✅ Final data shape: {encoded_df.shape}")
        print("=" * 60)
        print("PREPROCESSING COMPLETE")
        print("=" * 60)
    
    return encoded_df, target, preprocessing_info


def analyze_data(data: pd.DataFrame) -> dict:
    """
    Perform quick exploratory analysis on the data.
    
    Parameters:
    -----------
    data : pd.DataFrame
        Input dataframe to analyze
        
    Returns:
    --------
    dict: Analysis results
    """
    analysis = {
        'shape': data.shape,
        'columns': data.columns.tolist(),
        'dtypes': data.dtypes.to_dict(),
        'missing_values': data.isnull().sum().to_dict(),
        'duplicates': data.duplicated().sum(),
        'numeric_stats': data.describe().to_dict() if not data.select_dtypes(include=[np.number]).empty else {},
        'categorical_unique': {col: data[col].nunique() for col in data.select_dtypes(include=['object']).columns}
    }
    
    print("\n" + "=" * 60)
    print("DATA ANALYSIS REPORT")
    print("=" * 60)
    print(f"\n📊 Shape: {analysis['shape']}")
    print(f"\n📋 Columns: {analysis['columns']}")
    print(f"\n❌ Missing Values:\n{pd.Series(analysis['missing_values'])}")
    print(f"\n🔄 Duplicate Rows: {analysis['duplicates']}")
    print(f"\n📝 Unique values in categorical columns:\n{pd.Series(analysis['categorical_unique'])}")
    
    return analysis


# =============================================================================
# MAIN EXECUTION
# =============================================================================
if __name__ == "__main__":
    # Load data
    data = pd.read_csv('data/train/train.csv')
    
    print("\n" + "=" * 60)
    print("ORIGINAL DATA PREVIEW")
    print("=" * 60)
    print(data.head())
    print(f"\nData types:\n{data.dtypes}")
    
    # Analyze raw data
    analysis = analyze_data(data)
    
    # Preprocess data for ML
    processed_data, target, info = preprocess_data(
        data=data,
        target_column='Sales',  # Target variable for prediction
        scaling_method='standard',  # 'standard', 'minmax', or 'none'
        encoding_method='label',  # 'onehot' or 'label' (label is more memory efficient)
        drop_columns=['Row ID', 'Order ID', 'Customer ID', 'Product ID', 'Customer Name', 'Product Name'],  # IDs and names not useful for ML
        date_columns=['Order Date', 'Ship Date'],  # Extract features from dates
        handle_missing='fill',  # 'drop' or 'fill'
        verbose=True
    )
    
    print("\n" + "=" * 60)
    print("PROCESSED DATA PREVIEW")
    print("=" * 60)
    print(processed_data.head())
    print(f"\nProcessed data shape: {processed_data.shape}")
    print(f"Target shape: {target.shape if target is not None else 'N/A'}")
    
    # Data is now ready for analysis and ML models!
