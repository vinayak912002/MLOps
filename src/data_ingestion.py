import pandas as pd
from zenml import step
from zenml.logger import get_logger

logger = get_logger(__name__)

@step
def load_data(data_path: str = "data/creditcard.csv") -> pd.DataFrame:
    """Loads data from a given path."""
    try:
        logger.info(f"Loading data from {data_path}")
        # Reads the actual CSV dataset downloaded from Kaggle
        df = pd.read_csv(data_path)
        return df
    except Exception as e:
        logger.error(f"Error loading data: {e}")
        raise e

@step
def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validates the schema and handles missing values."""
    logger.info("Validating data")
    if df.isnull().values.any():
        logger.warning("Found null values, dropping them.")
        df = df.dropna()
    
    if "Class" not in df.columns:
        raise ValueError("Missing 'Class' column in dataset.")
    
    return df
