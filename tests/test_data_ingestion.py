import pandas as pd
from src.data_ingestion import validate_data

def test_validate_data_success():
    df = pd.DataFrame({
        "Time": [0.0],
        "V1": [-1.3],
        "Amount": [10.0],
        "Class": [0]
    })
    
    validated_df = validate_data.entrypoint(df)
    assert len(validated_df) == 1
    assert "Class" in validated_df.columns

def test_validate_data_missing_class():
    df = pd.DataFrame({
        "Time": [0.0],
        "V1": [-1.3],
        "Amount": [10.0]
    })
    
    try:
        validate_data.entrypoint(df)
        assert False, "Should have raised ValueError"
    except ValueError:
        pass

def test_validate_data_drops_nulls():
    df = pd.DataFrame({
        "Time": [0.0, None],
        "V1": [-1.3, 1.2],
        "Amount": [10.0, 20.0],
        "Class": [0, 1]
    })
    
    validated_df = validate_data.entrypoint(df)
    assert len(validated_df) == 1
