import pytest

from usedcar.data import load_modelling_frame


@pytest.fixture(scope="session")
def frame():
    return load_modelling_frame()


@pytest.fixture(scope="session")
def sample(frame):
    """Small deterministic subset for fast tests."""
    return frame.sample(n=400, random_state=0).reset_index(drop=True)


@pytest.fixture(scope="session")
def X_y(sample):
    y = sample["price"].to_numpy(dtype=float)
    X = sample.drop(columns=["price"])
    return X, y


@pytest.fixture()
def raw_row():
    return {
        "S.No.": 0, "Name": "Maruti Wagon R LXI CNG", "Location": "Mumbai", "Year": 2010,
        "Kilometers_Driven": 72000, "Fuel_Type": "CNG", "Transmission": "Manual",
        "Owner_Type": "First", "Mileage": "26.6 km/kg", "Engine": "998 CC",
        "Power": "58.16 bhp", "Seats": 5.0, "New_Price": "3.0 Lakh", "Price": 1.75,
    }
