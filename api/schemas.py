"""Request/response schemas. The allowed category values are checked against the
loaded models' encoders at startup (api.main.check_schema_matches_model)."""
from typing import Literal, Optional, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator

Job = Literal["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
              "self-employed", "services", "student", "technician", "unemployed"]
Marital = Literal["divorced", "married", "single"]
Education = Literal["primary", "secondary", "tertiary"]
YesNo = Literal["no", "yes"]
Contact = Literal["cellular", "telephone"]
Month = Literal["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
Poutcome = Literal["failure", "other", "success"]

ALLOWED_CATEGORIES = {
    "job": Job, "marital": Marital, "education": Education, "default": YesNo,
    "housing": YesNo, "loan": YesNo, "contact": Contact, "month": Month, "poutcome": Poutcome,
}
ALLOWED_CATEGORIES = {k: set(get_args(v)) for k, v in ALLOWED_CATEGORIES.items()}

EXAMPLE_CLIENT = {
    "age": 41, "job": "management", "marital": "married", "education": "tertiary",
    "default": "no", "balance": 1200, "housing": "yes", "loan": "no", "contact": "cellular",
    "day_of_week": 14, "month": "may", "duration": 180, "campaign": 2, "pdays": -1,
    "previous": 0, "poutcome": None,
}


class ClientFeatures(BaseModel):
    """The 16 raw features of one client. Categorical fields are optional: null or
    omitted = missing ("unknown" in the original data)."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [EXAMPLE_CLIENT]})

    age: int = Field(ge=18, le=100)
    job: Optional[Job] = None
    marital: Optional[Marital] = None
    education: Optional[Education] = None
    default: Optional[YesNo] = Field(None, description="has credit in default?")
    balance: float = Field(description="average yearly balance (euros)")
    housing: Optional[YesNo] = Field(None, description="has a housing loan?")
    loan: Optional[YesNo] = Field(None, description="has a personal loan?")
    contact: Optional[Contact] = None
    day_of_week: int = Field(ge=1, le=31, description="DAY OF MONTH of the last contact (1-31)")
    month: Optional[Month] = Field(None, description="month of the last contact")
    duration: Optional[float] = Field(
        None, ge=0,
        description="last call duration in seconds. Required for model=leaky, ignored for "
                    "model=champion. Known only AFTER the call: this is the leak.")
    campaign: int = Field(ge=1, description="number of contacts in this campaign")
    pdays: int = Field(ge=-1, description="days since last contact in a previous campaign; -1 = never")
    previous: int = Field(ge=0, description="number of contacts before this campaign")
    poutcome: Optional[Poutcome] = Field(None, description="outcome of the previous campaign")

    @field_validator("pdays")
    @classmethod
    def pdays_not_zero(cls, v: int) -> int:
        if v == 0:
            raise ValueError("pdays is -1 (never contacted) or >= 1")
        return v


class ModelRef(BaseModel):
    alias: str
    version: int


class PredictResponse(BaseModel):
    probability: float = Field(description="P(client subscribes a term deposit)")
    model: ModelRef


class ImportanceItem(BaseModel):
    feature: str
    importance_mean: float
    importance_std: float
    rank: int


class IceCurve(BaseModel):
    feature: str
    kind: Literal["numeric", "categorical"]
    grid: list[float | str] = Field(description="feature values; categorical missing = 'missing'")
    probability: list[float] = Field(description="predicted P(y=1) for THIS client at each grid value")
    client_value: float | str = Field(description="the client's own value (marked on the curve)")
    client_index: int = Field(description="index of the client's own value in grid")
    client_probability: float = Field(description="probability[client_index]; equals the prediction")


class ExplainResponse(PredictResponse):
    ice: list[IceCurve]
    global_importance_top5: list[ImportanceItem]
    computation_time_ms: float = Field(description="time to compute the ICE curves only")
    total_time_ms: float = Field(description="time inside the endpoint: input prep, prediction, "
                                             "explanation and response building")


class ModelInfo(BaseModel):
    alias: str
    version: int
    run_id: str
    includes_duration: bool
    test_auc: float
    test_auc_ci: list[float]
    features: list[str]
    ice_features: list[str]
    permutation_importance_top10: list[ImportanceItem]
