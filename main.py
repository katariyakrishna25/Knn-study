
from fastapi import FastAPI
from pydantic import BaseModel
import joblib

app = FastAPI()

model = joblib.load("knn.pkl")

scaler = joblib.load("Scaler.pkl")

class Result(BaseModel):
    StudyHours : float


@app.get("/")
def home():
    return{"message":"server is running."}
    
@app.post("/predict")
def datainsert(ds: Result):
    data = [[ds.StudyHours]]

    student = scaler.transform(data)

    probability = model.predict_proba(student)
    pass_probability = probability[0][1]

    if pass_probability >= 0.5:
        result = "pass"
    else:
        result = "fail"

    return {
        "StudyHours": ds.StudyHours,
        "probability": round(float(pass_probability), 2),
        "Result": result,
    }