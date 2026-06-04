from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
import joblib

texts = [
    "i love this", "this is great", "absolutely fantastic", "so happy with it",
    "best thing ever", "really enjoyed it", "wonderful experience", "highly recommend",
    "i hate this", "this is terrible", "absolutely awful", "so disappointed",
    "worst thing ever", "really annoyed", "horrible experience", "do not recommend",
]
labels = [1,1,1,1,1,1,1,1, 0,0,0,0,0,0,0,0]  

model = make_pipeline(TfidfVectorizer(), LogisticRegression())
model.fit(texts, labels)
joblib.dump(model, "model.joblib")
print("Saved model.joblib")

print(model.predict(["i really love it"]))  
print(model.predict(["this is awful"]))     