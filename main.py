import pandas as pd
import numpy as np
import altair as alt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.svm import SVC


df = pd.read_csv("Iris.csv").drop("Id", axis=1)
X = df.drop("Species", axis=1)
y = df["Species"]

X_train, X_test, y_train, y_test = train_test_split(X,y, random_state= 42, shuffle= True, test_size= 0.2)

rf = RandomForestClassifier(
    criterion="entropy",
    random_state=42
)

rf.fit(X_train,y_train)

y_predict_rf = rf.predict(X_test)

report_rf = classification_report(y_test, y_predict_rf)


importance_rf = rf.feature_importances_

importance_rf_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': importance_rf
}).sort_values('Importance', ascending=False)

svc = SVC()

svc.fit(X_train, y_train)

y_predict_svc = svc.predict(X_test)

report_svc = classification_report(y_test, y_predict_svc)

chart_feature_importance = alt.Chart(importance_rf_df).mark_bar().encode(
    x=alt.X('Feature:N', sort='-y'),
    y=alt.Y('Importance:Q', title="Relative Importance"),
    color=alt.Color('Feature:N', legend=None),
    tooltip=['Feature', 'Importance']
).properties(
    title='Random Forest Feature Importances',
    width=400,
    height=300
)

chart_sepal_length_width = alt.Chart(df).mark_point().encode(
    x=alt.X("SepalLengthCm:Q", scale=alt.Scale(domainMin=min(df["SepalLengthCm"]) - df["SepalLengthCm"].std()/2, domainMax=max(df["SepalLengthCm"]) + df["SepalLengthCm"].std()/2)),
    y=alt.Y("SepalWidthCm:Q"),
    color="Species",
    tooltip=["SepalLengthCm", "SepalWidthCm", "Species"],
    
)

chart_petal_length_width = alt.Chart(df).mark_point().encode(
    x=alt.X("PetalLengthCm:Q", scale=alt.Scale(domainMin=min(df["PetalLengthCm"]) - df["PetalLengthCm"].std()/2, domainMax=max(df["PetalLengthCm"]) + df["PetalLengthCm"].std()/2)),
    y=alt.Y("PetalWidthCm:Q"),
    color="Species",
    tooltip=["PetalLengthCm", "PetalWidthCm", "Species"],
    
)

combined = chart_feature_importance | chart_sepal_length_width | chart_petal_length_width 

combined.save('feature_importance.html')
s = '*' * 60
print(f"{report_rf}\n{s}\n {report_svc}")
