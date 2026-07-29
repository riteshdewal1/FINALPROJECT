import os
import pandas as pd
import streamlit as st
from google import genai
from dotenv import load_dotenv 
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from streamlit_option_menu import option_menu

load_dotenv()
client =  genai.Client(api_key=os.getenv("GEMINI_API_KEY"))






with st.sidebar:
    st.markdown("<h1 style='text'-align:center'>♥</h1>",unsafe_allow_html=True)
    st.markdown("<h1 style='text'-align:center'>Heart Disease</h2>",unsafe_allow_html=True)
    st.caption("Dashboard")
    #pip install streamlit-option-menu
    select = option_menu(menu_title="Navigation",options=["Dashboard","Visulization","Prediction"],icons=["table","bar-chart","cpu"],default_index=0)
    
df = pd.read_csv("Dataset/heart.csv")

x = df.drop("target",axis=1)
y =df["target"]
x_train,x_test,y_train,y_test= train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)

scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

tree_model = DecisionTreeClassifier()
log_model = LogisticRegression()
forest_model = RandomForestClassifier()

tree_model.fit(x_train_scaled,y_train)
log_model.fit(x_train_scaled,y_train)
forest_model.fit(x_train_scaled,y_train)

tree_pred = tree_model.predict(x_test_scaled)
log_pred = log_model.predict(x_test_scaled)
forest_pred = forest_model.predict(x_test_scaled)

tree_acc = accuracy_score(y_test,tree_pred)
log_acc = accuracy_score(y_test,log_pred)
forest_acc = accuracy_score(y_test,forest_pred)

model_result = pd.DataFrame({
    "Model": ["Decision Tree", "Random Forest"],
    "Accuracy": [tree_acc, forest_acc]
})
best_model_name = model_result.loc[model_result["Accuracy"].idxmax()]["Model"]
best_model = {"Decision Tree": tree_model, "Random Forest": forest_model, "Logistic Regression": log_model}[best_model_name]

model_result = model_result.sort_values(by="Accuracy",ascending=False)

best_model_name = model_result.iloc[0]["Model"]
best_accuracy = model_result.iloc[0]["Accuracy"]



if select == "Dashboard":
    st.subheader("Model Coparision")
    st.dataframe(model_result,use_container_width=True)

    st.success(f"Best Model : {best_model_name}")
    st.info(f"Best Accuracy : {best_accuracy*100:.2f} %")

    c1,c2,c3 = st.columns(3)
    with c1:
        st.metric("Logistic",f"{log_acc*100:.2f} %")
    with c2:
        st.metric("Decison",f"{tree_acc*100:.2f} %")
    with c3:
        st.metric("Random",f"{forest_acc*100:.2f} %")
    st.divider()





# 2nd part
if select == "Visulization":
    st.subheader("Data Visualization")
    tab1,tab2,tab3 = st.tabs(["Distribution","Relationship","Heatmap"])
    with tab1:
        st.subheader("Distribution Graph")
        
        
        
        c1,c2=st.columns(2)
        with c1:
            st.subheader("Heart Disease Distribution")
            fig,ax = plt.subplots(figsize=(4,3))
            target = df["target"].value_counts()
            ax.bar(["Healthy","Disease",],target.values)
            st.pyplot(fig)
            with c2:
                st.subheader("Gender Distribution")
                fig,ax = plt.subplots(figsize=(4,3))
                gender = df["gender"].value_counts()
                ax.bar(["Male","Female"],gender.values)
                st.pyplot(fig)
            c3,c4 = st.columns(2)
            with c3:
                st.subheader("Age Distribution")
                fig,ax = plt.subplots(figsize=(4,3))
                ax.hist(df["chol"],bins=25)
                ax.set_xlabel("Age")
                st.pyplot(fig)
            with c4:
                st.subheader("Cholesterol Distribution")
                fig,ax = plt.subplots(figsize=(4,3))
                ax.hist(df["chol"],bins=25)
                ax.set_xlabel("Cholestreol")
                st.pyplot(fig)
    with tab2:
        st.subheader("Relationship Graph")
        c1,c2=st.columns(2)
        with c1:
            st.subheader("Age vs Cholestreol")
            fig,ax = plt.subplots(figsize=(4,3))
            ax.scatter(df["age"],df["chol"],alpha=0.8,c=df["age"],cmap="cool",s=7)
            ax.set_xlabel("Age")
            ax.set_ylabel("cholesterol")
            st.pyplot(fig)
    with c2:
        st.subheader("Blood Pressure vs Heart Rate")
        fig,ax = plt.subplots(figsize=(4,3))
        ax.scatter(df["trestbps"],df["thalachh"],alpha=0.8,c=df["trestbps"],cmap="ocean",s=7)
        ax.set_xlabel("Blood Pressure")
        ax.set_ylabel("Heart Rate")
        st.pyplot(fig)
        
    with tab3:
        st.subheader("Correlation Heatmap")
        fig,ax = plt.subplots(figsize=(8,5))
        heat = ax.imshow(df.corr(),cmap="coolwarm")
        ax.set_xticks(range(len(df.columns)))
        ax.set_xticklabels(df.columns,rotation=90,fontsize=10)
        ax.set_yticks(range(len(df.columns)))
        ax.set_yticklabels(df.columns,fontsize=10)
        plt.colorbar(heat)
        st.pyplot(fig)
        
    st.divider()
#part 3
if select == "Prediction":
    st.subheader("Heart Disease Predicition")
    c1,c2 = st.columns(2)
    with c1:
        age=st.number_input("Enter your age :") 
        gender = st.selectbox("Gender",[0,1], format_func=lambda x:"Female" if x==0 else "Male")
        CP = st.selectbox("Chest Pain",[0,1,2,3])
        trestbps = st.number_input("Resting blood pressure",80,250,120)
        chol = st.number_input("Cholestreol",100,600,200)
        fbs = st.selectbox("Fasting Blood Suguar",[0,1])
        restecg = st.selectbox("Resting Electrocardiograpic :",[0,1,2])
    with c2:
        thalachh = st.number_input("Maximum Heart Rate",60,220,150)
        exang =st.selectbox("Exercise :",[0,1],format_func=lambda x:"No" if x==0 else "Yes")
        oldpeak =st.number_input("Old peak :",0.0,10.0,1.0)
        slope = st.selectbox("Slope :",[0,1,2])
        ca = st.selectbox("Major vessel :",[0,1,2,3,4])
        thal = st.selectbox("Thalassemia :",[0,1,2,3])
        st.divider()
        if st.button("Predict",use_container_width=True):
            patient = pd.DataFrame([{
                
                "age":age,
                "gender":gender,
                "cp":cp,
                "trestbps":trestbps,
                "chol":chol,
                "fbs":fbs,
                "restecg":restecg,
                "thalachh":thalachh,
                "exang":exang,
                "oldpeak":oldpeak,
                "slope":slope,
                "ca":ca,
                "thal":thal
            }])
            if best_model_name =="Logistic Regression":
                result = log_model.predict(scaler.transform(patient))
            elif best_model_name =="Decision Tree":
                result = tree_model.predict(patient)
            else:
                result = forest_model.predict(patient)
            
            st.subheader("Prediction Result")
            if result[0]==1:
                st.error("High risk of heart disease")
            cp_map={
                0:"Typical Agina",
                1:"Atypical Agina",
                2:"Non-Anginal Pain",
                3:"Asymptomatic"
            }
            restecg_map={
                0:"Normal",
                1:"AT-T wave abnormality",
                2:"Left Venticular Hypertrophy"
            }
            slope_map={
                0:"Unsloping",
                1:"flat",
                2:"Downsloping"
            }
            thal_map={
                0:"Normal",
                1:"Fixed",
                2:"Revercible",
                3:"Unknown"
            }
            prompt = f"""
            yo are a experienced cardiologist.
            A patient heart disease prediction model classification this patient as HIGH RISK
            Age:{age}
            Gender:{"Male" if gender==1 else "Female"}
            Chest pain Type :{cp_map[cp]}
            Resting Blood pressure :{trestbps}
            cholesterol : {chol}
            Fasting Blood Sugar :{"High" if fbs==1 else "Normal"}
            Resting Electrocardiographic Results: {restecg_map[restecg]}
            Maximum Heart Rate :{thalachh}
            Exersise angina: {"Yes" if exang == 1 else "No"}
            old peak :{oldpeak}
            Slope :{slope_map[slope]}
            Major vessel :{ca}
            Thalassemia :{thal_map[thal]}
            
            Give response in this format.
            Risk analysis
            possible reasons
            Life Style Advise
            Diet instructions
            Doctor Recomandation
            keep response under 500 word. 
            also give patient summary in proper professional format.
            """
            
            st.subheader("Ai health suggestion")
            try:
                with st.spinner("Generating AI report...."):
                    response = client.models.generate_content (model="gemini-flash-latest",contents=prompt)
                st.markdown(response.text)
            except Exception:
                st.warning("AI Server is busy. this is by default suggestion")
                st.info("""
                    - contact with doctor
                    - monitor blood Pressure 
                    - reduce cholesterol
                    """)
        else: 
            st.success("Low risk of heart Disease")
            st.subheader("Ai Health Suggestion:")
            st.info(""""
                    - continue your daily routine
                    - regular exercise
                    - balanced your diet
                    - complete your 8 hrs sleep cycle
                    """)
 