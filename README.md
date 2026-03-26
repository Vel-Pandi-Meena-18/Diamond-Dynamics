# Diamond-Dynamics

💎 Diamond Dynamics
🚀 Price Prediction & Market Segmentation using Machine Learning
🌟 Overview

Diamond Dynamics is an end-to-end Machine Learning project that predicts the price of diamonds in INR 💰 and classifies them into market segments 📊.

It combines:

🔍 Data Analysis
⚙️ Feature Engineering
🤖 Machine Learning
🌐 Streamlit Deployment
🎯 What This Project Does

✨ Predicts diamond price based on physical and quality attributes
✨ Segments diamonds into meaningful categories
✨ Provides an interactive UI for real-time predictions

🧠 ML Models Used
🔹 Regression Models
Linear Regression
Decision Tree
Random Forest
KNN
XGBoost ⭐ (Best Model)
Artificial Neural Network (ANN)

📊 Evaluation Metrics:

MAE
MSE
RMSE
R² Score
🔹 Clustering Model
K-Means Clustering

📌 Optimal clusters selected using:

Elbow Method
💎 Market Segments Identified
Cluster	Segment Name	Description
0	💎 Premium Heavy Diamonds	High carat, high price
1	💎 Affordable Small Diamonds	Low carat, budget-friendly
2	💎 Mid-range Balanced Diamonds	Medium carat and price
⚙️ Feature Engineering

🚀 Created powerful features to improve model performance:

📦 Volume = x × y × z
💰 Price per Carat = price / carat
📐 Dimension Ratio = (x + y) / (2 × z)
⚖️ Carat Category
Light (<0.5)
Medium (0.5–1.5)
Heavy (>1.5)
🌍 Converted price:
USD → INR
🧪 Feature Selection

✔ Used Random Forest Feature Importance

🔝 Top Features:

Carat
Volume
Width (y)
Price per Carat
🖥️ Streamlit App Features
💰 Price Prediction
Input:
Carat, x, y, z
Cut, Color, Clarity
Output:
Predicted Price in INR
📊 Market Segmentation
Uses same inputs
Output:
Cluster Number
Segment Name
📌 Extra Insights
Volume
Dimension Ratio
Carat Category
Encoded Values
📂 Project Structure
📦 Diamond-Dynamics
│
├── Diamondapp.py
├── diamond_price_model.pkl
├── diamond_cluster_model.pkl
├── scaler.pkl
├── cluster_scaler.pkl
├── dataset.csv
└── README.md
🚀 Run This Project Locally
1️⃣ Clone the repo
git clone https://github.com/your-username/diamond-dynamics.git
cd diamond-dynamics
2️⃣ Install dependencies
pip install -r requirements.txt
3️⃣ Run Streamlit App
streamlit run Diamondapp.py
📦 Requirements
Python
pandas
numpy
scikit-learn
xgboost
streamlit
joblib
📊 Results & Insights

✔ XGBoost achieved best performance
✔ Clear segmentation of diamond market
✔ Stable and scalable ML pipeline
✔ Fully working real-time app

🔥 Highlights

💡 End-to-end Data Science project
💡 Real-world business problem
💡 Model comparison & optimization
💡 Deployed interactive UI
💡 Clean and structured pipeline

🔮 Future Enhancements
🌐 Live currency conversion API
📊 Add visualization dashboards
☁️ Deploy on cloud (AWS / Streamlit Cloud)
🤖 Improve deep learning model
