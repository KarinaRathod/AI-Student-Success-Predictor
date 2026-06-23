# 🎓 AI Student Success Predictor

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30.0-FF4B4B?logo=streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3.2-F7931E?logo=scikit-learn&logoColor=white)
![Machine Learning](https://img.shields.io/badge/AI%2FML-Predictive%20Modeling-success)

An enterprise-grade, interactive Machine Learning web application designed to forecast student academic performance based on demographic and behavioral metrics. Built with a focus on production-ready architecture, graceful error handling, and explainable AI insights.

## 🚀 Overview

The **AI Student Success Predictor** leverages historical student data to predict final CGPA scores. Beyond simple predictions, the application provides actionable insights and feature importance visualizations, enabling educators and students to identify the key habits (like sleep, attendance, and study hours) that drive academic excellence.

## ✨ Key Features

* **Real-time Inference:** Adjust student habits via sliders and instantly see the forecasted impact on final grades.
* **Actionable Insights:** Automated, rules-based recommendations tailored to the specific inputs (e.g., highlighting attendance risks).
* **Feature Importance:** Visualizes the weight of each input variable using Matplotlib, demystifying the model's decision-making process.
* **Production-Ready Architecture:** Implements `@st.cache_resource` for optimized memory management, rigorous error handling for missing assets, and structured logging.

## 🛠️ Tech Stack

* **Frontend/UI:** Streamlit
* **Data Manipulation:** Pandas, NumPy
* **Machine Learning:** Scikit-Learn (Model & Encoders)
* **Visualization:** Matplotlib
* **Serialization:** Joblib

## ⚙️ Local Setup & Installation

### Prerequisites
Ensure you have Python 3.10+ installed. It is highly recommended to use an Anaconda environment to manage dependencies efficiently.

### 1. Clone the repository
```bash
git clone [https://github.com/yourusername/student-success-ai.git](https://github.com/yourusername/student-success-ai.git)
cd student-success-ai
2. Set up the environment
Create a virtual environment and install the required packages:

Using standard pip:

Bash
pip install -r requirements.txt
Using conda (Recommended for Windows):

Bash
conda create -n student_ai python=3.12 -y
conda activate student_ai
pip install -r requirements.txt
3. Run the Application
Launch the Streamlit server:

Bash
streamlit run app.py
