# House Price Prediction using Linear Regression

## Project Overview
This project focuses on predicting house prices using Linear Regression and the California Housing Dataset. It uses various housing-related features to estimate the median house value.

The project includes data exploration, preprocessing, model development, evaluation, and an interactive web application built using Streamlit.

## Objectives
- Understand and explore the California Housing Dataset.
- Perform data preprocessing and feature scaling.
- Implement a Linear Regression model.
- Evaluate model performance using standard regression metrics.
- Develop an interactive application for house price prediction.

## Dataset
**Dataset:** California Housing Dataset

- Total records: 20,640
- Total columns: 9
- Input features: 8
- Target variable: `MedHouseVal`

The dataset includes information such as median income, house age, average rooms, population, occupancy, latitude, and longitude.

**Dataset Source:** [California Housing Dataset – Scikit-learn](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset)

*Note: The target variable is expressed in units of $100,000.*

## Technologies Used
- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Jupyter Notebook
- Streamlit

## Project Workflow
1. Data Collection
2. Data Exploration and Visualization
3. Data Preprocessing
4. Train-Test Split
5. Feature Scaling
6. Linear Regression Model Implementation using NumPy
7. Model Prediction
8. Model Evaluation
9. Model Saving
10. Streamlit Application Development

## Model Evaluation
The model was evaluated using Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and R-squared (R²).

| Evaluation Metric | Result |
|---|---:|
| MAE | 0.5332 |
| RMSE | 0.7456 |
| R² Score | 0.5758 |

The model explains approximately 57.58% of the variation in the test dataset's house values.

## Project Structure

```text
House-Price-Prediction/
│
├── data/
│   └── california_housing.csv
│
├── graphs/
│   ├── 01_house_value_distribution.png
│   ├── 02_correlation_heatmap.png
│   ├── 03_actual_vs_predicted.png
│   ├── 04_residual_analysis.png
│   └── 05_income_vs_house_value.png
│
├── model/
│   ├── linear_regression_model.npz
│   ├── linear_regression_model.pkl
│   └── evaluation_results.csv
│
├── task1_ml_linear_regression.ipynb
├── app.py
├── Project_Report.pdf
├── Project_Presentation.pptx
├── requirements.txt
└── README.md
```

## How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/House-Price-Prediction.git
```

### 2. Navigate to the Project Folder

```bash
cd House-Price-Prediction
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
python -m streamlit run app.py
```

The application will open in your browser. Enter the required housing details and click the **Predict** button to view the estimated house price.

## Limitations
- The model uses a basic Linear Regression approach.
- Its performance depends on the available dataset and selected features.
- The dataset target values are capped, which limits predictions for higher-priced properties.
- The model may not capture complex relationships between housing features.

## Future Improvements
- Experiment with advanced regression algorithms.
- Improve feature selection and engineering.
- Perform hyperparameter tuning where applicable.
- Improve prediction performance using additional relevant data.

## Conclusion
This project demonstrates the implementation of a Linear Regression model for house price prediction. It covers the complete machine learning workflow, from data exploration and preprocessing to model evaluation and deployment through Streamlit.

The project provides practical experience in applying machine learning concepts to a real-world prediction problem.
