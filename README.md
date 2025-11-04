# Wine Quality Prediction Lab Documentation

This documentation provides a step-by-step guide to a data science lab focused on predicting wine quality using Python. The lab covers data preprocessing, model training, model registration, batch inference, and real-time inference using MLflow and various machine learning libraries.

## Prerequisites

Before starting the lab, ensure that you have the following:

- Python environment set up with required libraries installed (mlflow, scikit-learn, pandas, numpy, seaborn, matplotlib, xgboost, hyperopt, pyspark, cloudpickle).
- Dataset: You will need the `wine_sklearn.csv` file, which contains the sklearn wine recognition dataset with 178 samples and 13 features.

## Step 1: Importing Data

In this step, we load the sklearn wine recognition dataset using the Pandas library.

```python
import pandas as pd

# Load the sklearn wine recognition dataset
data = pd.read_csv("data/wine_sklearn.csv")
```

### Explanation:
The sklearn wine dataset contains 178 samples with 13 features (alcohol, malic_acid, ash, alcalinity_of_ash, magnesium, total_phenols, flavanoids, nonflavanoid_phenols, proanthocyanins, color_intensity, hue, od280/od315_of_diluted_wines, proline) and a target variable 'quality' with 3 classes (0, 1, 2).

## Step 2: Exploring Data

In this step, we'll explore the wine dataset by examining the first few rows and dataset information.

### Code:

```python
data.head()
data.info()
```

This will show you the structure of the dataset, including column names, data types, and the first few rows.

## Step 3: Data Preprocessing

In this step, we'll perform data preprocessing tasks to prepare the wine dataset for model training.

### Column Name Cleaning

We check for and clean column names by removing spaces (though the wine_sklearn.csv dataset already has clean column names).

### Code:

```python
# Check for spaces in column names and clean them if needed
# Note: The wine_sklearn.csv dataset already has clean column names with underscores
# This step is included for consistency with the README instructions
if any(' ' in col for col in data.columns):
    data.rename(columns=lambda x: x.replace(' ', '_'), inplace=True)
    print("Column names cleaned (spaces replaced with underscores)")
else:
    print("Column names are already clean (no spaces found)")
```

## Step 4: Data Visualization

In this step, we'll visualize the distribution of the 'quality' variable in the wine dataset.

### Code:

```python
import seaborn as sns
import matplotlib.pyplot as plt

sns.histplot(data.quality, kde=False)
plt.show()
```

### Note:
We use `sns.histplot()` instead of the deprecated `sns.distplot()` function.

## Step 5: Define High-Quality Wines

In this step, we'll define what constitutes a "high-quality" wine based on the quality class. The sklearn wine dataset has 3 classes (0, 1, 2). We define class 2 as high quality.

### Code:

```python
# Convert 3-class classification to binary: class 2 = high quality (1), others = low quality (0)
high_quality = (data.quality == 2).astype(int)
data.quality = high_quality
```

### Explanation:
We create a binary classification problem from the 3-class dataset.
- A wine is considered "high quality" if it belongs to class 2 (the highest class in the original dataset).
- We convert the quality column to binary: class 2 becomes 1 (high quality), classes 0 and 1 become 0 (low quality).
- The original 'quality' column is updated with these new binary values.

### Expected Output:
The data DataFrame will have a 'quality' column with binary values indicating whether each wine is of high quality (1) or not (0).

## Step 6: Exploratory Data Analysis (EDA)

In this step, we'll perform Exploratory Data Analysis (EDA) by creating box plots to identify potential predictors of wine quality.

### Code:

```python
import matplotlib.pyplot as plt

# Calculate grid dimensions based on number of features (excluding quality)
feature_cols = [col for col in data.columns if col != 'quality']
n_features = len(feature_cols)
n_cols = 4
n_rows = (n_features + n_cols - 1) // n_cols  # Ceiling division

f, axes = plt.subplots(n_rows, n_cols, figsize=(25, 5*n_rows))
axes = axes.flatten() if n_features > 1 else [axes]

for idx, col in enumerate(feature_cols):
    sns.boxplot(x=data.quality, y=data[col], ax=axes[idx])
    axes[idx].set_title(col)

# Hide unused subplots
for idx in range(n_features, len(axes)):
    axes[idx].set_visible(False)
  
plt.tight_layout()
plt.show()
```

### Explanation:
This code creates box plots for each feature to visualize the distribution differences between high-quality (1) and low-quality (0) wines. Features like alcohol, flavanoids, and proline may show differences between the quality classes and could be good predictors.

## Step 7: Checking for Missing Data

In this step, we'll check for missing data within the wine dataset.

### Code:

```python
data.isna().any()
```

This will return False for all columns if there are no missing values.

## Step 8: Data Splitting

In this step, we'll split the dataset into training, validation, and test sets to prepare for model training and evaluation.

### Code:

```python
from sklearn.model_selection import train_test_split

X = data.drop(["quality"], axis=1)
y = data.quality

# Split out the training data
X_train, X_rem, y_train, y_rem = train_test_split(X, y, train_size=0.6, random_state=123)

# Split the remaining data equally into validation and test
X_val, X_test, y_val, y_test = train_test_split(X_rem, y_rem, test_size=0.5, random_state=123)
```

### Explanation:
- 60% of the data is used for training
- 20% is used for validation (for hyperparameter tuning)
- 20% is used for testing (final evaluation)

## Step 9: Building a Baseline Model

In this step, we'll create a baseline model using a random forest classifier and log its performance using MLflow.

### Code:

```python
import mlflow
import mlflow.pyfunc
import mlflow.sklearn
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from mlflow.models.signature import infer_signature
from mlflow.utils.environment import _mlflow_conda_env
import cloudpickle
import time

# The predict method of sklearn's RandomForestClassifier returns a binary classification (0 or 1).
# The following code creates a wrapper function, SklearnModelWrapper, that uses 
# the predict_proba method to return the probability that the observation belongs to each class.

class SklearnModelWrapper(mlflow.pyfunc.PythonModel):
    def __init__(self, model):
        self.model = model

    def predict(self, context, model_input):
        return self.model.predict_proba(model_input)[:,1]

# mlflow.start_run creates a new MLflow run to track the performance of this model. 
# Within the context, you call mlflow.log_param to keep track of the parameters used, and
# mlflow.log_metric to record metrics like accuracy.

with mlflow.start_run(run_name='untuned_random_forest'):
    n_estimators = 10
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=np.random.RandomState(123))
    model.fit(X_train, y_train)

    # predict_proba returns [prob_negative, prob_positive], so slice the output with [:, 1]
    predictions_test = model.predict_proba(X_test)[:,1]
    auc_score = roc_auc_score(y_test, predictions_test)
    mlflow.log_param('n_estimators', n_estimators)
    # Use the area under the ROC curve as a metric.
    mlflow.log_metric('auc', auc_score)
    wrappedModel = SklearnModelWrapper(model)
    # Log the model with a signature that defines the schema of the model's inputs and outputs. 
    # When the model is deployed, this signature will be used to validate inputs.
    signature = infer_signature(X_train, wrappedModel.predict(None, X_train))

    # MLflow contains utilities to create a conda environment used to serve models.
    # The necessary dependencies are added to a conda.yaml file which is logged along with the model.
    conda_env =  _mlflow_conda_env(
            additional_conda_deps=None,
            additional_pip_deps=["cloudpickle=={}".format(cloudpickle.__version__), "scikit-learn=={}".format(sklearn.__version__)],
            additional_conda_channels=None,
        )
    mlflow.pyfunc.log_model(
                            artifact_path="random_forest_model",
                            python_model=wrappedModel,
                            conda_env=conda_env,
                            signature=signature,
                            input_example=X_train.head(3)
                        )
```

### Explanation:
We create a random forest classifier model using scikit-learn's RandomForestClassifier.
- The model is trained on the training data (X_train, y_train).
- We log various information using MLflow, including model parameters (n_estimators), the Area Under the ROC Curve (AUC) metric, and the model itself.
- A wrapper class SklearnModelWrapper is used to make predictions using predict_proba, which returns class probabilities.
- We also define a signature to validate inputs when the model is deployed.
- We include an input_example to help with signature inference and model validation.

### Expected Output:
Model training details and metrics (e.g., AUC) will be logged in the MLflow run. The trained model will be saved for future use.

## Step 10: Feature Importance Analysis

In this step, we analyze feature importance to identify which features have the most impact on predicting wine quality.

### Code:

```python
feature_importances = pd.DataFrame(model.feature_importances_, index=X_train.columns.tolist(), columns=['importance'])
feature_importances.sort_values('importance', ascending=False)
```

### Explanation:
We calculate the feature importances using the trained random forest classifier model.
- The model.feature_importances_ attribute provides the importance scores for each feature.
- We create a DataFrame feature_importances to display the importances along with feature names.
- Finally, we sort the DataFrame in descending order to identify the most important features.

### Expected Output:
The output will be a table showing the feature importances in descending order, with the most important features at the top. Features like alcohol, flavanoids, and proline are typically important in predicting quality.

## Step 11: Model Registration in MLflow Model Registry

In this step, we'll register the trained model in the MLflow Model Registry for version tracking and management.

### Code:

```python
run_id = mlflow.search_runs(filter_string='tags.mlflow.runName = "untuned_random_forest"').iloc[0].run_id
model_name = "wine_quality"
model_version = mlflow.register_model(f"runs:/{run_id}/random_forest_model", model_name)

# Registering the model takes a few seconds, so add a small delay
time.sleep(15)
```

### Explanation:
We retrieve the run ID of the MLflow run where the model was trained using mlflow.search_runs.
- We specify the desired model name, in this case, "wine_quality."
- We use mlflow.register_model to register the model in the Model Registry. The path to the model is constructed using the run ID.
- A delay is added to ensure the model registration process is completed.

### Expected Output:
The trained model will be registered in the MLflow Model Registry under the specified model name ("wine_quality").

### Note:
Model registration in the MLflow Model Registry allows for versioning and tracking of different model versions. It's a crucial step for managing and deploying machine learning models in a production environment.

## Step 12: Transitioning Model Version to Production

In this step, we'll transition the newly registered model version to the "Production" stage in the MLflow Model Registry.

### Code:

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()

# Transition model version to Production stage
# Note: This function is deprecated in MLflow 2.9.0+ but still works
client.transition_model_version_stage(
  name=model_name,
  version=model_version.version,
  stage="Production",
)
```

### Explanation:
We use the MlflowClient to interact with the MLflow Tracking Server programmatically.
- The client.transition_model_version_stage method is used to transition the model version to the "Production" stage.
- Note: Model registry stages are deprecated in MLflow 2.9.0+, but the functionality still works.

### Expected Output:
The model version will be moved to the "Production" stage in the MLflow Model Registry.

### Note:
Transitioning a model version to "Production" indicates that it is ready for use in a production environment. You can now refer to the model using the path "models:/wine_quality/production." This step is crucial for managing the deployment of machine learning models.

## Step 13: Model Inference and Evaluation

In this step, we'll load the production version of the model from the MLflow Model Registry and perform batch inference and evaluation.

### Code:

```python
model = mlflow.pyfunc.load_model(f"models:/{model_name}/production")

# Sanity-check: This should match the AUC logged by MLflow
print(f'AUC: {roc_auc_score(y_test, model.predict(X_test))}')
```

### Explanation:
We load the production version of the model from the MLflow Model Registry using mlflow.pyfunc.load_model.
- We perform batch inference on the test data (X_test) using the loaded model.
- We calculate and print the Area Under the ROC Curve (AUC) score to assess the model's performance.

### Expected Output:
The AUC score will be printed, providing an evaluation of the model's performance on the test data.

### Note:
Loading the production model version allows us to make predictions on new data. The AUC score is used here as an example metric for model evaluation.

## Step 14: Batch Inference with the Deployed Model

In this step, we'll perform batch inference using the deployed model. We can use either Spark UDF for large-scale processing or pandas for smaller datasets.

### Code (Option 1: Using Pandas - Recommended for small datasets):

```python
# Perform batch inference on pandas DataFrame (simpler for small datasets)
print("Performing batch inference on test set...")
batch_predictions = model.predict(X_test)
print(f"Batch predictions shape: {batch_predictions.shape}")
print(f"First 5 predictions: {batch_predictions[:5]}")
```

### Code (Option 2: Using Spark UDF for large-scale processing):

```python
import mlflow.pyfunc
from pyspark.sql import SparkSession

# Create or retrieve a Spark session
spark = SparkSession.builder \
    .appName("MLflow Integration") \
    .config("spark.some.config.option", "config-value") \
    .getOrCreate()

# Create Spark UDF for batch inference
# Note: Using env_manager="local" is faster but may have environment differences
# For production, consider using env_manager="conda" for exact environment matching
apply_model_udf = mlflow.pyfunc.spark_udf(spark, f"models:/{model_name}/production", env_manager="local")

# For batch inference with Spark, you can read data from a CSV file or Delta table
# Example: new_data = spark.read.format("csv").option("header", "true").load("data/wine_sklearn.csv")

# Apply the model to the new data
# predictions = new_data.withColumn("prediction", apply_model_udf(*new_data.columns))
```

### Explanation:
- Option 1: For smaller datasets, using pandas directly is simpler and more straightforward.
- Option 2: For large-scale batch processing, we use mlflow.pyfunc.spark_udf to create a Spark User-Defined Function (UDF) that applies the deployed production model to the input data.
- The UDF can be applied to Spark DataFrames to make predictions at scale.

### Note:
Batch inference is the process of using a trained machine learning model to make predictions on a batch of data. Choose the appropriate method based on your data size and infrastructure.

## Step 15: XGBoost Hyperparameter Tuning (Optional)

This step demonstrates how to train a more accurate model using XGBoost with hyperparameter optimization.

### Code:

```python
# hyperopt library imports for defining and executing hyperparameter optimization
from hyperopt import fmin, tpe, hp, SparkTrials, Trials, STATUS_OK  
from hyperopt.pyll import scope  
from math import exp  
import mlflow.xgboost  
import numpy as np  
import xgboost as xgb  
from sklearn.metrics import roc_auc_score

# search_space dictionary defines the range and distribution of hyperparameters
search_space = {
  'max_depth': scope.int(hp.quniform('max_depth', 4, 100, 1)),
  'learning_rate': hp.loguniform('learning_rate', -3, 0),
  'reg_alpha': hp.loguniform('reg_alpha', -5, -1),
  'reg_lambda': hp.loguniform('reg_lambda', -6, -1),
  'min_child_weight': hp.loguniform('min_child_weight', -1, 3),
  'objective': 'binary:logistic',
  'seed': 123,
}

def train_model(params):
    # With MLflow autologging, hyperparameters and the trained model are automatically logged
    mlflow.xgboost.autolog()
    with mlflow.start_run(nested=True):
        train = xgb.DMatrix(data=X_train, label=y_train)
        validation = xgb.DMatrix(data=X_val, label=y_val)
        booster = xgb.train(params=params, dtrain=train, num_boost_round=1000,
                            evals=[(validation, "validation")], early_stopping_rounds=50)
        validation_predictions = booster.predict(validation)
        auc_score = roc_auc_score(y_val, validation_predictions)
        mlflow.log_metric('auc', auc_score)

        signature = infer_signature(X_train, booster.predict(train))
        mlflow.xgboost.log_model(booster, "model", signature=signature)

        return {'status': STATUS_OK, 'loss': -1*auc_score, 'booster': booster.attributes()}

# Setup Spark for parallel hyperparameter tuning
from pyspark import SparkContext, SparkConf

# Get or create SparkContext (handles existing SparkContext gracefully)
try:
    sc = SparkContext._active_spark_context
    if sc is None:
        raise AttributeError("No active SparkContext")
    print("Using existing SparkContext")
except (AttributeError, ValueError):
    conf_spark = SparkConf().set("spark.driver.host", "127.0.0.1")
    sc = SparkContext(conf=conf_spark)
    print("Created new SparkContext")

# Run hyperparameter optimization
spark_trials = SparkTrials(parallelism=10)

with mlflow.start_run(run_name='xgboost_models'):
    best_params = fmin(
        fn=train_model, 
        space=search_space, 
        algo=tpe.suggest,
        max_evals=96,
        trials=spark_trials,
    )

# Find the best run
best_run = mlflow.search_runs(order_by=['metrics.auc DESC']).iloc[0]
print(f'AUC of Best Run: {best_run["metrics.auc"]}')
```

### Explanation:
This step uses XGBoost with hyperparameter optimization using Hyperopt and SparkTrials for parallel execution. The best model can then be registered and promoted to production.

## Step 16: Serving the Model for Real-Time Inference

In this step, we'll serve the model to enable real-time inference using MLflow's model serving capabilities.

### Code (Command Line):

```bash
# Serve the model using the MLflow Model Serving
# Note: Use port 5002 if port 5001 is occupied by MLflow UI
mlflow models serve --env-manager=local -m models:/wine_quality/production -h 127.0.0.1 -p 5002
```

### Explanation:
We use the mlflow models serve command to start serving the model.

```bash
-m models:/wine_quality/production specifies the model to be served
-h 127.0.0.1 specifies the host on which the model will be served
-p 5002 specifies the port (use 5002 if 5001 is occupied by MLflow UI)
--env-manager=local uses the local Python environment (faster startup)
```

### Expected Output:
The model will be served and ready to accept real-time inference requests at `http://127.0.0.1:5002/invocations`.

### Note:
- Serving a model allows you to make real-time predictions by sending requests to the model's API endpoint.
- Ensure that the MLflow Model Server is correctly configured and running before serving the model.
- If port 5001 is already in use (e.g., by MLflow UI), use port 5002 or another available port.
- Real-time serving is useful for integrating machine learning models into production systems, applications, or APIs.

## Step 17: Performing Real-Time Inference with the Deployed Model

In this step, we'll perform real-time inference by sending requests to the deployed model's API endpoint.

### Code (Python):

```python
import requests
import json

# MLflow model serving endpoint
# Note: If port 5001 is occupied by MLflow UI, the model server may run on port 5002
base_url = 'http://127.0.0.1:5002'  # Adjust if your server uses a different port
invocations_url = f'{base_url}/invocations'
health_url = f'{base_url}/health'

# First, check if the server is running
print("Checking if model server is running...")
try:
    health_response = requests.get(health_url, timeout=2)
    if health_response.status_code == 200:
        print("✓ Model server is running and healthy")
    else:
        print(f"⚠ Health check returned status {health_response.status_code}")
except requests.exceptions.ConnectionError:
    print("✗ Cannot connect to model server. Make sure it's running:")
    print("  mlflow models serve --env-manager=local -m models:/wine_quality/production -h 127.0.0.1 -p 5002")
    raise
except Exception as e:
    print(f"⚠ Health check failed: {e}")
    print("Continuing anyway...")

# Prepare test sample
test_sample = X_test.head(5)

# Try dataframe_records format first (more commonly used)
print("Trying dataframe_records format...")
data_dict_records = {"dataframe_records": test_sample.to_dict(orient='records')}

response = requests.post(
    invocations_url, 
    json=data_dict_records, 
    headers={"Content-Type": "application/json"},
    timeout=5
)

# If dataframe_records fails, try dataframe_split format
if response.status_code != 200:
    print(f"dataframe_records format failed (Status: {response.status_code}), trying dataframe_split...")
    data_dict_split = {"dataframe_split": test_sample.to_dict(orient='split')}
    response = requests.post(
        invocations_url, 
        json=data_dict_split, 
        headers={"Content-Type": "application/json"},
        timeout=5
    )
    data_format = "dataframe_split"
else:
    data_format = "dataframe_records"

if response.status_code == 200:
    predictions = response.json()
    print(f"✓ Model server is running successfully!")
    print(f"✓ Using {data_format} format")
    print(f"✓ Received {len(predictions)} predictions for 5 samples")
    print(f"Predictions: {predictions}")
    
    # Now send predictions for all test samples
    print("\nPerforming batch inference on all test samples...")
    if data_format == "dataframe_records":
        full_data_dict = {"dataframe_records": X_test.to_dict(orient='records')}
    else:
        full_data_dict = {"dataframe_split": X_test.to_dict(orient='split')}
    
    full_response = requests.post(
        invocations_url, 
        json=full_data_dict, 
        headers={"Content-Type": "application/json"},
        timeout=30
    )
    
    if full_response.status_code == 200:
        all_predictions = full_response.json()
        print(f"\n✓ Total predictions received: {len(all_predictions)}")
        print(f"First 5 predictions: {all_predictions[:5]}")
        print(f"Last 5 predictions: {all_predictions[-5:]}")
    else:
        print(f"Error processing full dataset: Status code {full_response.status_code}")
        print(f"Response: {full_response.text[:500]}")
else:
    print(f"✗ Model server responded with error: Status code {response.status_code}")
    print(f"Response: {response.text[:500]}")
```

### Code (Using curl):

```bash
curl -X POST http://127.0.0.1:5002/invocations \
     -H "Content-Type: application/json" \
     -d '{"dataframe_records": [{"alcohol":14.02,"malic_acid":1.68,"ash":2.21,"alcalinity_of_ash":16.0,"magnesium":96.0,"total_phenols":2.65,"flavanoids":2.33,"nonflavanoid_phenols":0.26,"proanthocyanins":1.98,"color_intensity":4.7,"hue":1.04,"od280/od315_of_diluted_wines":3.59,"proline":1035.0}]}'
```

### Explanation:
We use the requests library to send a POST request to the deployed model's API endpoint.
- First, we check the server health using the `/health` endpoint.
- We try `dataframe_records` format first (more commonly used), and fall back to `dataframe_split` if needed.
- The URL should be set to the correct endpoint where the model is served (default: `http://127.0.0.1:5002/invocations`).
- We prepare the input data in the desired format and send it as JSON in the request.
- The response contains the model's predictions, which we extract using response.json().

### Expected Output:
The output will be the model's predictions for the input data sent in the request.

### Note:
- Real-time inference allows you to use the deployed model to make predictions on new data as it becomes available.
- Ensure that the model serving endpoint is running and accessible before making real-time inference requests.
- The code automatically tries both `dataframe_records` and `dataframe_split` formats to ensure compatibility.
- Replace the endpoint URL with the actual URL where your model is served.

## Step 18: Cleaning Up and Conclusion

In this final step, we'll wrap up the lab and perform any necessary clean-up tasks.

### Clean-Up Tasks:

- **Stop the Model Serving**: If you've started the model serving process, make sure to stop it when you're done with real-time inference. You can do this by:
  ```bash
  pkill -f "mlflow models serve"
  ```

- **Stop Spark Context**: If you've created a SparkContext, you may want to stop it:
  ```python
  sc.stop()
  ```

- **Close Resources**: Ensure that any resources or connections used during the lab are properly closed or released.

- **Save Documentation**: Save this lab documentation for future reference or sharing with others.

### Conclusion:

In this lab, we've covered various aspects of the machine learning lifecycle, including:

- **Data Preparation**: Loading and preprocessing the sklearn wine dataset, converting multi-class to binary classification
- **Exploratory Data Analysis**: Visualizing data distributions and feature relationships
- **Model Training**: Building baseline models with Random Forest and advanced models with XGBoost
- **Model Tracking**: Using MLflow to log parameters, metrics, and models
- **Model Registry**: Registering and versioning models in MLflow Model Registry
- **Model Deployment**: Transitioning models to production stage
- **Batch Inference**: Making predictions on batches of data using pandas or Spark
- **Real-Time Inference**: Serving models via REST API and making real-time predictions

### Key Takeaways:

- Data preparation is essential for training and evaluating machine learning models. Cleaning, transforming, and splitting the data are crucial steps.
- Model training involves selecting an appropriate algorithm, training the model, and evaluating its performance using relevant metrics.
- Model deployment involves registering the model, transitioning it to the production stage, and serving it for real-time inference.
- Real-time inference allows you to use the deployed model to make predictions on new data as it arrives.
- MLflow provides comprehensive tools for experiment tracking, model registry, and model serving.

By following these steps, you can effectively develop and deploy machine learning models for various applications.

### Troubleshooting:

1. **Port Conflicts**: If port 5001 is occupied, use port 5002 or another available port for model serving.
2. **SparkContext Errors**: If you get "Cannot run multiple SparkContexts" error, the code now handles this gracefully by checking for existing SparkContext.
3. **Model Serving 404 Errors**: Ensure the model server is running and check the correct port and endpoint path.
4. **Data Format Issues**: The code automatically tries both `dataframe_records` and `dataframe_split` formats for compatibility.

Thank you for completing this lab!
