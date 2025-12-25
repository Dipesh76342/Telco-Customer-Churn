from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from airflow.exceptions import AirflowException

import os
import logging
import pickle
import redis
import numpy as np
import pandas as pd
import mlflow
import pickle

from mlflow import log_metric, log_param, log_artifact
from mlflow.tracking import MlflowClient

from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, average_precision_score, f1_score, precision_score, recall_score
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier


from sqlalchemy import create_engine, text
import great_expectations as gx

import pyarrow.parquet as pq
import pyarrow as pa
from sklearn.impute import SimpleImputer
import pymysql

# ----------------- Functions ----------------------

def data_injection():
    engine = create_engine("mysql+pymysql://dipesh:dipesh%40123@localhost:3306/telco")
    df = pd.read_csv("/home/kali/airflow/projects/MLops/data/WA_Fn-UseC_-Telco-Customer-Churn.csv")

    
    with engine.connect() as conn:  # connection opens here
        with open("/home/kali/airflow/projects/MLops/schema/star_schema.sql", "r") as f:
            sql_statements = f.read()

        # Split and execute each statement
        for stmt in sql_statements.split(";"):
            stmt = stmt.strip()
            if stmt:  # skip empty statements
                conn.execute(text(stmt))  # must be inside the with block
    print("Star schema ensured (tables created if not exist).")

    # Clean total_charges (some values are spaces)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

    # Normalize column names to lowercase with underscores
    df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]

    # Rename properly for consistency
    df.rename(columns={
        'customerid': 'customer_id',
        'seniorcitizen': 'senior_citizen',
        'phoneservice': 'phone_service',
        'multiplelines': 'multiple_lines',
        'internetservice': 'internet_service',
        'onlinesecurity': 'online_security',
        'onlinebackup': 'online_backup',
        'deviceprotection': 'device_protection',
        'techsupport': 'tech_support',
        'streamingtv': 'streaming_tv',
        'streamingmovies': 'streaming_movies',
        'contract': 'contract_type',
        'paperlessbilling': 'paperless_billing',
        'paymentmethod': 'payment_method',
        'monthlycharges': 'monthly_charges',
        'totalcharges': 'total_charges'
    }, inplace=True)

    # ------------------ DimDemographic ------------------
    demo_df = df[['gender', 'senior_citizen', 'partner', 'dependents']].drop_duplicates().copy()
    existing_demo = pd.read_sql_table("DimDemographic", engine)
    new_demo = demo_df.merge(existing_demo, how='left', indicator=True)
    new_demo = new_demo[new_demo['_merge'] == 'left_only'].drop(columns=['_merge'])
    if not new_demo.empty:
        new_demo.to_sql("DimDemographic", engine, if_exists="append", index=False)
        print(f"Inserted {len(new_demo)} new demographic records.")

    demo_lookup = pd.read_sql_table("DimDemographic", engine)
    df = df.merge(demo_lookup, how='left', on=['gender', 'senior_citizen', 'partner', 'dependents'])

    # ------------------ DimService ------------------
    services_df = df[[
        'phone_service', 'multiple_lines', 'internet_service', 'online_security',
        'online_backup', 'device_protection', 'tech_support', 'streaming_tv', 'streaming_movies'
    ]].drop_duplicates().copy()

    existing_services = pd.read_sql_table("DimService", engine)
    new_services = services_df.merge(existing_services, how='left', indicator=True)
    new_services = new_services[new_services['_merge'] == 'left_only'].drop(columns=['_merge'])
    if not new_services.empty:
        new_services.to_sql("DimService", engine, if_exists="append", index=False)
        print(f"Inserted {len(new_services)} new service records.")

    service_lookup = pd.read_sql_table("DimService", engine)
    df = df.merge(service_lookup,
                  how='left',
                  on=['phone_service', 'multiple_lines', 'internet_service', 'online_security',
                      'online_backup', 'device_protection', 'tech_support', 'streaming_tv', 'streaming_movies'])

    # ------------------ DimContract ------------------
    contract_df = df[['contract_type', 'payment_method', 'paperless_billing']].drop_duplicates().copy()
    existing_contracts = pd.read_sql_table("DimContract", engine)
    new_contracts = contract_df.merge(existing_contracts, how='left', indicator=True)
    new_contracts = new_contracts[new_contracts['_merge'] == 'left_only'].drop(columns=['_merge'])
    if not new_contracts.empty:
        new_contracts.to_sql("DimContract", engine, if_exists="append", index=False)
        print(f"Inserted {len(new_contracts)} new contract records.")

    contract_lookup = pd.read_sql_table("DimContract", engine)
    df = df.merge(contract_lookup,
                  how='left',
                  on=['contract_type', 'payment_method', 'paperless_billing'])

    # ------------------ DimBilling ------------------
    billing_df = df[['monthly_charges', 'total_charges']].drop_duplicates().copy()
    existing_billing = pd.read_sql_table("DimBilling", engine)
    new_billing = billing_df.merge(existing_billing, how='left', indicator=True)
    new_billing = new_billing[new_billing['_merge'] == 'left_only'].drop(columns=['_merge'])
    if not new_billing.empty:
        new_billing.to_sql("DimBilling", engine, if_exists="append", index=False)
        print(f"Inserted {len(new_billing)} new billing records.")

    billing_lookup = pd.read_sql_table("DimBilling", engine)
    df = df.merge(billing_lookup,
                  how='left',
                  on=['monthly_charges', 'total_charges'])

    # ------------------ FactCustomer ------------------
    fact_df = pd.DataFrame({
        'customer_id': df['customer_id'],
        'demographic_id': df['demographic_id'],
        'service_id': df['service_id'],
        'contract_id': df['contract_id'],
        'billing_id': df['billing_id'],
        'tenure': df['tenure'],
        'churn_flag': df['churn'].apply(lambda x: 1 if str(x).strip().lower() == 'yes' else 0)
    })

    # Avoid duplicates
    existing_facts = pd.read_sql("SELECT customer_id FROM FactCustomer", engine)
    fact_df = fact_df[~fact_df['customer_id'].isin(existing_facts['customer_id'])]

    if not fact_df.empty:
        fact_df.to_sql("FactCustomer", engine, if_exists="append", index=False)
        print(f"Inserted {len(fact_df)} new fact records.")
    else:
        print("No new fact records to insert.")

    print("Data injection completed.")



def preprocessing(db_url, table_name, train_arrow_file, train_output_table, output_csv,
                  test_arrow_file, test_output_table, test_output_csv,
                  redis_host='localhost', redis_port=6379, redis_db=0):


    # Setup logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    logger.info("Starting preprocessing on Telco dataset")

    try:
        # Redis connection
        redis_client = redis.Redis(host=redis_host, port=redis_port, db=redis_db, decode_responses=False)

        # Clear Redis
        logger.info("Clearing Redis cache")
        redis_client.flushdb()

        # Load from MySQL
        engine = create_engine(db_url)
        df_tmp = pd.read_sql(f"SELECT * FROM {table_name}", con=engine)

        # Cache raw data
        raw_key = f"telco_data:{table_name}"
        redis_client.set(raw_key, pickle.dumps(df_tmp))
        logger.info(f"Cached raw data in Redis with key {raw_key}")

        df = df_tmp.copy()
        df.columns = [str(col).strip().lower().replace(" ", "_") for col in df.columns]

        # Drop customer_id
        if "customer_id" in df.columns:
            df = df.drop(columns=["customer_id"])

        # Split features and target
        X = df.drop("churn_flag", axis=1)
        y = df["churn_flag"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )

        # Numeric preprocessing
        numeric_features = ["tenure", "usage_minutes", "total_charges", "monthly_charges"]
        numeric_features = [col for col in numeric_features if col in X_train.columns]

        if numeric_features:
            imputer = SimpleImputer(strategy="mean")
            X_train[numeric_features] = imputer.fit_transform(X_train[numeric_features])
            X_test[numeric_features] = imputer.transform(X_test[numeric_features])

            scaler = RobustScaler()
            X_train[numeric_features] = scaler.fit_transform(X_train[numeric_features])
            X_test[numeric_features] = scaler.transform(X_test[numeric_features])

        # One-hot encode categoricals
        categorical_cols = X_train.select_dtypes(include=["object"]).columns.tolist()
        if categorical_cols:
            X_train = pd.get_dummies(X_train, columns=categorical_cols, drop_first=True)
            X_test = pd.get_dummies(X_test, columns=categorical_cols, drop_first=True)

            X_train, X_test = X_train.align(X_test, join="left", axis=1, fill_value=0)

        # Handle imbalance with SMOTE
        smote = SMOTE(random_state=42)
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

        X_train_resampled = pd.DataFrame(X_train_resampled, columns=X_train.columns)
        y_train_resampled = pd.Series(y_train_resampled, name="churn_flag")

        processed_train = pd.concat([X_train_resampled, y_train_resampled], axis=1)
        processed_test = pd.concat([X_test, y_test], axis=1)

        # Cache processed data
        train_key, test_key = "telco_data:train", "telco_data:test"
        redis_client.set(train_key, pickle.dumps(processed_train))
        redis_client.set(test_key, pickle.dumps(processed_test))

        # Save outputs
        try:
            processed_train.to_sql(train_output_table, con=engine, if_exists="replace", index=False)
            processed_train.to_csv(output_csv, index=False)
            pq.write_table(pa.Table.from_pandas(processed_train), train_arrow_file)

            processed_test.to_sql(test_output_table, con=engine, if_exists="replace", index=False)
            processed_test.to_csv(test_output_csv, index=False)
            pq.write_table(pa.Table.from_pandas(processed_test), test_arrow_file)

            logger.info("Saved train and test processed data successfully")

        except Exception as e:
            logger.error(f"Save error: {str(e)}")
            raise AirflowException(f"Save error: {str(e)}")

        logger.info("Preprocessing finished successfully")
        return True

    except Exception as e:
        logger.error(f"Preprocessing failed: {str(e)}")
        raise AirflowException(f"Preprocessing error: {str(e)}")


def model_training(
    train_arrow_file,
    test_arrow_file,
    redis_host="localhost",
    redis_port=6379,
    redis_db=0,
    mlflow_experiment_name="Telco_Model_Training",
    registered_model_name="Telco_XGB_Model",
    model_alias="Production"):

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    try:
        # === Validate input files ===
        for file in [train_arrow_file, test_arrow_file]:
            if not os.path.exists(file):
                raise ValueError(f"{file} does not exist")
        #  === mlflow file location ===
        mlflow.set_tracking_uri("file:///home/kali/airflow/projects/MLops/mlflow/mlruns")

        # === Connect to Redis ===
        redis_client = redis.Redis(host=redis_host, port=redis_port, db=redis_db, decode_responses=False)
        redis_client.flushdb()
        logger.info("Redis cache cleared")

        # === Load Data ===
        df_train = pd.read_parquet(train_arrow_file)
        df_test = pd.read_parquet(test_arrow_file)

        if "churn_flag" not in df_train.columns or "churn_flag" not in df_test.columns:
            raise ValueError("Both train and test data must contain 'churn_flag' column")

        X_train = df_train.drop("churn_flag", axis=1)
        y_train = df_train["churn_flag"]
        X_test = df_test.drop("churn_flag", axis=1)
        y_test = df_test["churn_flag"]

        # === Cache in Redis ===
        redis_client.set("telco_data:X_train", pickle.dumps(X_train))
        redis_client.set("telco_data:y_train", pickle.dumps(y_train))
        redis_client.set("telco_data:X_test", pickle.dumps(X_test))
        redis_client.set("telco_data:y_test", pickle.dumps(y_test))
        logger.info("Cached train/test data in Redis")

        # === MLflow setup ===
        mlflow.set_experiment(mlflow_experiment_name)
        with mlflow.start_run() as parent_run:
            logger.info(f"Started MLflow run: {parent_run.info.run_id}")

            # === Define Pipeline + GridSearch Parameters ===
            cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

            xgb_pipe = Pipeline([
                ("smote", SMOTE(random_state=42)),
                ("xgb", XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    use_label_encoder=False,
                    random_state=42,
                    verbosity=0,
                    n_jobs=1
                ))
            ])

            xgb_param_grid = {
                "xgb__n_estimators": [205, 300],
                "xgb__max_depth": [4,5],
                "xgb__learning_rate": [0.07],
                "xgb__subsample": [0.8, 0.85],
                "xgb__colsample_bytree": [0.85],
                "xgb__reg_alpha": [0.05],
                "xgb__reg_lambda": [1]
            }

            grid = GridSearchCV(
                estimator=xgb_pipe,
                param_grid=xgb_param_grid,
                cv=cv,
                scoring="f1",
                n_jobs=-1,
                verbose=2,
                refit=True
            )

            grid.fit(X_train, y_train)

            best_params = grid.best_params_
            best_model = grid.best_estimator_
            best_score = grid.best_score_

            logger.info(f"Best Params: {best_params}, CV F1: {best_score}")

            # === Log params & metrics to MLflow ===
            for k, v in best_params.items():
                log_param(f"best_{k}", v)
            log_metric("best_cv_f1", best_score)

            # === Save model in Redis ===
            redis_client.set("telco_model:xgb", pickle.dumps(best_model))
            logger.info("Model cached in Redis")

            # === Register in MLflow ===
            mlflow.sklearn.log_model(best_model, artifact_path="xgb_model", registered_model_name=registered_model_name)
            client = MlflowClient()
            versions = client.get_latest_versions(registered_model_name)
            if versions:
                client.set_registered_model_alias(registered_model_name, model_alias, versions[0].version)

            # === Evaluate ===
            y_train_pred = best_model.predict(X_train)
            y_test_pred = best_model.predict(X_test)
            y_test_prob = best_model.predict_proba(X_test)[:, 1]

            train_report = classification_report(y_train, y_train_pred, output_dict=True)
            test_report = classification_report(y_test, y_test_pred, output_dict=True)

            train_cm = confusion_matrix(y_train, y_train_pred)
            test_cm = confusion_matrix(y_test, y_test_pred)

            test_f1 = f1_score(y_test, y_test_pred)
            test_prec = precision_score(y_test, y_test_pred)
            test_rec = recall_score(y_test, y_test_pred)
            test_roc = roc_auc_score(y_test, y_test_prob)
            test_ap = average_precision_score(y_test, y_test_prob)

            # === Log metrics ===
            log_metric("test_f1", test_f1)
            log_metric("test_precision", test_prec)
            log_metric("test_recall", test_rec)
            log_metric("test_roc_auc", test_roc)
            log_metric("test_avg_precision", test_ap)

            # === Save reports & artifacts ===
            train_report_file = "train_classification_report.txt"
            test_report_file = "test_classification_report.txt"
            with open(train_report_file, "w") as f:
                f.write(classification_report(y_train, y_train_pred))
            with open(test_report_file, "w") as f:
                f.write(classification_report(y_test, y_test_pred))
            log_artifact(train_report_file)
            log_artifact(test_report_file)
            os.remove(train_report_file)
            os.remove(test_report_file)

            np.savetxt("train_confusion_matrix.txt", train_cm, fmt="%d")
            np.savetxt("test_confusion_matrix.txt", test_cm, fmt="%d")
            log_artifact("train_confusion_matrix.txt")
            log_artifact("test_confusion_matrix.txt")
            os.remove("train_confusion_matrix.txt")
            os.remove("test_confusion_matrix.txt")

        logger.info("Model training completed successfully with XGBoost + GridSearchCV")
        return True

    except Exception as e:
        logger.error(f"Model training failed: {e}")
        raise AirflowException(str(e))


def ge_validation_telco(telco_csv_path):

    # Load your CSV as a pandas dataframe
    df = pd.read_csv(telco_csv_path)

    # Normalize column names (lowercase + underscores)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    # Normalize categorical columns to lowercase
    for col in ["gender", "partner", "churn"]:
        df[col] = df[col].str.lower()


    # Fix: Convert 'totalcharges' to numeric (handle spaces or non-numeric values)
    df["totalcharges"] = pd.to_numeric(df["totalcharges"], errors="coerce")

    # Initialize GE context
    context = gx.get_context()

    # Add a Pandas datasource to the context
    context.add_datasource(
        name="telco_pandas_datasource",
        class_name="Datasource",
        execution_engine={"class_name": "PandasExecutionEngine"},
        data_connectors={
            "default_runtime_data_connector_name": {
                "class_name": "RuntimeDataConnector",
                "batch_identifiers": ["default_identifier_name"]
            }
        }
    )

    # Create or get expectation suite
    suite_name = "telco_expectation_suite"
    context.add_or_update_expectation_suite(expectation_suite_name=suite_name)

    # Prepare batch request for validator
    batch_request = gx.core.batch.RuntimeBatchRequest(
        datasource_name="telco_pandas_datasource",
        data_connector_name="default_runtime_data_connector_name",
        data_asset_name="telco_data",
        runtime_parameters={"batch_data": df},
        batch_identifiers={"default_identifier_name": "default_identifier"}
    )

    validator = context.get_validator(
        batch_request=batch_request,
        expectation_suite_name=suite_name
    )

    # Expected columns (now lowercase + underscores)
    expected_columns = [
        "customerid", "gender", "seniorcitizen", "partner", "dependents", "tenure",
        "contract", "paymentmethod", "phoneservice", "multiplelines", "internetservice",
        "onlinesecurity", "onlinebackup", "deviceprotection", "techsupport",
        "streamingtv", "streamingmovies", "totalcharges", "churn"
    ]

    for col in expected_columns:
        validator.expect_column_to_exist(col)

    # Columns that should not have nulls
    for col in ["customerid", "churn"]:
        validator.expect_column_values_to_not_be_null(col)

    # Validate numeric columns
    validator.expect_column_values_to_be_between("tenure", min_value=0, max_value=100, mostly=0.99)
    validator.expect_column_values_to_be_between("totalcharges", min_value=0, mostly=0.99)

    # Categorical value sets
    validator.expect_column_distinct_values_to_be_in_set(
        "gender", ["male", "female"]
    )
    validator.expect_column_values_to_be_in_set(
        "partner", ["yes", "no"]
    )
    validator.expect_column_values_to_be_in_set(
        "churn", ["yes", "no"]
    )

    # Save expectations
    validator.save_expectation_suite(discard_failed_expectations=False)

    # Run validation
    validation_result = validator.validate()

    # Print summary
    print("Validation success:", validation_result.success)
    print("Validation statistics:", validation_result.statistics)

    # Detailed results
    for idx, result in enumerate(validation_result.results, 1):
        expectation_type = result.expectation_config.expectation_type
        kwargs = result.expectation_config.kwargs
        success = result.success

        print(f"🔹 Expectation {idx}: {expectation_type}")
        print(f"   ➤ Kwargs: {kwargs}")
        print(f"    Success: {success}")

        if not success:
            unexpected = result.result.get("unexpected_list", None)
            if unexpected:
                print(f"   Unexpected values: {unexpected}")
            elif "unexpected_percent" in result.result:
                print(f"  Unexpected %: {result.result['unexpected_percent']:.2f}%")
            elif "element_count" in result.result:
                print(f"  Details: {result.result}")
        print("-" * 80)

    return validation_result.to_json_dict()

# ---------------- DAG ---------------------

default_args = {
    "owner": "dipesh",
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
    "email": ["dipesh_24152362@sunway.edu.np"],
    "email_on_failure": False,
}

with DAG(
    dag_id="telco_ml_full_pipeline_dag",
    default_args=default_args,
    description="ML pipeline DAG with star schema, data injection, preprocessing, training, and drift monitoring",
    schedule_interval="@daily",
    start_date=datetime(2025, 8, 25),
    catchup=False,
    tags=["ml", "pipeline", "full"],
) as dag:

    activate_env = BashOperator(
        task_id='activate_env',
        bash_command='conda run -n churnenv /bin/bash -c "echo Environment activated"'
    )

    start_docker = BashOperator(
        task_id='start_docker',
        bash_command='docker start ml_container ml_redis'
    )

    docker_exec = BashOperator(
        task_id='docker_exec',
        bash_command='docker exec -i ml_container mariadb -u dipesh -p"dipesh@123" telco -e "SELECT 1;"'
    )

    start_mlflow = BashOperator(
        task_id="mlflow_task",
        bash_command=(
            "nohup conda run -n churnenv mlflow ui "
            "--host 0.0.0.0 --port 5000 "
            "--backend-store-uri file:///home/kali/airflow/projects/MLops/mlflow/mlruns "
            "--default-artifact-root /home/kali/airflow/projects/MLops/mlflow/artifacts "
            "> ~/mlflow.log 2>&1 & "
            "echo $! > /tmp/mlflow_ui_pid.txt"
        )
    )

    validate_data = PythonOperator(
        task_id="ge_validate_telco_data",
        python_callable=ge_validation_telco,
        op_kwargs={"telco_csv_path": "/home/kali/airflow/projects/MLops/data/WA_Fn-UseC_-Telco-Customer-Churn.csv"},
    )

    inject_data = PythonOperator(
        task_id="data_injection",
        python_callable=data_injection,
    )

    preprocess_data = PythonOperator(
        task_id="data_preprocessing",
        python_callable=preprocessing,
        op_kwargs={
            "db_url": "mysql+pymysql://dipesh:dipesh%40123@localhost:3306/telco",
            "table_name": "FactCustomer",
            "train_arrow_file": "/home/kali/airflow/projects/MLops/data/telco_train_data.parquet",
            "train_output_table": "telco_train_data",
            "output_csv": "/home/kali/airflow/projects/MLops/data/telco_train_data.csv",
            "test_arrow_file": "/home/kali/airflow/projects/MLops/data/telco_test_data.parquet",
            "test_output_table": "telco_test_data",
            "test_output_csv": "/home/kali/airflow/projects/MLops/data/telco_test_data.csv"
        }
    )

    train_model = PythonOperator(
        task_id="model_training",
        python_callable=model_training,
        op_kwargs={
            "train_arrow_file": "/home/kali/airflow/projects/MLops/data/telco_train_data.parquet",
            "test_arrow_file": "/home/kali/airflow/projects/MLops/data/telco_test_data.parquet",
            "registered_model_name": "Telco_XGB_Model",
            "model_alias": "Production",
        }
    )

    # Define pipeline order
    activate_env >> start_docker >> docker_exec >> start_mlflow >> validate_data >> inject_data >> preprocess_data >> train_model
