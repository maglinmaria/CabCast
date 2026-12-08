
from datetime import datetime

from airflow import DAG
from airflow.operators.python import PythonOperator

from src.ingestion.tlc_ingestion import ingest_yellow_taxi_2019_2022
from src.processing.silver_transform import run_silver_pipeline
from src.processing.gold_aggregation import run_gold_pipeline
from src.processing.feature_engineering import run_feature_engineering


with DAG(
    dag_id="cabcast_tlc_ingestion",
    description="Download and validate NYC Yellow Taxi data",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    tags=["cabcast", "data-ingestion"],
) as dag:

    ingest_task = PythonOperator(
        task_id="download_and_validate_yellow_taxi_2019_2022",
        python_callable=ingest_yellow_taxi_2019_2022,
    )

    silver_task = PythonOperator(
        task_id="clean_yellow_taxi_to_silver",
        python_callable=run_silver_pipeline,
    )

    gold_task = PythonOperator(
        task_id="aggregate_silver_to_gold",
        python_callable=run_gold_pipeline,
    )

    feature_task = PythonOperator(
        task_id="build_forecasting_features",
        python_callable=run_feature_engineering,
    )

    ingest_task >> silver_task
    silver_task >> gold_task
    gold_task >> feature_task
