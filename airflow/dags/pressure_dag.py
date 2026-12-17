# DAG для пайплайна прогноза давления 
# FileSensor ждёт data/raw.csv, потом запускает summarize

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.sensors.filesystem import FileSensor

default_args = {
    "owner": "svetlana",
    "depends_on_past": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=1),
}

with DAG(
    dag_id="pressure_pipeline",
    default_args=default_args,
    description="Pressure forecast pipeline: sensor -> summarize",
    schedule_interval="@daily",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["pressure", "mlops"],
) as dag:

    wait_for_data = FileSensor(
        task_id="wait_for_raw_csv",
        filepath="/opt/airflow/project/data/raw.csv",
        poke_interval=10,
        timeout=300,
        mode="poke",
    )

    summarize = BashOperator(
        task_id="summarize",
        bash_command="cd /opt/airflow/project && PYTHONPATH=src python -m mlops_basics.summarize",
    )

    wait_for_data >> summarize