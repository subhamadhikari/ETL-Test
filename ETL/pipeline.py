# etl_covid_pyspark.py

import requests
from pyspark.sql import SparkSession, Row
from pyspark.sql.types import (
    StructType, StructField, StringType, LongType, TimestampType
)
from pyspark.sql.functions import col
import json

def extract_api_data():
    url = "https://disease.sh/v3/covid-19/countries"
    resp = requests.get(url)
    resp.raise_for_status()
    return resp.json()

def transform_to_spark_df(spark, data):
    schema = StructType([
        StructField("country", StringType(), True),
        StructField("updated", LongType(), True),
        StructField("cases", LongType(), True),
        StructField("deaths", LongType(), True),
        StructField("recovered", LongType(), True),
        StructField("active", LongType(), True),
        StructField("tests", LongType(), True),
        StructField("population", LongType(), True),
        StructField("continent", StringType(), True),
        StructField("flag_url", StringType(), True),
    ])

    rows = []
    for rec in data:
        rows.append(Row(
            country=rec.get("country"),
            updated=rec.get("updated"),
            cases=rec.get("cases"),
            deaths=rec.get("deaths"),
            recovered=rec.get("recovered"),
            active=rec.get("active"),
            tests=rec.get("tests"),
            population=rec.get("population"),
            continent=rec.get("continent"),
            flag_url=rec.get("countryInfo", {}).get("flag")
        ))

    df = spark.createDataFrame(rows, schema=schema)
    df = df.withColumn("updated_ts", (col("updated") / 1000).cast(TimestampType()))
    return df

def load_to_postgres(df):
    jdbc_url = "jdbc:postgresql://localhost:5432/coviddb"
    props = {
        "user": "covid",
        "password": "covid",
        "driver": "org.postgresql.Driver"
    }
    df.write.jdbc(url=jdbc_url, table="covid_countries", mode="overwrite", properties=props)
    print("Data loaded to Postgres table covid_countries")

def main():
    spark = (
        SparkSession.builder
        .appName("COVID ETL to Postgres")
        .config("spark.jars.packages", "org.postgresql:postgresql:42.7.4")
        .getOrCreate()
    )

    data = extract_api_data()
    if not data:
        print("No data from API.")
        spark.stop()
        return

    df = transform_to_spark_df(spark, data)
    df.printSchema()
    df.show(5)

    load_to_postgres(df)
    spark.stop()

if __name__ == "__main__":
    main()
