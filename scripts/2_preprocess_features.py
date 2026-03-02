import os
import argparse
import yaml
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, length, lower, regexp_replace
from pyspark.ml.feature import Tokenizer, StopWordsRemover, HashingTF, IDF
from pyspark.ml import Pipeline

def build_spark():
    return (
        SparkSession.builder
        .appName("librispeech_preprocessing")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "200")
        .getOrCreate()
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_dir", default="data/raw/librispeech_lm_parquet")
    parser.add_argument("--out_dir", default="data/processed/librispeech_features")
    args = parser.parse_args()

    spark = build_spark()

    print("Reading Parquet...")
    df = spark.read.parquet(args.in_dir)

   
    df = df.select(col("text").cast("string"))
    df = df.filter(col("text").isNotNull())
    df = df.withColumn("text", lower(col("text")))
    df = df.withColumn("text", regexp_replace(col("text"), r"[^a-z\\s]", " "))
    df = df.withColumn("text", regexp_replace(col("text"), r"\\s+", " "))
    df = df.filter(length(col("text")) > 30)

  
    tokenizer = Tokenizer(inputCol="text", outputCol="tokens")
    remover = StopWordsRemover(inputCol="tokens", outputCol="filtered")
    hashing_tf = HashingTF(inputCol="filtered", outputCol="tf", numFeatures=2**18)
    idf = IDF(inputCol="tf", outputCol="features")

    pipeline = Pipeline(stages=[tokenizer, remover, hashing_tf, idf])
    model = pipeline.fit(df)
    result = model.transform(df).select("features")

    os.makedirs(args.out_dir, exist_ok=True)

    print("Writing processed data...")
    result.write.mode("overwrite").parquet(args.out_dir)

    spark.stop()
    print("Preprocessing complete.")

if __name__ == "__main__":
    main()
