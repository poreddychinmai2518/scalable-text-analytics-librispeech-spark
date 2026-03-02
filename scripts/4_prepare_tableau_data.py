import os
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, explode
from pyspark.ml.functions import vector_to_array

def build_spark():
    return (
        SparkSession.builder
        .appName("tableau_export")
        .master("local[*]")
        .getOrCreate()
    )

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def main():
    spark = build_spark()
    spark.sparkContext.setLogLevel("WARN")

    ensure_dir("outputs/tableau")

    
    print("Loading KMeans TF-IDF predictions (k=10)...")
    df = spark.read.parquet("outputs/predictions/kmeans_tfidf_k10")
    cluster_counts = df.groupBy("prediction").count().orderBy("prediction")

    cluster_counts.coalesce(1).write.mode("overwrite").csv(
        "outputs/tableau/cluster_distribution_tfidf_k10",
        header=True
    )

    
    print("Loading KMeans PCA predictions (PCA30, k=10)...")
    df_pca = spark.read.parquet("outputs/predictions/kmeans_pca30_k10")
    cluster_counts_pca = df_pca.groupBy("prediction").count().orderBy("prediction")

    cluster_counts_pca.coalesce(1).write.mode("overwrite").csv(
        "outputs/tableau/cluster_distribution_pca_k10",
        header=True
    )

    
    print("Loading LDA topic distributions (topics=10)...")
    lda_df = spark.read.parquet("outputs/predictions/lda_topics10")

   
    lda_probs = lda_df.select(explode(vector_to_array(col("topicDistribution"))).alias("topic_prob"))

  
    from pyspark.sql.functions import posexplode
    lda_topic_avg = (
        lda_df
        .select(posexplode(vector_to_array(col("topicDistribution"))).alias("topic_id", "prob"))
        .groupBy("topic_id")
        .agg({"prob": "avg"})
        .withColumnRenamed("avg(prob)", "avg_prob")
        .orderBy("topic_id")
    )

    lda_topic_avg.coalesce(1).write.mode("overwrite").csv(
        "outputs/tableau/lda_topic_avgprob_topics10",
        header=True
    )

   
    lda_probs.coalesce(1).write.mode("overwrite").csv(
        "outputs/tableau/lda_topic_probability_values_topics10",
        header=True
    )

    print(" Tableau export complete. Files saved in outputs/tableau/")
    spark.stop()

if __name__ == "__main__":
    main()