import os
import argparse
from typing import List, Dict, Any

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, udf
from pyspark.storagelevel import StorageLevel

from pyspark.ml.clustering import KMeans, LDA, BisectingKMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import PCA
from pyspark.ml.functions import vector_to_array
from pyspark.ml.linalg import Vectors, VectorUDT


def build_spark(driver_mem: str, exec_mem: str, shuffle_parts: int) -> SparkSession:
    spark = (
        SparkSession.builder
        .appName("librispeech_clustering_training")
        .master("local[*]")
        .config("spark.driver.memory", driver_mem)
        .config("spark.executor.memory", exec_mem)
        .config("spark.driver.maxResultSize", "2g")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.kryoserializer.buffer.max", "512m")
        .config("spark.sql.shuffle.partitions", str(shuffle_parts))
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    ensure_dir(os.path.dirname(path))
    header = ["model", "k_or_topics", "silhouette", "distance", "extra_metric_name", "extra_metric_value"]
    with open(path, "w") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(
                f"{r['model']},{r['k']},{r['silhouette']},{r['distance']},{r['extra_name']},{r['extra_value']}\n"
            )


def parse_int_list(s: str) -> List[int]:
    out = []
    for x in s.split(","):
        x = x.strip()
        if x:
            out.append(int(x))
    if not out:
        raise ValueError("List must contain at least one integer, e.g. 5,10,20")
    return out


dense_vec_udf = udf(lambda xs: Vectors.dense(xs), VectorUDT())


def safe_silhouette(evaluator: ClusteringEvaluator, df_pred, eval_sample_frac: float, seed: int):
    """
    Silhouette can fail with sparse/high-dim vectors and cosine distance.
    We compute it on a smaller sample and gracefully fall back to NA if it fails.
    """
    try:
        to_eval = df_pred
        if eval_sample_frac < 1.0:
            to_eval = df_pred.sample(withReplacement=False, fraction=eval_sample_frac, seed=seed)
        return float(evaluator.evaluate(to_eval))
    except Exception as e:
        print("WARN: Silhouette evaluation failed, setting silhouette=NA. Error:", str(e)[:200])
        return "NA"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_dir", default="data/processed/librispeech_features")
    parser.add_argument("--out_dir", default="outputs/models")
    parser.add_argument("--pred_dir", default="outputs/predictions")
    parser.add_argument("--metrics_csv", default="outputs/metrics/clustering_metrics.csv")

    parser.add_argument("--k_list", default="5,10")
    parser.add_argument("--sample_frac", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)

    
    parser.add_argument("--distance", default="squaredEuclidean", choices=["squaredEuclidean", "cosine"])
    parser.add_argument("--eval_sample_frac", type=float, default=0.2, help="Silhouette computed on sample for stability")

   
    parser.add_argument("--driver_mem", default="8g")
    parser.add_argument("--exec_mem", default="8g")
    parser.add_argument("--shuffle_parts", type=int, default=50)

   
    parser.add_argument("--run_bkm", type=int, default=0)
    parser.add_argument("--run_pca_kmeans", type=int, default=1)
    parser.add_argument("--pca_k", type=int, default=50)
    parser.add_argument("--pca_sample_frac", type=float, default=0.005)
    parser.add_argument("--run_lda", type=int, default=1)
    parser.add_argument("--topics_list", default="10,20")
    args = parser.parse_args()

    ensure_dir(args.out_dir)
    ensure_dir(args.pred_dir)
    ensure_dir(os.path.dirname(args.metrics_csv))

    spark = build_spark(args.driver_mem, args.exec_mem, args.shuffle_parts)

    print("Loading features from:", args.in_dir)
    df = spark.read.parquet(args.in_dir).select(col("features"))

    if not (0 < args.sample_frac <= 1.0):
        raise ValueError("--sample_frac must be in (0, 1].")
    if not (0 < args.pca_sample_frac <= 1.0):
        raise ValueError("--pca_sample_frac must be in (0, 1].")
    if not (0 < args.eval_sample_frac <= 1.0):
        raise ValueError("--eval_sample_frac must be in (0, 1].")

    if args.sample_frac < 1.0:
        df = df.sample(withReplacement=False, fraction=args.sample_frac, seed=args.seed)

    df = df.repartition(args.shuffle_parts).persist(StorageLevel.MEMORY_AND_DISK)
    n = df.count()
    print(f"Rows used for training (main): {n}")

    evaluator = ClusteringEvaluator(
        featuresCol="features",
        predictionCol="prediction",
        metricName="silhouette",
        distanceMeasure=args.distance,  
    )

    k_values = parse_int_list(args.k_list)
    results: List[Dict[str, Any]] = []

    
    for k in k_values:
        print(f"\nTraining KMeans (TF-IDF) k={k}...")
        km = KMeans(k=k, seed=args.seed, featuresCol="features", predictionCol="prediction")
        km_model = km.fit(df)
        pred = km_model.transform(df)

        sil = safe_silhouette(evaluator, pred, args.eval_sample_frac, args.seed)
        wssse = km_model.summary.trainingCost
        print(f"KMeans(TF-IDF) k={k} silhouette={sil} WSSSE={wssse:.2f}")

        model_path = os.path.join(args.out_dir, f"kmeans_tfidf_k{k}")
        pred_path = os.path.join(args.pred_dir, f"kmeans_tfidf_k{k}")
        km_model.write().overwrite().save(model_path)
        pred.write.mode("overwrite").parquet(pred_path)

        results.append({"model": "KMeans_TFIDF", "k": k, "silhouette": sil, "distance": args.distance,
                        "extra_name": "WSSSE", "extra_value": wssse})

    
    if args.run_bkm == 1:
        for k in k_values:
            print(f"\nTraining BisectingKMeans (TF-IDF) k={k}...")
            bkm = BisectingKMeans(k=k, seed=args.seed, featuresCol="features", predictionCol="prediction")
            bkm_model = bkm.fit(df)
            pred = bkm_model.transform(df)

            sil = safe_silhouette(evaluator, pred, args.eval_sample_frac, args.seed)
            print(f"BisectingKMeans(TF-IDF) k={k} silhouette={sil}")

            model_path = os.path.join(args.out_dir, f"bisectingkmeans_tfidf_k{k}")
            pred_path = os.path.join(args.pred_dir, f"bisectingkmeans_tfidf_k{k}")
            bkm_model.write().overwrite().save(model_path)
            pred.write.mode("overwrite").parquet(pred_path)

            results.append({"model": "BisectingKMeans_TFIDF", "k": k, "silhouette": sil, "distance": args.distance,
                            "extra_name": "NA", "extra_value": "NA"})

    
    if args.run_pca_kmeans == 1:
        print(f"\nPreparing PCA sample fraction={args.pca_sample_frac} and densifying...")
        df_pca = df.sample(withReplacement=False, fraction=args.pca_sample_frac, seed=args.seed)
        df_pca = df_pca.withColumn("feat_arr", vector_to_array(col("features")))
        df_pca = df_pca.withColumn("features", dense_vec_udf(col("feat_arr"))).select("features")

        df_pca = df_pca.repartition(args.shuffle_parts).persist(StorageLevel.MEMORY_AND_DISK)
        n2 = df_pca.count()
        print(f"Rows used for PCA: {n2}")

        print(f"Fitting PCA(k={args.pca_k})...")
        pca = PCA(k=args.pca_k, inputCol="features", outputCol="pca_features")
        pca_model = pca.fit(df_pca)
        df_pca_out = pca_model.transform(df_pca).select(col("pca_features").alias("features"))

        for k in k_values:
            print(f"\nTraining KMeans (PCA) k={k}...")
            km = KMeans(k=k, seed=args.seed, featuresCol="features", predictionCol="prediction")
            km_model = km.fit(df_pca_out)
            pred = km_model.transform(df_pca_out)

            sil = safe_silhouette(evaluator, pred, min(1.0, args.eval_sample_frac), args.seed)
            wssse = km_model.summary.trainingCost
            print(f"KMeans(PCA) k={k} silhouette={sil} WSSSE={wssse:.2f}")

            model_path = os.path.join(args.out_dir, f"kmeans_pca{args.pca_k}_k{k}")
            pred_path = os.path.join(args.pred_dir, f"kmeans_pca{args.pca_k}_k{k}")
            km_model.write().overwrite().save(model_path)
            pred.write.mode("overwrite").parquet(pred_path)

            results.append({"model": f"KMeans_PCA{args.pca_k}", "k": k, "silhouette": sil, "distance": args.distance,
                            "extra_name": "WSSSE", "extra_value": wssse})

        df_pca.unpersist()

   
    if args.run_lda == 1:
        topics_values = parse_int_list(args.topics_list)
        for t in topics_values:
            print(f"\nTraining LDA topics={t}...")
            lda = LDA(k=t, maxIter=10, seed=args.seed, featuresCol="features")
            lda_model = lda.fit(df)

            ll = lda_model.logLikelihood(df)
            lp = lda_model.logPerplexity(df)
            print(f"LDA topics={t} logLikelihood={ll:.2f} logPerplexity={lp:.4f}")

            model_path = os.path.join(args.out_dir, f"lda_topics{t}")
            lda_model.write().overwrite().save(model_path)

            topic_dist = lda_model.transform(df).select("topicDistribution")
            pred_path = os.path.join(args.pred_dir, f"lda_topics{t}")
            topic_dist.write.mode("overwrite").parquet(pred_path)

            results.append({"model": "LDA", "k": t, "silhouette": "NA", "distance": "NA",
                            "extra_name": "logPerplexity", "extra_value": lp})

    write_csv(args.metrics_csv, results)
    print("\nSaved metrics CSV to:", args.metrics_csv)

    df.unpersist()
    spark.stop()
    print("Training complete.")


if __name__ == "__main__":
    main()