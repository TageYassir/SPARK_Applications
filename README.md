# ⚡ Spark Applications

A portfolio of distributed data engineering, graph analytics, machine learning, and streaming projects built with **Apache Spark**.

[Projects](#projects) · [Technology](#technology) · [Contributors](#contributors)

## 👨‍💻 Author

| | |
|:--:|:--|
| <img src="https://github.com/TageYassir.png" width="120" alt="Yassir Tagemouati"/> | **Yassir Tagemouati**<br><br>Big Data Engineering Student (Cycle d’Ingénieur)<br>Azure Data Engineering · Data Warehousing · Analytics<br><br>**GitHub:** [@TageYassir](https://github.com/TageYassir) |

## 🚀 Projects

### 1. Tennis Tournament Graph Analytics

Explore ATP match results as player networks, using **Spark GraphX** for the 2015 ATP Finals and **GraphFrames** for ATP data from 2020–2022. The analyses cover tournament results, group qualification, player win/loss statistics, and graph-based rankings such as PageRank.

**Architecture — GraphX (2015)**

![GraphX ATP 2015 project architecture](spark-final-projects/project1-tennis-graphs/subproject-1.1-atp-2015-graphx/Archi.jpeg)

**Architecture — GraphFrames (2020–2022)**

![GraphFrames ATP 2020–2022 project architecture](spark-final-projects/project1-tennis-graphs/subproject-1.2-atp-2020-2022-graphframes/Archi.jpeg)

[Open project folder](spark-final-projects/project1-tennis-graphs) · [GraphX implementation](spark-final-projects/project1-tennis-graphs/subproject-1.1-atp-2015-graphx) · [GraphFrames implementation](spark-final-projects/project1-tennis-graphs/subproject-1.2-atp-2020-2022-graphframes)

### 2. Airbnb Price Prediction

A **PySpark ML** workflow for cleaning Airbnb listings, preparing features, comparing models with cross-validation, and evaluating predictions with RMSE, MAE, and R². The San Francisco analysis also explores correlation and PCA, checks for leakage, and diagnoses overfitting and underfitting.

**Workflow architecture**

```mermaid
flowchart LR
    A["Airbnb listing data"] --> B["PySpark cleaning and feature preparation"]
    B --> C["Train / validation / test splits"]
    C --> D["Cross-validation and model tuning"]
    D --> E["Choose model using validation results"]
    E --> F["Final test metrics and sample predictions"]
    B --> G["Correlation and PCA analysis"]
    D --> H["Leakage and fit diagnostics"]
    F --> I["Evaluation plots and reports"]
    G --> I
    H --> I
```

The project folder does not currently contain an `Archi.jpeg`, so the workflow above provides its architecture view. An example analysis output is shown below.

![Airbnb feature correlation heatmap](spark-final-projects/project2-airbnb-ml/output/correlation_heatmap.png)

[Open project folder](spark-final-projects/project2-airbnb-ml) · [Main pipeline](spark-final-projects/project2-airbnb-ml/src/main.py) · [San Francisco analysis](spark-final-projects/project2-airbnb-ml/src/sf/sf_main.py)

### 3. Real-Time Intrusion Detection

An end-to-end **Spark Structured Streaming** pipeline for network intrusion detection. Batch jobs prepare data and train a model; a Kafka producer sends events; streaming jobs score incoming events and route alerts to Kafka and HDFS while storing predictions and calculating time-windowed statistics.

**Architecture**

![Real-time intrusion detection architecture](spark-final-projects/project3-realtime-ids/Archi.jpeg)

[Open project folder](spark-final-projects/project3-realtime-ids) · [Batch jobs](spark-final-projects/project3-realtime-ids/job1-2-batch-ml) · [Kafka producer](spark-final-projects/project3-realtime-ids/job3-kafka-producer) · [Streaming jobs](spark-final-projects/project3-realtime-ids/job4-5-6-streaming-ids)

## 🧰 Technology

- **Apache Spark:** PySpark, Spark SQL, Spark MLlib, GraphX, GraphFrames, Structured Streaming
- **Streaming and storage:** Apache Kafka, HDFS, Parquet
- **Environment:** Docker Compose
- **Languages:** Python and Scala

Each project includes its own Docker Compose configuration where applicable. See the project folders for source code, reports, datasets, and outputs.

## 🤝 Contributors

Everyone listed below contributed to this repository.

| | Contributor |
|:--:|:--|
| <img src="https://github.com/TageYassir.png" width="48" alt="Yassir Tagemouati"/> | **Yassir Tagemouati** [@TageYassir](https://github.com/TageYassir) |
| <img src="https://github.com/AdilHABIB-9.png" width="48" alt="Adil Habib"/> | **Adil Habib** [@AdilHabib](https://github.com/AdilHABIB-9) |
| <img src="https://github.com/BakrBuilds.png" width="48" alt="Bakr El Asmi"/> | **Bakr El Asmi** [@BakrElAsmi](https://github.com/BakrBuilds) |
| <img src="https://github.com/Ilyass1234-gif.png" width="40px;"/> | **Ilyass Bennani** [@IlyassBennani](https://github.com/Ilyass1234-gif) |
