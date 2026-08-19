# LightGBM Based Real-Time Network Traffic Classification and Attack Mitigation

## 📌 Overview

A machine learning-based **real-time Intrusion Detection and Attack Mitigation System** using **LightGBM** to classify network traffic and identify malicious activities.

The system combines the **CICIDS2018 dataset** with attack logs collected from **Cowrie, Dionaea, and OpenCanary** honeypots. Honeypot logs are enriched using a **RAG-based approach** to improve attack identification.

The trained model is deployed on a **Raspberry Pi edge device** for real-time packet monitoring, traffic classification, and attack mitigation.

## 🔑 Key Features

- Real-time network traffic monitoring
- LightGBM-based multi-class classification
- CICIDS2018 dataset integration
- Cowrie, Dionaea & OpenCanary honeypots
- RAG-based attack log enrichment
- Raspberry Pi edge deployment
- Real-time attack detection and mitigation
- Security alerts and logging
- Real-time monitoring dashboard
- Confusion Matrix and ROC analysis

## 🛠️ Technologies

**Python | LightGBM | Scikit-learn | Pandas | NumPy | Scapy | Raspberry Pi | Matplotlib | Seaborn | RAG**

## 🔄 Workflow

```text
Network Traffic
      ↓
Packet Capture
      ↓
Feature Extraction
      ↓
LightGBM Classification
      ↓
Normal / Malicious
      ↓
Forward / Mitigate
      ↓
Logging & Dashboard
