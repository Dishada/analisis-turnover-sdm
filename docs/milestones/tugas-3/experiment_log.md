# Log Eksperimen Tugas 3

Model terbaik (PR-AUC Validation): **XGBoost** (threshold=0.5583)

## Metrik Evaluasi

| Model               | Split      |   Threshold |   Accuracy |   Balanced_Acc |   Precision |   Recall |   F1_Score |   ROC_AUC |   PR_AUC |
|:--------------------|:-----------|------------:|-----------:|---------------:|------------:|---------:|-----------:|----------:|---------:|
| Logistic Regression | Validation |      0.805  |     0.8552 |         0.7345 |      0.5556 |   0.5556 |     0.5556 |    0.802  |   0.5309 |
| Logistic Regression | Testing    |      0.805  |     0.8462 |         0.6732 |      0.5357 |   0.4167 |     0.4688 |    0.844  |   0.5862 |
| Random Forest       | Validation |      0.5816 |     0.8643 |         0.7288 |      0.5938 |   0.5278 |     0.5588 |    0.7605 |   0.5117 |
| Random Forest       | Testing    |      0.5816 |     0.8416 |         0.6929 |      0.5152 |   0.4722 |     0.4928 |    0.8179 |   0.5043 |
| XGBoost             | Validation |      0.5583 |     0.8778 |         0.7369 |      0.6552 |   0.5278 |     0.5846 |    0.7919 |   0.5365 |
| XGBoost             | Testing    |      0.5583 |     0.8326 |         0.6427 |      0.4815 |   0.3611 |     0.4127 |    0.7991 |   0.5351 |
