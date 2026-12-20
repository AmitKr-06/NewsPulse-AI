# NB4 model comparison (TEST)

Selected: **EXP-06 FinBERT (fine-tuned)** (rule: max VAL macro-F1 with min class recall >= 0.55).

| method | accuracy | macro_f1 | weighted_f1 | min_class_recall | recall_negative | recall_neutral | recall_positive |
|---|---|---|---|---|---|---|---|
| EXP-06 FinBERT (fine-tuned) | 0.8377 | 0.8399 | 0.8368 | 0.7699 | 0.8852 | 0.7699 | 0.8790 |
| EXP-05 DistilBERT (fine-tuned) | 0.8215 | 0.8242 | 0.8204 | 0.7465 | 0.8826 | 0.7465 | 0.8615 |
| EXP-02 TF-IDF + LR | 0.7480 | 0.7509 | 0.7474 | 0.7079 | 0.8181 | 0.7079 | 0.7440 |
| EXP-03 TF-IDF + Linear SVM | 0.7468 | 0.7500 | 0.7464 | 0.7132 | 0.8016 | 0.7132 | 0.7461 |
| EXP-06a FinBERT zero-shot | 0.7256 | 0.7308 | 0.7259 | 0.6904 | 0.7701 | 0.7304 | 0.6904 |
| EXP-04 Naive Bayes | 0.6971 | 0.6997 | 0.6973 | 0.6743 | 0.6743 | 0.6817 | 0.7292 |
| EXP-01b Random (class prior) | 0.3465 | 0.3335 | 0.3464 | 0.2370 | 0.2370 | 0.3853 | 0.3785 |
| EXP-01 Majority class | 0.3927 | 0.1880 | 0.2214 | 0.0000 | 0.0000 | 1.0000 | 0.0000 |

## Selected model per-class (TEST)

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| negative | 0.8318 | 0.8852 | 0.8577 | 3519 |
| neutral | 0.8506 | 0.7699 | 0.8083 | 5642 |
| positive | 0.8298 | 0.8790 | 0.8537 | 5207 |
