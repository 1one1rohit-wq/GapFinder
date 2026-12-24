# Fairness Audit Report  

## Headline  
The logistic‑regression model achieves an overall accuracy of **0.767** and AUROC of **0.840**, but it shows a large false‑positive‑rate disparity: group B’s FPR exceeds group A’s by **0.262** (the primary flagged gap).  

## 1. Model Performance  
- **Best model:** logistic_regression  
- **Overall accuracy:** 0.7666666666666667  
- **Overall AUROC:** 0.8404977375565611  

*(Accuracy is the proportion of correct predictions; AUROC measures the model’s ability to rank positives higher than negatives across all thresholds.)*  

## 2. Subgroup Results  

| Group | n  | Accuracy      | Recall   | Precision | FPR                |
|-------|----|---------------|----------|-----------|--------------------|
| A     | 36 | 0.8611111111111112 | 0.875    | 0.9130434782608695 | 0.16666666666666666 |
| B     | 24 | 0.625         | 0.7      | 0.5384615384615384 | 0.42857142857142855 |

*Note: Group B has fewer than 30 cases, which makes its estimates less reliable (see warnings).*  

## 3. Flagged Gaps  

| Metric               | Gap          | Severity | Worse Group | Better Group |
|----------------------|--------------|----------|-------------|--------------|
| fpr_difference       | 0.26190476190476186 | HIGH     | B           | A            |
| equal_opportunity    | 0.17500000000000004 | HIGH     | B           | A            |
| demographic_parity   | 0.09722222222222221 | MEDIUM   | B           | A            |

*The gap is the absolute difference in the metric between the worse‑off group and the better‑off group.*  

## 4. What Drives the Gap (SHAP)  

The SHAP summary for the logistic‑regression model ranks the following features by mean absolute SHAP value:  

1. **income** – value 1.0053969500373119, association 0.0774, not flagged as a possible proxy.  
2. **years_ed** – value 0.44492492841345904, association 0.0, not flagged as a possible proxy.  
3. **age** – value 0.10707720870568725, association 0.0318, not flagged as a possible proxy.  

*SHAP values indicate how much each feature pushes the model’s prediction away from the baseline; they describe model behavior, not causal effects.*  

## 5. Mitigation: Before vs After  

| Metric               | Before          | After           | Δ (After‑Before) |
|----------------------|-----------------|-----------------|------------------|
| accuracy             | 0.8             | 0.7833333333333333 | -0.01666666666666672 |
| auroc                | 0.8212669683257918 | 0.8212669683257918 | 0.0 |
| equal_opportunity    | 0.2583333333333334 | 0.016666666666666607 | -0.2416666666666668 |
| demographic_parity   | 0.1527777777777778 | 0.04166666666666674 | -0.11111111111111105 |
| fpr_difference       | 0.26190476190476186 | 0.40476190476190477 | +0.1428571428571429 |

- **Verdict:** `no_improvement` – the mitigation did not improve overall fairness; in fact, the false‑positive‑rate gap grew larger.  
- **Accuracy cost:** 0.016667 (the drop in accuracy after applying the threshold adjustment).  

*Threshold adjustment was applied as a diagnostic (per‑group thresholds: A = 0.54, B = 0.44) and is not presented as a deployment recommendation.*  

## 6. Limitations and Caveats  

- **Metrics can conflict:** improving one fairness metric may worsen another, as seen with the increase in FPR difference after mitigation.  
- **SHAP shows model behavior, not causation:** the featured associations do not prove that income, education, or age cause the observed disparities.  
- **One dataset and one mitigation:** results are specific to this data and the threshold‑adjustment diagnostic; they do not guarantee similar outcomes elsewhere.  
- **Small groups are noisy:** group B’s n = 24 (<30) leads to uncertain estimates; any gap involving this group should be interpreted cautiously.  

## 7. Reproducibility  

- **Seeds used:** 42, 43, 44  
- **Test‑set size:** n_test = 60 (from model_metrics)  
- **Models evaluated:** logistic_regression, gradient_boosting  
- **Run date:** could not be computed (not supplied in the provided JSON).  

*All numeric values are taken directly from the supplied JSON files; no additional calculations or rounding beyond what appears in the data were performed.*