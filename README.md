# M1 Model Selection.

## Project Overview

This project focuses on developing a classification model to predict whether a customer will make a purchase, addressing potential class imbalance and ensuring robust performance evaluation.

## Problem Statement

The primary objective of this analysis is to develop a classification model capable of accurately predicting whether a customer will `purchase` a product (binary classification). The model should effectively handle potential class imbalance and provide reliable performance metrics for evaluation.

## Setup and Dependencies

To run this notebook, you will need the following Python libraries. You can install them using pip:

```bash
!pip install lazypredict
!pip install mlflow
```

Make sure your data file `data.csv` is located in the `/content/` directory.

## Solution Summary

The notebook follows a comprehensive machine learning workflow:

1.  **Initial Model Exploration**: `LazyPredict` was used to quickly evaluate a wide range of classification algorithms, providing an initial performance benchmark across various models.
2.  **Top Model Identification**: Based on `LazyPredict` results and subsequent 10-fold cross-validation, `GaussianNB` and `BernoulliNB` were identified as promising candidates due to their good balance of precision and F1-scores.
3.  **Hyperparameter Tuning**: `GridSearchCV` was employed to optimize the hyperparameters for both `BernoulliNB` and `GaussianNB` to further enhance their performance. For `BernoulliNB`, the best parameters were `{'alpha': 0.01, 'binarize': 0.1, 'fit_prior': False}`. For `GaussianNB`, `{'var_smoothing': 0.0003511191734215131}` was found to be optimal.
4.  **Ensemble Modeling**: Attempts were made to combine the top models using `VotingClassifier` (both 'hard' and 'soft' voting). While hard voting showed some promise, the tuned individual `GaussianNB` model ultimately performed competitively.
5.  **Addressing Class Imbalance**: The final step involved incorporating `sample_weight` using `compute_sample_weight('balanced')` during the training of the `GaussianNB` model. This significantly improved the model's ability to correctly classify both classes, particularly enhancing the recall for the 'Not Purchased' class.
6.  **Performance Evaluation**: Learning curves and confusion matrices were used to visualize model performance and stability, with `precision`, `f1-score`, and `recall` as key metrics.

## Final Model

The final selected model is a **Gaussian Naive Bayes classifier** with optimized hyperparameters and trained with `balanced` sample weights to address class imbalance. Its specific configuration is:

*   **Model**: `GaussianNB`
*   **Hyperparameter**: `var_smoothing = 0.0003511191734215131`
*   **Training Strategy**: Trained with `sample_weight` computed as `'balanced'` using `compute_sample_weight` to give more importance to the minority class during training.

This final model achieved the following performance on the test set:

```
               precision    recall  f1-score   support

Not Purchased       0.64      0.88      0.74         8
    Purchased       0.93      0.76      0.84        17

     accuracy                           0.80        25
    macro avg       0.78      0.82      0.79        25
 weighted avg       0.84      0.80      0.81        25
```

This shows a good balance of precision and recall for both classes, indicating robust performance for purchase prediction.
