# Beyond BMI: A Leakage-Aware Evaluation of Lifestyle-Based Machine Learning for Obesity Classification

**ANLY 530 | Applied Machine Learning**  
**Harrisburg University of Science and Technology**  
**KA1: Research Design and Feasibility**

## Research Overview

High predictive accuracy does not necessarily indicate meaningful learning. This concern is particularly relevant to obesity classification, where models trained with height and weight may simply reconstruct BMI-related categories rather than discover independently informative behavioral patterns.

This study investigates whether dietary habits, physical activity, and demographic characteristics can classify seven obesity-level categories when height, weight, and derived BMI are excluded.

The project emphasizes scientific validity, transparent evaluation, and reproducibility rather than predictive accuracy alone.

## Research Questions

**Primary research question:**  
How effectively can lifestyle, dietary, and demographic characteristics classify seven obesity-level categories without anthropometric predictors?

**Secondary research questions:**

1. How does classification performance change when height and weight are removed?
2. How sensitive are model results to validation methods and potentially dependent synthetic observations?
3. Which obesity categories are most frequently misclassified?

## Research Contribution

The study proposes a leakage-aware evaluation framework for lifestyle-based obesity classification.

Its contribution is methodological: examining whether machine-learning performance reflects meaningful information beyond BMI-related label reconstruction.

The anticipated audience includes public-health researchers, healthcare administrators, and applied machine-learning investigators.

## Dataset and Provenance

**Dataset:** Estimation of Obesity Levels Based on Eating Habits and Physical Condition

**Source:** UCI Machine Learning Repository

**Dataset URL:**  
https://archive.ics.uci.edu/dataset/544/estimation+of+obesity+levels+based+on+eating+habits+and+physical+condition

**Dataset DOI:** https://doi.org/10.24432/C5H31Z

**Observations:** 2,111  
**Predictor variables:** 16  
**Target variable:** NObeyesdad  
**Classification task:** Seven-class obesity-level classification

The dataset contains information associated with individuals from Mexico, Peru, and Colombia. Approximately 23% of observations were directly collected, while 77% were synthetically generated.

The absence of verified record-level provenance restricts the ability to establish independent real-world generalization.

## Methodological Framework

Three feature representations will be examined:

| Feature Set | Description | Research Purpose |
|---|---|---|
| A | Height and weight | Anthropometric reference and label-reconstruction assessment |
| B | Lifestyle and demographic features, excluding height and weight | Primary classification experiment |
| C | Behavioral features excluding height, weight, age, gender, and family history | Behavior-only sensitivity analysis |

### Machine-Learning Methods

The proposed models are:

- Majority-class DummyClassifier (baseline)
- Logistic regression
- k-nearest neighbors (kNN)
- Random forest

These approaches provide interpretable, distance-based, and nonlinear comparisons.

### Preprocessing

Preprocessing will include:

- Data-type and missing-value inspection
- Duplicate and near-duplicate assessment
- Numerical imputation when needed
- Categorical encoding
- Feature scaling where appropriate
- Training-fold-only preprocessing through scikit-learn pipelines

### Validation Strategy

A stratified 80/20 training-test partition is proposed.

Model comparison and hyperparameter selection will use stratified five-fold cross-validation within the training partition.

The held-out test set will remain untouched until model selection is complete.

### Evaluation Metrics

**Primary metric:** Macro-F1 score

**Secondary metrics:**

- Balanced accuracy
- Per-class precision and recall
- Confusion matrices
- Ordered-category error analysis
- Validation variability

Sensitivity analyses will examine potential dependence among synthetic observations and the consequences of different feature representations.

## Reproducibility and Software

The project will use:

- Python
- pandas
- NumPy
- scikit-learn
- matplotlib
- seaborn
- Jupyter Notebook
- ucimlrepo

The repository will contain a requirements file and executable exploratory Python script.

### Planned Repository Structure

```text
obesity-ml-research/
├── README.md
├── .gitignore
├── requirements.txt
└── 01_exploratory_data_analysis.ipynb
```

### Data Retrieval

The dataset can be obtained directly from UCI using Python:

```python
from ucimlrepo import fetch_ucirepo

obesity = fetch_ucirepo(id=544)

X = obesity.data.features
y = obesity.data.targets

print(X.shape)
print(y.value_counts())
```

After the requirements file has been added, dependencies can be installed using:

```bash
pip install -r requirements.txt
```

## Research Timeline

| Milestone | Planned Activities |
|---|---|
| Week 10 | Research protocol, dataset exploration, and repository setup |
| Week 12 | Model implementation, comparison, and validation |
| Week 13 | Final conference paper, reproducibility review, and five-minute presentation |

## Anticipated Outputs

The study is expected to produce:

- An exploratory data-quality report
- A comparative model-performance table
- Cross-validation summaries
- A held-out evaluation
- Confusion matrices
- A feature-representation sensitivity analysis
- A discussion of methodological limitations

These outputs are planned; empirical findings have not yet been established.

## Limitations and Ethical Considerations

Important limitations include the dataset's substantial synthetic component, potentially dependent records, BMI-related target construction, self-reported information, and limited geographic representativeness.

Findings will not be interpreted as evidence of clinical readiness or used for individual diagnosis or treatment decisions.

The repository will not contain private or restricted data.

## Research Contribution Statement

This is an individual research project. The student researcher is responsible for the research design, literature review, data exploration, methodological decisions, code execution, evaluation, interpretation, and documentation.

## Reference

Palechor, F. M., & de la Hoz Manotas, A. (2019). Dataset for estimation of obesity levels based on eating habits and physical condition in individuals from Colombia, Peru and Mexico. *Data in Brief, 25*, 104344. https://doi.org/10.1016/j.dib.2019.104344

---

**Project status:** Milestone 1 — Research Design and Feasibility.
---

## KA2: Final Research Investigation — December 2026

This phase extends the original research protocol and Milestone 2 findings by addressing instructor feedback concerning grouped validation, performance uncertainty, and the limitations of synthetically generated observations.

### Additional Research Objectives

- Evaluate Random Forest performance under stratified and grouped cross-validation.
- Quantify performance variability across validation folds.
- Investigate potential dependence on synthetic-data characteristics.
- Distinguish dataset-specific predictive performance from real-world generalizability.

### Final Validation Methodology

The original dataset contains 2,111 observations. After removing 24 exact duplicates, 2,087 observations remained.

The additional validation experiments use the original training partition of 1,669 observations, excluding Height, Weight, and derived BMI.

Random Forest parameters:

- Number of trees: 200
- Maximum depth: 10
- Minimum samples per leaf: 2
- Random seed: 42

Preprocessing is performed within training folds using scikit-learn pipelines.

Grouped validation uses exact categorical matches and numerical similarity tolerances of one year for age and 0.1 units for the remaining numerical lifestyle variables. Connected components define groups without using outcome labels.

These exploratory tolerances are methodological choices rather than validated clinical thresholds.

### Additional Research Findings

| Validation strategy | Mean macro-F1 | Fold standard deviation |
|---|---:|---:|
| Stratified five-fold CV | 0.8031 | 0.0202 |
| Grouped five-fold CV | 0.7943 | 0.0125 |

Grouped validation produced a modest reduction in mean macro-F1. This suggests relative robustness to the specified grouping strategy but does not establish independence from all synthetic-data relationships.

An exploratory integer-response proxy analysis identified 388 observations. Grouped out-of-fold macro-F1 was 0.3305 within this subset.

The proxy does not establish authentic survey provenance. Differences in class distribution and sample composition limit interpretation.

### KA2 Repository Files

| File | Description |
|---|---|
| ka2_validation.py | Executable validation analysis |
| validation_folds.csv | Fold-level performance and overlap diagnostics |
| validation_class_metrics.csv | Class-specific evaluation metrics |
| grouped_oof.csv | Grouped out-of-fold predictions |
| stratified_oof.csv | Stratified out-of-fold predictions |

### Reproduction Instructions

1. Clone or download this repository.
2. Obtain the original obesity dataset from the UCI Machine Learning Repository:

   https://archive.ics.uci.edu/dataset/544/estimation+of+obesity+levels+based+on+eating+habits+and+physical+condition

3. Extract the file named `ObesityDataSet_raw_and_data_sinthetic.csv`.
4. Place the CSV file in the repository directory.
5. Install the required Python dependencies:

       pip install -r requirements.txt
       pip install scipy

6. Run the final validation script:

       python ka2_validation.py

7. Inspect the generated CSV files to reproduce the validation summaries.

The random seed is fixed at 42. Software-version differences may produce minor numerical variation.

### Scientific Limitations

Approximately 77% of the source dataset consists of synthetically generated observations. Reliable record-level provenance is unavailable.

Grouped validation reduces overlap under the specified similarity definition but cannot eliminate all possible synthetic-data dependence.

The integer-response proxy analysis provides exploratory sensitivity evidence rather than independently verified real-world validation.

The findings do not establish causal relationships, clinical screening validity, or readiness for healthcare deployment. External validation using independently collected, non-synthetic observations remains necessary.

### Scholarly Contribution

This investigation demonstrates the importance of distinguishing BMI-associated label reconstruction from lifestyle-based classification and evaluating predictive performance in light of data provenance, validation dependence, and uncertainty.

The research prioritizes methodological transparency and defensible scientific interpretation over predictive accuracy alone.

**Current project status:** KA2 final validation analysis completed; manuscript and research showcase preparation in progress.
---

## KA2: Extended Robustness and Model Interpretation Analyses

The final investigation was expanded beyond the initial grouped validation experiments to strengthen methodological credibility, performance uncertainty assessment, and the evaluation of potential synthetic-data dependence.

### 1. Alternative Grouping Thresholds

Three numerical similarity configurations were evaluated while maintaining the original training partition and fixed Random Forest parameters.

| Grouping configuration | Age tolerance | Other numerical tolerances | Mean macro-F1 | Fold SD |
|---|---:|---:|---:|---:|
| Narrow | 0.5 years | 0.05 | 0.8005 | 0.0121 |
| Original | 1 year | 0.10 | 0.7943 | 0.0125 |
| Broad | 2 years | 0.20 | 0.7872 | 0.0198 |

All three grouped validation configurations eliminated measured group overlap between their respective training and validation folds.

These findings suggest relative robustness across the evaluated similarity thresholds, although the thresholds remain exploratory methodological choices.

### 2. Repeated Grouped Cross-Validation

Repeated five-fold grouped cross-validation was conducted using five split seeds: 42, 7, 21, 73, and 101.

The analysis produced 25 fold-level performance estimates.

- Overall mean macro-F1: 0.7969
- Standard deviation across folds: approximately 0.0217
- Range of seed-level mean macro-F1: 0.7876–0.8067
- Measured group overlap: zero

These results provide descriptive evidence of performance stability across alternative fold assignments. The folds are not statistically independent, and their variability should not be interpreted as a population-level confidence interval.

### 3. Within-Class Synthetic-Data Sensitivity

The integer-response proxy analysis was extended by comparing recall within the six outcome categories shared between the proxy subset and the remaining observations.

Recall was lower within the proxy subset across all six shared categories.

This finding suggests that differences in overall class composition alone cannot fully explain the observed performance disparity.

However, within-class distribution differences, small category-specific sample sizes, and uncertain record-level provenance remain important alternative explanations.

The proxy subset must not be interpreted as a verified collection of original survey observations.

### 4. Predictor-Importance Analysis

Permutation importance was evaluated on grouped validation folds using three permutations per predictor per fold.

The five predictors with the highest mean importance were:

| Predictor | Mean decrease in macro-F1 |
|---|---:|
| Gender | 0.2239 |
| Vegetable consumption | 0.1617 |
| Family history of overweight | 0.1480 |
| Age | 0.1317 |
| Alcohol consumption | 0.1074 |

These findings describe model reliance within the available dataset. They do not establish causal relationships or independence from synthetic-data artifacts.

### 5. Additional Reproducibility Files

| File | Purpose |
|---|---|
| ka2_threshold_sensitivity.py | Alternative grouping threshold analysis |
| threshold_sensitivity.csv | Grouping sensitivity results |
| ka2_repeated_validation.py | Repeated grouped cross-validation |
| repeated_grouped_validation.csv | Repeated validation results |
| ka2_predictor_importance.py | Validation-based permutation importance |
| predictor_importance.csv | Predictor-importance results |

### 6. Extended Reproduction Instructions

After obtaining the original UCI dataset and installing the required dependencies, execute the following scripts from the repository directory:

```bash
python ka2_validation.py
python ka2_threshold_sensitivity.py
python ka2_repeated_validation.py
python ka2_predictor_importance.py
```

The associated CSV files provide the numerical evidence supporting the extended analyses.

### 7. Scientific Interpretation and Future Research

The extended investigation strengthens the evidence for internal robustness while demonstrating important limitations associated with uncertain synthetic-data provenance.

To establish whether Random Forest learns meaningful lifestyle–obesity relationships independently of synthetic generation, future research should:

- Obtain independently collected, verified non-synthetic observations.
- Partition original observations before synthetic augmentation.
- Restrict synthetic oversampling to training partitions.
- Compare models trained with and without synthetic augmentation using the same independent test observations.
- Examine predictor-importance stability across independently collected populations.

The present study does not establish causal relationships, external clinical validity, or healthcare deployment readiness.

Its contribution is a reproducible, leakage-aware and provenance-sensitive evaluation of lifestyle-based obesity classification.

**Updated project status:** Extended robustness, uncertainty, and model interpretation analyses completed. Final manuscript and Research Showcase preparation in progress.
---

## KA2 Software Environment

The following software environment was used for the final analytical experiments:

| Software | Version |
|---|---|
| Python | 3.13.5 |
| NumPy | 2.3.5 |
| pandas | 2.2.3 |
| SciPy | 1.17.0 |
| scikit-learn | 1.8.0 |
| joblib | 1.5.3 |
| threadpoolctl | 3.6.0 |

To install the pinned KA2 analytical dependencies:

```bash
python -m pip install -r requirements-ka2.txt
```

The original requirements.txt is retained for historical documentation.

Local reproduction of the primary validation analysis regenerated all four associated CSV output files exactly. A complete fresh-environment installation has not been independently tested.

The documented software environment and fixed random seeds support transparent and reproducible research.
