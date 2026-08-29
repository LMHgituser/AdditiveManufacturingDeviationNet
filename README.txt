# Cross-Printer Reproducibility Modeling Using a Deep Auto-Encoded Multi-Domain Gaussian Process (DAE-MDGP)

## Overview

This repository contains the code, datasets, and supporting files associated with the study:

**Cross-Printer Reproducibility Modeling Using a Deep Auto-Encoded Multi-Domain Gaussian Process**

The study investigates machine-to-machine reproducibility in stereolithography-based additive manufacturing (AM), with a focus on predicting dimensional deviations across multiple printer units of the same model.

The proposed **Deep Auto-Encoded Multi-Domain Gaussian Process (DAE-MDGP)** framework combines a deep autoencoder with a multi-domain Gaussian process-inspired modeling approach. The framework is designed to learn nonlinear relationships between process parameters, dimensional deviations, and printer-specific behavior while allowing information to be shared across multiple printer units.

The framework was evaluated using both experimental and simulated datasets. The experimental study consisted of **30 prints produced across three SLA printer units of the same model**, while a simulated study was conducted using data representing **10 printer units** to evaluate the behavior of the framework on a larger multi-printer dataset.

---

## Paper

**Title:**
*Cross-Printer Reproducibility Modeling Using a Deep Auto-Encoded Multi-Domain Gaussian Process*


**DOI / Paper Link:**
https://doi.org/10.1016/j.cie.2026.112306

---

## Abstract

Additive manufacturing (AM) offers significant advantages for producing complex geometries with high efficiency. However, inconsistent dimensional accuracy across different units of the same printer model remains a major barrier to AM's adoption in industrial-scale production. While prior studies have successfully optimized print parameters for individual machines, relatively little work has examined reproducibility across multiple printer units. This study proposes a Deep Auto-Encoded Multi-Domain Gaussian Process framework to predict dimensional deviations in stereolithography-based AM, with a focus on cross-printer reproducibility. The method integrates an autoencoder with a Gaussian Process-inspired approach to learn a data-driven, nonstationary kernel that captures nonlinear interactions among process parameters, dimensional deviations, and machine-specific behavior. Unlike traditional fixed-kernel or single-domain approaches, the learned kernel enables adaptive modeling of similarity across multiple printer units. The framework is evaluated through a case study involving thirty prints of a geometrically complex part produced across three SLA printer units of the same model type under varying process parameters. An additional case study uses simulated printer data across ten printers to assess the model's consistency when applied to a larger dataset. Results show that the proposed DAE-MDGP achieves the lowest prediction error across multiple metrics, outperforming both its individual components and conventional machine learning models. Even small improvements are consequential in this setting, where data scarcity and process noise constrain predictive performance. Overall, this work demonstrates that learned multi-domain kernels can improve predictions across printer units, supporting better parameter selection and more reliable AM deployment in production environments.

---







# Repository Contents

The repository contains the scripts, datasets, and supporting files required to reproduce the analyses described in the paper.






## Python Scripts

Code documentation: #Comments are included throughout each Python script to explain the purpose and functionality of key sections. These comments are intended to help new users understand the workflow and identify where data are loaded, processed, analyzed, and visualized. Some implementation details may require familiarity with Python and the methods described in the associated paper.

### 1. DAE-MDGP Framework

**`DAE-MDGPFramework.py`**

This script contains the primary implementation of the proposed **Deep Auto-Encoded Multi-Domain Gaussian Process (DAE-MDGP)** framework.
The script implements the modeling framework used to predict dimensional deviations across multiple printer units.

---

### 2. Simulated Data Generation

**`SimulatedGeometries.py`**

Generates the simulated multi-printer dataset used in the simulated study of the paper.
The script produces data representing dimensional deviations and their associated printer-specific parameters across multiple simulated printer units.
The resulting dataset used in the study is also provided in the repository.

---

### 3. Prediction Results Figures

**`VariousGraphs.py`**

Generates three figures used to visualize prediction results reported in the paper.
The figures include:
* MSE surface across loss-weight combinations
* Predicted versus true deviations for the experimental printer dataset
* Predicted versus true deviations for the simulated multi-printer dataset

---






# Data

## Simulated Dataset

### `AllSimulatedPartData.csv`

Contains the complete simulated dataset generated using `SimulatedGeometries.py`.
Organized as follows:
* Column 1: Printer Number
* Column 2: Cure Time
* Column 3: Support Size
* Columns 4-7: Deviation Values

The file contains the full simulated dataset before the train/test split used in the study.

---

### `20%SimulatedPartDataUsedforTesting.csv`

Contains the **20% testing subset** of the simulated dataset and their resulting predicted deviation values.
This dataset was held out from model training and was used to evaluate prediction performance during the simulated study.

---

# Experimental Data

## Form-Test Part Geometry

### `formtest.stl`

STL representation of the form-test part used in the experimental study.
The STL file represents the nominal geometry of the manufactured part and provides the reference geometry against which dimensional deviations were evaluated.
The STL file contains the true/nominal dimensional geometry of the part used in the study.

(Currently not apart of the repository but will be added later).

---

## Experimental Deviation Measurements

### `FormtestDeviationData.csv`

Contains the dimensional deviation measurements collected from the **30 experimentally manufactured form-test parts**.
The dataset includes the measured deviations obtained from the experimental prints.
The experimental deviation data was collected by comparing measurements from each manufactured form-test part against the nominal geometry represented by the provided STL file.

A digital caliper was used to measure eight different geometric features on each of the thirty form test parts. Each feature consisted of multiple measurement characteristics. For example, a pin was treated as a single feature, with its height and diameter representing separate measurements of that feature. The spreadsheet reports the overall average dimensional deviation for each part across all 22 individual measurements comprising the eight features.

These average deviation values were used as the dimensional deviation inputs to the DAE-MDGP framework.

---


# Printer Parameters

### `FormtestPartParameterDataFull.csv`

Contains the printer process parameters associated with the experimental prints.
These parameters correspond to the individual printing conditions used during fabrication of the 30 experimental form-test parts.
The file can be used to associate each experimental print with its corresponding process conditions.

---

### `FormtestPartParameterDataUsed.csv`

Contains the printer parameter data used for the analysis presented in the study.
This file provides the parameter values used by the modeling and analysis procedures as well as the resulting predictions.

---






# Requirements

The Python dependencies required to run the scripts are listed in:

**`requirements.txt`**

To install the required packages, create a Python environment and run: pip install -r requirements.txt






# Citation

If you use this code or data in academic work, please cite the associated publication.

Logan Heck, Krystel K. Castillo-Villar, Adel Alaeddini,
Cross-printer reproducibility modeling using a Deep Auto-Encoded Multi-Domain Gaussian Process,
Computers & Industrial Engineering,
Volume 221,
2026,
112306,
ISSN 0360-8352,
https://doi.org/10.1016/j.cie.2026.112306.
(https://www.sciencedirect.com/science/article/pii/S0360835226005073)

### Citation



---

# Contact

For questions regarding the code, data, or methodology, please contact:

**[Logan Heck]**
**[The University of Texas at San Antonio]**
**[logan.heck@my.utsa.edu]**

