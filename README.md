# Airbnb Price Optimization Case Study

## Overview

Data science case study exploring **machine learning for pricing
strategy and decision support**.

This project builds a machine learning model to **predict Airbnb listing
prices and translate predictions into actionable pricing recommendations
for hosts**.

Using Los Angeles Airbnb listings from the **Inside Airbnb dataset**,
the project explores the key drivers of listing prices and develops a
pricing recommendation engine that produces both **price estimates and
uncertainty-aware price ranges**.

The goal is not only to build an accurate model, but also to demonstrate
how predictive models can be **translated into practical
decision-support tools**.

------------------------------------------------------------------------

## Problem

Setting an appropriate nightly price is one of the most important
decisions Airbnb hosts make. Prices that are too high reduce bookings,
while prices that are too low leave revenue on the table.

This project investigates:

-   What listing characteristics most strongly influence Airbnb prices?
-   How accurately can we predict listing prices using machine learning?
-   How can predictions be converted into **actionable pricing guidance
    for hosts**?

------------------------------------------------------------------------

## Dataset

**Source:** Inside Airbnb\
**Location:** Los Angeles\
**Snapshot:** September 2025

The dataset includes:

-   Listing characteristics (bedrooms, bathrooms, capacity)
-   Property attributes (room type, property type)
-   Host attributes (superhost status, instant booking)
-   Location data (latitude, longitude, neighborhood)
-   Amenities

After cleaning and preprocessing, the final dataset contains
approximately **36,000 listings**.

------------------------------------------------------------------------

## Approach

### 1. Data Cleaning

-   Removed listings with missing price
-   Addressed missing values in features
-   Trimmed extreme outliers
-   Standardized categorical variables

### 2. Feature Engineering

Key features created:

-   `log_price` (target transformation)
-   capped capacity and bedroom counts
-   `amenities_count`
-   geographic features
-   encoded categorical variables

### 3. Exploratory Data Analysis

Explored relationships between price and:

-   listing size (accommodates, bedrooms, bathrooms)
-   property type and room type
-   host attributes
-   location

EDA revealed **strong nonlinear relationships**, motivating tree-based
models.

------------------------------------------------------------------------

## Models

Three models were evaluated:

### Baseline

Mean predictor

### ElasticNet Regression

Linear model used as an interpretable benchmark.

### HistGradientBoosting

Tree-based gradient boosting model capable of capturing nonlinear
relationships and interactions.

The **HistGradientBoosting model performed best**.

Example performance (approximate):

  Model                  R²
  ---------------------- --------
  Baseline               \~0
  ElasticNet             \~0.72
  HistGradientBoosting   \~0.80

------------------------------------------------------------------------

## Model Interpretation

To understand the model's behavior, the project includes:

### Feature Importance

Identifies the most influential predictors.

Key drivers include:

-   location
-   accommodates
-   bedrooms
-   room type

### Partial Dependence Plots

Visualize how predicted price changes as features vary.

Key findings:

-   diminishing returns to capacity at higher levels
-   strong pricing premium for entire homes vs private rooms
-   strong geographic price gradients across Los Angeles

------------------------------------------------------------------------

## Pricing Recommendation Engine

The final model is wrapped into a **pricing recommendation engine** that
converts model predictions into practical guidance.

For a given listing, the engine produces:

-   **Recommended nightly price**
-   **Prediction interval reflecting uncertainty**

Example output:

Recommended price: **\$215**\
Expected range: **\$168 - \$275**

Prediction intervals are calibrated using **split conformal
prediction**, allowing the model to communicate uncertainty in its
recommendations.

------------------------------------------------------------------------

## Example Usage

Example input:

``` python
listing = {
    "accommodates_capped": 4,
    "bedrooms_capped": 2,
    "bathrooms": 1.5,
    "latitude": 34.05,
    "longitude": -118.25,
    "amenities_count_capped": 18,
    "room_type": "Entire home/apt",
    "property_type": "Entire rental unit",
    "neighbourhood_cleansed": "Hollywood",
    "host_is_superhost": "t",
    "instant_bookable": "f",
}
```

Output:

Recommended price: **\$215**\
Range: **\$168 -- \$275**

------------------------------------------------------------------------

## Key Insights

From both exploratory analysis and the trained model:

-   **Location and listing size are the dominant drivers of price**
-   Entire homes command a strong premium relative to private rooms
-   Additional capacity increases price but shows **diminishing
    returns**
-   Amenities and host attributes have smaller but measurable effects

------------------------------------------------------------------------

## Production Considerations

In a production setting, this system could power:

-   host pricing recommendation tools
-   listing setup assistants
-   automated pricing dashboards

Potential improvements include:

-   incorporating seasonality and demand signals
-   integrating booking and occupancy data
-   retraining the model periodically as market conditions change

------------------------------------------------------------------------

## Repository Structure

    airbnb-pricing-case-study/

    README.md
    airbnb_price_optimization_case_study.ipynb
    requirements.txt

------------------------------------------------------------------------

## Requirements

Key libraries used:

-   pandas
-   numpy
-   scikit-learn
-   matplotlib
-   seaborn
-   jupyter

Install dependencies:

    pip install -r requirements.txt
