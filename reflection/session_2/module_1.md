# Module 1 — Understand the Air Quality Problem

## Question 1:

What information is already available in the problem statement? What is missing (e.g., how many monitoring stations, over what time period, how PM2.5 was measured on the ground)?

Although the objective and available variables are clearly defined, more information about the dataset's size, representativeness, measurement methods, and quality is needed before assessing the model's reliability and its ability to generalize between cities

## Question 2:

Who would use a model that predicts PM2.5 from satellite data, and for what decision? What would make such a model trustworthy to them?

Such a model would be interesting most of all for meteorologists and health organizations who are interested in monitoring PM2.5 levels in the atmosphere. A machine learning model that predicts such metrics can help scientists make more informed decisions on how to manage air quality in their respective cities, given that the predictions from the model are close enough to reality.

## Question 3:

pm2_5 is the target variable. Which other variables do you expect to be genuinely informative predictors, and which ones look more like identifiers than physical measurements?

Variables that seem like informative predictors:

- sulphurdioxide_so2_column_number_density
- carbonmonoxide_co_column_number_density
- nitrogendioxide_no2_column_number_density
- formaldehyde_tropospheric_hcho_column_number_density
- formaldehyde_tropospheric_hcho_column_number_density
- ozone_o3_column_number_density
- uvaerosollayerheight_aerosol_height
- cloud_cloud_fraction

All other variables seem to be identifiers for data rather than actual measurements.

## Question 4:

Suppose you train a model only on Kampala data. What could go wrong when you apply it to Nairobi? List at least two concrete risks.

A model trained on Kampala data would risk not being able to generalize its predictions to the case of Nairobi (overfitting). Observed values for all variables can drastically change between both cities and their correlation can also change.

Another possible risk is the lack of enough data for the model to learn a pattern. Since we are training with only half the data, there is a possibility that the available data isn't enough for the model to learn a pattern to predict the target variable.

## Question 5:

Describe the expected type, measurement scale, and analytical role of every variable.

| VARIABLE                                             | EXPECTED TYPE OR SCALE | POSSIBLE ANALYTICAL ROLE |
| ---------------------------------------------------- | ---------------------- | ------------------------ |
| city                                                 | Nominal                | Grouping variable        |
| date                                                 | Temporal               | Temporal variable        |
| hour                                                 | Numerical discrete     | Temporal variable        |
| site_latitude                                        | Numerical              | Spatial variable         |
| site_longitude                                       | Numerical              | Spatial variable         |
| pm2_5                                                | Numerical              | Target variable          |
| sulphurdioxide_so2_column_number_density             | Numerical              | Feature                  |
| carbonmonoxide_co_column_number_density              | Numerical              | Feature                  |
| nitrogendioxide_no2_column_number_density            | Numerical              | Feature                  |
| formaldehyde_tropospheric_hcho_column_number_density | Numerical              | Feature                  |
| uvaerosolindex_absorbing_aerosol_index               | Numerical              | Feature                  |
| ozone_o3_column_number_density                       | Numerical              | Feature                  |
| uvaerosollayerheight_aerosol_height                  | Numerical              | Feature                  |
| cloud_cloud_fraction                                 | Numerical              | Feature                  |
