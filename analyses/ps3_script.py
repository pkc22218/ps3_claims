# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dask_ml.preprocessing import Categorizer
from glum import GeneralizedLinearRegressor, TweedieDistribution
from lightgbm import LGBMRegressor, plot_metric
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import auc, make_scorer, mean_tweedie_deviance
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from ps3.data import create_sample_split, load_transform
from ps3.evaluation import evaluate_predictions

# %% 
# load data from openml
df = load_transform()

# %%
# Train benchmark tweedie model. This is entirely based on the glum tutorial.
weight = df["Exposure"].values
df["PurePremium"] = df["ClaimAmountCut"] / df["Exposure"]
y = df["PurePremium"]
# TODO: Why do you think, we divide by exposure here to arrive at our outcome variable?
# Dividing by exposure converts the observed claim amount into an annual rate,
# so policies observed for different lengths of time can be compared.

# TODO: use your create_sample_split function here
df = create_sample_split(df, "IDpol")
train = np.where(df["sample"] == "train")
test = np.where(df["sample"] == "test")
df_train = df.iloc[train].copy()
df_test = df.iloc[test].copy()

# %%
# Exposure-weighted average claims per BonusMalus group (training data only).
# Weighted average = sum(ClaimAmountCut) / sum(Exposure) per BonusMalus level,
# equivalent to np.average(PurePremium, weights=Exposure).

"""
In the French bonus-malus system, BonusMalus goes up when a driver has claims and goes down over claim-free years. A higher value should therefore never mean a lower risk.
LightGBM fits whatever pattern is in the data. Without a constraint it will learn the noisy dips from Step 5, which means:
The pricing is unfair and makes no sense. A driver with BM = 140 could be quoted less than a driver with BM = 120, so having more claims would make insurance cheaper.
The model overfits. The dips come from a few policies in sparse cells, often a handful of policies with no claims. Learning them improves the training loss but hurts the test deviance and makes the model less stable.
It weakens the incentive. The whole point of bonus-malus is to reward claim-free driving. A non-monotone tariff contradicts that.
It's hard to defend to regulators and the business. Actuaries and regulators expect the tariff to make sense in a known direction, and a jagged curve is hard to justify.
Small changes can flip predictions. A small change in the data, or a new random seed, can move where the dips fall and change prices between model versions.
"""

df_bm = (
    df_train.groupby("BonusMalus")
    .agg(claims=("ClaimAmountCut", "sum"), exposure=("Exposure", "sum"))
    .assign(avg_pp=lambda d: d["claims"] / d["exposure"])
    .reset_index()
)

fig, ax1 = plt.subplots(figsize=(10, 5))
ax2 = ax1.twinx()
ax2.bar(df_bm["BonusMalus"], df_bm["exposure"], color="lightgrey", width=1.0, label="Exposure")
ax1.plot(df_bm["BonusMalus"], df_bm["avg_pp"], marker="o", ms=3, label="Exposure-weighted avg claims")
ax1.set_zorder(ax2.get_zorder() + 1); ax1.patch.set_visible(False)
ax1.set_xlabel("BonusMalus")
ax1.set_ylabel("Avg claim amount per unit exposure")
ax2.set_ylabel("Total exposure (years)")
ax1.set_title("Exposure-weighted average claims by BonusMalus")
plt.show()

# %% Base Model
categoricals = ["VehBrand", "VehGas", "Region", "Area", "DrivAge", "VehAge", "VehPower"]#list of features selected

predictors = categoricals + ["BonusMalus", "Density"] #numerical features + categorical features
glm_categorizer = Categorizer(columns=categoricals) 
#Not required: Categorizer (from dask_ml) changes these columns to the pandas category dtype, for example Area with categories

X_train_t = glm_categorizer.fit_transform(df[predictors].iloc[train]) # learns categories on TRAIN
X_test_t = glm_categorizer.transform(df[predictors].iloc[test]) # fit categories on TEST
y_train_t, y_test_t = y.iloc[train], y.iloc[test]
w_train_t, w_test_t = weight[train], weight[test]
#now x, y, w are all prepared

TweedieDist = TweedieDistribution(1.5)
t_glm1 = GeneralizedLinearRegressor(family=TweedieDist, l1_ratio=1, fit_intercept=True)
t_glm1.fit(X_train_t, y_train_t, sample_weight=w_train_t)


pd.DataFrame(
    {"coefficient": np.concatenate(([t_glm1.intercept_], t_glm1.coef_))},
    index=["intercept"] + t_glm1.feature_names_,
).T

df_test["pp_t_glm1"] = t_glm1.predict(X_test_t)
df_train["pp_t_glm1"] = t_glm1.predict(X_train_t)

print(
    "training loss t_glm1:  {}".format(
        TweedieDist.deviance(y_train_t, df_train["pp_t_glm1"], sample_weight=w_train_t)
        / np.sum(w_train_t)
    )
)

print(
    "testing loss t_glm1:  {}".format(
        TweedieDist.deviance(y_test_t, df_test["pp_t_glm1"], sample_weight=w_test_t)
        / np.sum(w_test_t)
    )
)

print(
    "Total claim amount on test set, observed = {}, predicted = {}".format(
        df["ClaimAmountCut"].values[test].sum(),
        np.sum(df["Exposure"].values[test] * t_glm1.predict(X_test_t)),
    )
)
# %%
# TODO: Let's add splines for BonusMalus and Density and use a Pipeline.
# Steps: 
# 1. Define a Pipeline which chains a StandardScaler and SplineTransformer. 
#    Choose knots="quantile" for the SplineTransformer and make sure, we 
#    are only including one intercept in the final GLM. 
# 2. Put the transforms together into a ColumnTransformer. Here we use OneHotEncoder for the categoricals.
# 3. Chain the transforms together with the GLM in a Pipeline.

# Let's put together a pipeline
numeric_cols = ["BonusMalus", "Density"]
numeric_transformer = Pipeline(
    steps=[
        ("scaler", StandardScaler()), 
        ("spline", SplineTransformer(knots="quantile"))]
)
preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_transformer, numeric_cols),
        ("cat", OneHotEncoder(sparse_output=False, drop="first"), categoricals),
    ]
)
preprocessor.set_output(transform="pandas")
model_pipeline = Pipeline(
    # clone: use a fresh copy, otherwise fitting the pipeline re-fits t_glm1 in place
    # on the spline features and the initial GLM is lost
    steps=[("preprocessor", preprocessor), ("estimator", clone(t_glm1))]
)

# let's have a look at the pipeline
model_pipeline

# let's check that the transforms worked
model_pipeline[:-1].fit_transform(df_train)

model_pipeline.fit(df_train, y_train_t, estimator__sample_weight=w_train_t) #input is df_train pipeline does its own preprocessing.
#Preprocessor: fit_transform(df_train). This learns the scaler means, the knot positions and the category lists from train only.
#GLM: fit(transformed X, y, weight).

pd.DataFrame(
    {
        "coefficient": np.concatenate(
            ([model_pipeline[-1].intercept_], model_pipeline[-1].coef_)
        )
    },
    index=["intercept"] + model_pipeline[-1].feature_names_,
).T

df_test["pp_t_glm2"] = model_pipeline.predict(df_test)
df_train["pp_t_glm2"] = model_pipeline.predict(df_train)

print(
    "training loss t_glm2:  {}".format(
        TweedieDist.deviance(y_train_t, df_train["pp_t_glm2"], sample_weight=w_train_t)
        / np.sum(w_train_t)
    )
)

print(
    "testing loss t_glm2:  {}".format(
        TweedieDist.deviance(y_test_t, df_test["pp_t_glm2"], sample_weight=w_test_t)
        / np.sum(w_test_t)
    )
)

print(
    "Total claim amount on test set, observed = {}, predicted = {}".format(
        df["ClaimAmountCut"].values[test].sum(),
        np.sum(df["Exposure"].values[test] * df_test["pp_t_glm2"]),
    )
)

# %%
# TODO: Let's use a GBM instead as an estimator.
# Steps
# 1: Define the modelling pipeline. Tip: This can simply be a LGBMRegressor based on X_train_t from before.
# 2. Make sure we are choosing the correct objective for our estimator.

model_pipeline = Pipeline(
    steps=[
        (
            "estimate",
            LGBMRegressor(
                objective="tweedie",
                tweedie_variance_power=1.5,
                random_state=42,
            ),
        )
    ]
)

model_pipeline.fit(X_train_t, y_train_t, estimate__sample_weight=w_train_t)
#LightGBM natively handles category columns: no one-hot encoding and no scaling needed
df_test["pp_t_lgbm"] = model_pipeline.predict(X_test_t)
df_train["pp_t_lgbm"] = model_pipeline.predict(X_train_t)
print(
    "training loss t_lgbm:  {}".format(
        TweedieDist.deviance(y_train_t, df_train["pp_t_lgbm"], sample_weight=w_train_t)
        / np.sum(w_train_t)
    )
)

print(
    "testing loss t_lgbm:  {}".format(
        TweedieDist.deviance(y_test_t, df_test["pp_t_lgbm"], sample_weight=w_test_t)
        / np.sum(w_test_t)
    )
)

#%% Model pipeline with monotonicity constraint
# 1 for BonusMalus, 0 for every other feature, in X_train_t's column order
monotone = [1 if col == "BonusMalus" else 0 for col in X_train_t.columns]

constrained_lgbm = Pipeline(
    steps =[
        ("estimate", LGBMRegressor(
            objective="tweedie",
            tweedie_variance_power=1.5,
            random_state=42,
            monotone_constraints=monotone,
        ))
    ]
)

constrained_lgbm.fit(X_train_t, y_train_t, estimate__sample_weight=w_train_t)
df_test["pp_t_lgbm_constrained"] = constrained_lgbm.predict(X_test_t)
df_train["pp_t_lgbm_constrained"] = constrained_lgbm.predict(X_train_t)
print(
    "training loss constrained_lgbm:", 
        TweedieDist.deviance(y_train_t, df_train["pp_t_lgbm_constrained"], 
        sample_weight=w_train_t) / np.sum(w_train_t)
    )

print(
    "testing loss constrained_lgbm:", 
        TweedieDist.deviance(y_test_t, df_test["pp_t_lgbm_constrained"], 
        sample_weight=w_test_t) / np.sum(w_test_t)
    )


# %%
# TODO: Let's tune the LGBM to reduce overfitting.
# Steps:
# 1. Define a `GridSearchCV` object with our lgbm pipeline/estimator. Tip: Parameters for a specific step of the pipeline
# can be passed by <step_name>__param. 

# Note: Typically we tune many more parameters and larger grids,
# but to save compute time here, we focus on getting the learning rate
# and the number of estimators somewhat aligned -> tune learning_rate and n_estimators

param_grid = {
    "estimate__learning_rate": [0.01, 0.05, 0.1],
    "estimate__n_estimators": [100, 200, 300],
}
cv = GridSearchCV(
    model_pipeline,
    param_grid,
    cv=5,
    # greater_is_better=False: GridSearchCV maximises the score, so the deviance
    # must be negated to pick the model with the LOWEST deviance.
    scoring=make_scorer(mean_tweedie_deviance, power=1.5, greater_is_better=False),
    verbose=1,
)
cv.fit(X_train_t, y_train_t, estimate__sample_weight=w_train_t)

df_test["pp_t_lgbm"] = cv.best_estimator_.predict(X_test_t)
df_train["pp_t_lgbm"] = cv.best_estimator_.predict(X_train_t)

print(
    "training loss t_lgbm:  {}".format(
        TweedieDist.deviance(y_train_t, df_train["pp_t_lgbm"], sample_weight=w_train_t)
        / np.sum(w_train_t)
    )
)

print(
    "testing loss t_lgbm:  {}".format(
        TweedieDist.deviance(y_test_t, df_test["pp_t_lgbm"], sample_weight=w_test_t)
        / np.sum(w_test_t)
    )
)

print(
    "Total claim amount on test set, observed = {}, predicted = {}".format(
        df["ClaimAmountCut"].values[test].sum(),
        np.sum(df["Exposure"].values[test] * df_test["pp_t_lgbm"]),
    )
)

# %%
# Tune the constrained LGBM with the same grid, so both LGBMs are compared fairly.
cv_constrained = GridSearchCV(
    constrained_lgbm,
    param_grid,
    cv=5,
    scoring=make_scorer(mean_tweedie_deviance, power=1.5, greater_is_better=False),
    verbose=1,
)
cv_constrained.fit(X_train_t, y_train_t, estimate__sample_weight=w_train_t)
print("best params constrained_lgbm:", cv_constrained.best_params_)

df_test["pp_t_lgbm_constrained"] = cv_constrained.best_estimator_.predict(X_test_t)
df_train["pp_t_lgbm_constrained"] = cv_constrained.best_estimator_.predict(X_train_t)

print(
    "training loss constrained_lgbm (tuned):",
    TweedieDist.deviance(
        y_train_t, df_train["pp_t_lgbm_constrained"], sample_weight=w_train_t
    )
    / np.sum(w_train_t),
)
print(
    "testing loss constrained_lgbm (tuned):",
    TweedieDist.deviance(
        y_test_t, df_test["pp_t_lgbm_constrained"], sample_weight=w_test_t
    )
    / np.sum(w_test_t),
)

#%%
#TODO:Track learning curves: Based on the cross-validated constrained LGBMRegressor object,
# plot a learning curve which is showing the convergence of the score on the train and test set.

best_constrained = cv_constrained.best_estimator_  # best constrained LGBM from the grid search

best_constrained.fit(
    X_train_t, y_train_t,
    estimate__sample_weight=w_train_t,
    estimate__eval_set=[(X_train_t, y_train_t), (X_test_t, y_test_t)],
    estimate__eval_sample_weight=[w_train_t, w_test_t],  # weight eval by exposure too
    estimate__eval_names=["train", "test"],
) 

plot_metric(best_constrained[-1])
plt.show()
# Graph shows that the training loss is decreasing, but the test loss is increasing. Gaps are widdening. This is a sign of overfitting.

# %%
# Compare the constrained and unconstrained LGBM on the test set
model_comparison = pd.concat(
    [
        evaluate_predictions(
            df_test["PurePremium"],
            df_test[col],
            sample_weight=df_test["Exposure"],
            model_name=name,
        )
        for name, col in [
            ("LGBM", "pp_t_lgbm"),
            ("LGBM constrained", "pp_t_lgbm_constrained"),
        ]
    ],
    axis=1,
)
print(model_comparison)

# %%
# Let's compare the sorting of the pure premium predictions


# Source: https://scikit-learn.org/stable/auto_examples/linear_model/plot_tweedie_regression_insurance_claims.html
def lorenz_curve(y_true, y_pred, exposure):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    exposure = np.asarray(exposure)

    # order samples by increasing predicted risk:
    ranking = np.argsort(y_pred)
    ranked_exposure = exposure[ranking]
    ranked_pure_premium = y_true[ranking]
    cumulated_claim_amount = np.cumsum(ranked_pure_premium * ranked_exposure)
    cumulated_claim_amount /= cumulated_claim_amount[-1]
    cumulated_samples = np.linspace(0, 1, len(cumulated_claim_amount))
    return cumulated_samples, cumulated_claim_amount


fig, ax = plt.subplots(figsize=(8, 8))

for label, y_pred in [
    ("LGBM", df_test["pp_t_lgbm"]),
    ("GLM Benchmark", df_test["pp_t_glm1"]),
    ("GLM Splines", df_test["pp_t_glm2"]),
]:
    ordered_samples, cum_claims = lorenz_curve(
        df_test["PurePremium"], y_pred, df_test["Exposure"]
    )
    gini = 1 - 2 * auc(ordered_samples, cum_claims)
    label += f" (Gini index: {gini: .3f})"
    ax.plot(ordered_samples, cum_claims, linestyle="-", label=label)

# Oracle model: y_pred == y_test
ordered_samples, cum_claims = lorenz_curve(
    df_test["PurePremium"], df_test["PurePremium"], df_test["Exposure"]
)
gini = 1 - 2 * auc(ordered_samples, cum_claims)
label = f"Oracle (Gini index: {gini: .3f})"
ax.plot(ordered_samples, cum_claims, linestyle="-.", color="gray", label=label)

# Random baseline
ax.plot([0, 1], [0, 1], linestyle="--", color="black", label="Random baseline")
ax.set(
    title="Lorenz Curves",
    xlabel="Fraction of policyholders\n(ordered by model from safest to riskiest)",
    ylabel="Fraction of total claim amount",
)
ax.legend(loc="upper left")
plt.plot()

# %%
# Ex 4: Partial dependence plots (PDPs) with DALEX
# Compare how each feature drives the predictions of the unconstrained and the
# constrained LGBM (marginal effect, averaged over the test set).
import dalex as dx

explainer_lgbm = dx.Explainer(
    cv.best_estimator_, X_test_t, y_test_t, label="LGBM", verbose=False
)
explainer_lgbm_constrained = dx.Explainer(
    best_constrained, X_test_t, y_test_t, label="LGBM constrained", verbose=False
)

numerical_features = ["BonusMalus", "Density"]

# PDPs of the numerical features
pdp_num = explainer_lgbm.model_profile(
    variables=numerical_features, type="partial", random_state=42, verbose=False
)
pdp_num_constrained = explainer_lgbm_constrained.model_profile(
    variables=numerical_features, type="partial", random_state=42, verbose=False
)
pdp_num_constrained.plot(pdp_num, title="PDPs numerical features")

# PDPs of the categorical features
pdp_cat = explainer_lgbm.model_profile(
    variables=categoricals,
    variable_type="categorical",
    type="partial",
    random_state=42,
    verbose=False,
)
pdp_cat_constrained = explainer_lgbm_constrained.model_profile(
    variables=categoricals,
    variable_type="categorical",
    type="partial",
    random_state=42,
    verbose=False,
)
pdp_cat_constrained.plot(pdp_cat, title="PDPs categorical features")

# Interpretation: the constrained LGBM's PDP for BonusMalus increases monotonically,
# whereas the unconstrained one can go down in sparse, high-BonusMalus regions.
# The PDPs of the other features are very similar for both models.

# %%
# Ex 5: Decompose a single prediction with SHAP (DALEX predict_parts)
# Compare how the initial GLM and the constrained LGBM build up the prediction
# for one specific policy: the first row of the test set.
explainer_glm = dx.Explainer(
    t_glm1, X_test_t, y_test_t, label="GLM Benchmark", verbose=False
)
# explainer_lgbm_constrained was already defined for the PDPs above

observation = X_test_t.iloc[[0]]

shap_glm = explainer_glm.predict_parts(observation, type="shap", random_state=42)
shap_lgbm_constrained = explainer_lgbm_constrained.predict_parts(
    observation, type="shap", random_state=42
)

shap_glm.plot(shap_lgbm_constrained, title="SHAP decomposition: first test row")

# Side by side table of the feature contributions
shap_comparison = pd.concat(
    [
        shap_glm.result.groupby("variable")["contribution"].mean().rename("GLM"),
        shap_lgbm_constrained.result.groupby("variable")["contribution"]
        .mean()
        .rename("LGBM constrained"),
    ],
    axis=1,
).sort_values("LGBM constrained", key=abs, ascending=False)
print(shap_comparison)

# %%
