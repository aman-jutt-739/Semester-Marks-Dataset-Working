import streamlit as st
import pandas as pd

st.set_page_config(page_title="DS Assignment 04", layout="wide")

st.title("📊 Data Science Assignment 04")
st.write("This interactive Streamlit app is generated from your Jupyter Notebook.")

st.sidebar.title("Navigation")

st.header("Section 1")
st.code('import pandas as pd')


st.header("Section 2")
st.code('sheet_1 = pd.read_excel("marks_dataset.xlsx",sheet_name=\'1\')\nsheet_1.head()')


st.header("Section 3")
st.code('import pandas as pd\nimport numpy as np\n\ndef normalized_dataset(df, num_assignments, num_quizzes):\n\n    # -----------------------\n    # Extract metadata rows\n    # -----------------------\n    weightages = df.iloc[0]   # Row 0 → Weightage\n    totals = df.iloc[1]       # Row 1 → Totals\n\n    # Remove first 3 rows to get student data only\n    df_students = df.iloc[3:].reset_index(drop=True)\n\n    # -----------------------\n    # Assignment columns\n    # -----------------------\n    assignment_cols = [f"As:{i+1}" for i in range(num_assignments)]\n    total_assignments_sum = totals[assignment_cols].sum()\n\n    df_students["Assignment"] = df_students[assignment_cols].sum(axis=1) / total_assignments_sum\n\n    # -----------------------\n    # Quiz columns\n    # -----------------------\n    quiz_cols = [f"Qz:{i+1}" for i in range(num_quizzes)]\n    total_quiz_sum = totals[quiz_cols].sum()\n\n    df_students["Quiz"] = df_students[quiz_cols].sum(axis=1) / total_quiz_sum\n\n    # -----------------------\n    # Midterm & Final (only weighted columns)\n    # Use S-I, S-II, Final\n    # Divide by weightage since total is NaN\n    # -----------------------\n    df_students["S_I"] = df_students["S-I"] / weightages["S-I"]\n    df_students["S_II"] = df_students["S-II"] / weightages["S-II"]\n    df_students["Final"] = df_students["Final"] / weightages["Final"]\n\n    # -----------------------\n    # Final output format\n    # -----------------------\n    result = df_students[["Assignment", "Quiz", "S_I", "S_II", "Final"]]\n\n    return result\n')


st.header("Section 4")
st.code('normalized_dataset(sheet_1,6, 8)')


st.header("Section 5")
st.code('sheet_2 = pd.read_excel("marks_dataset.xlsx",sheet_name=\'2\')\nsheet_3 = pd.read_excel("marks_dataset.xlsx",sheet_name=\'3\')\nsheet_4 = pd.read_excel("marks_dataset.xlsx",sheet_name=\'4\')\nsheet_5 = pd.read_excel("marks_dataset.xlsx",sheet_name=\'5\')\nsheet_6 = pd.read_excel("marks_dataset.xlsx",sheet_name=\'6\')\ndf = pd.concat([normalized_dataset(sheet_1,6, 8),normalized_dataset(sheet_2,6, 8),normalized_dataset(sheet_3,5, 7),normalized_dataset(sheet_4,5, 7),normalized_dataset(sheet_5,4, 6),normalized_dataset(sheet_6,4, 6)])')


st.header("Section 6")
st.code('print(sheet_2.columns,sheet_3.columns,sheet_4.columns,sheet_5.columns,sheet_6.columns)')


st.header("Section 7")
st.code('df')


st.header("Section 8")
st.code('df = df.sample(frac=1, random_state=42).reset_index(drop=True)\n# shuffling to prevent data_leakage')


st.header("Section 9")
st.code('df')


st.header("Section 10")
st.code('df.describe()')


st.header("Section 11")
st.code("df.loc[df['S_II'].isna(),:]")


st.header("Section 12")
st.code('df = df.dropna().reset_index(drop=True)')


st.header("Section 13")
st.code('df')


st.header("Section 14")
st.code('import matplotlib.pyplot as plt\nimport seaborn as sns\n\n# Fix visual style\nsns.set(style="whitegrid")\n\n# -----------------------------\n# 1. Correlation Heatmap\n# -----------------------------\nplt.figure(figsize=(8, 6))\nsns.heatmap(df.corr(), annot=True, cmap="coolwarm", linewidths=0.5)\nplt.title("Correlation Heatmap of All Attributes")\nplt.show()\n\n\n# -----------------------------\n# 3. Scatter Plots With Regression Lines\n# -----------------------------\n\n# Assignments vs Final\nsns.lmplot(data=df, x="Assignment", y="Final", height=5)\nplt.title("Assignments vs Final")\nplt.show()\n\n# Quizzes vs Final\nsns.lmplot(data=df, x="Quiz", y="Final", height=5)\nplt.title("Quizzes vs Final")\nplt.show()\n\n# Midterms vs Final\nsns.lmplot(data=df, x="S_I", y="Final", height=5)\nplt.title("S_I vs Final")\nplt.show()\n\nsns.lmplot(data=df, x="S_II", y="Final", height=5)\nplt.title("S_II vs Final")\nplt.show()\n\n# -----------------------------\n# 4. Distribution Plots\n# -----------------------------\ndf.hist(figsize=(10, 6), bins=20)\nplt.suptitle("Distribution of Attributes")\nplt.show()\n\n# -----------------------------\n# 5. Boxplots\n# -----------------------------\nplt.figure(figsize=(10, 6))\nsns.boxplot(data=df)\nplt.title("Boxplot of All Attributes")\nplt.show()\n')


st.header("Section 15")
st.code('import pandas as pd\nimport numpy as np\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.linear_model import LinearRegression\nfrom sklearn.dummy import DummyRegressor\nfrom sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score\n\n# -----------------------------\n# Features and Target\n# -----------------------------\nX_simple = df[["Assignment"]]          # Simple LR\nX_multi = df[["Assignment", "Quiz"]]  # Multiple LR\ny = df["S_I"]\n\n# -----------------------------\n# Train/Test Split\n# -----------------------------\nX_train_s, X_test_s, y_train, y_test = train_test_split(X_simple, y, test_size=0.2, random_state=42)\nX_train_m, X_test_m, _, _ = train_test_split(X_multi, y, test_size=0.2, random_state=42)\n\n# -----------------------------\n# Model 1: Simple Linear Regression\n# -----------------------------\nlr_simple = LinearRegression()\nlr_simple.fit(X_train_s, y_train)\ny_pred_simple = lr_simple.predict(X_test_s)\n\n# Metrics\nmae_simple = mean_absolute_error(y_test, y_pred_simple)\nrmse_simple = mean_squared_error(y_test, y_pred_simple)\nr2_simple = r2_score(y_test, y_pred_simple)\n\nprint("Simple Linear Regression (Assignments only)")\nprint("MAE:", mae_simple)\nprint("RMSE:", rmse_simple)\nprint("R²:", r2_simple)\nprint("--------------------------")\n\n# -----------------------------\n# Model 2: Multiple Linear Regression\n# -----------------------------\nlr_multi = LinearRegression()\nlr_multi.fit(X_train_m, y_train)\ny_pred_multi = lr_multi.predict(X_test_m)\n\n# Metrics\nmae_multi = mean_absolute_error(y_test, y_pred_multi)\nrmse_multi = mean_squared_error(y_test, y_pred_multi)\nr2_multi = r2_score(y_test, y_pred_multi)\n\nprint("Multiple Linear Regression (Assignments + Quizzes)")\nprint("MAE:", mae_multi)\nprint("RMSE:", rmse_multi)\nprint("R²:", r2_multi)\nprint("--------------------------")\n\n# -----------------------------\n# Model 3: Dummy Regressor (baseline)\n# -----------------------------\ndummy = DummyRegressor(strategy="mean")\ndummy.fit(X_train_m, y_train)  # Fit on multiple features (or any features, doesn\'t matter)\ny_pred_dummy = dummy.predict(X_test_m)\n\nmae_dummy = mean_absolute_error(y_test, y_pred_dummy)\nrmse_dummy = mean_squared_error(y_test, y_pred_dummy)\nr2_dummy = r2_score(y_test, y_pred_dummy)\n\nprint("Dummy Regressor (baseline)")\nprint("MAE:", mae_dummy)\nprint("RMSE:", rmse_dummy)\nprint("R²:", r2_dummy)\nprint("--------------------------")\n\n# -----------------------------\n# Optional: Bootstrapping MAE (500 samples)\n# -----------------------------\nn_boot = 500\nmae_bootstrap = []\n\nfor i in range(n_boot):\n    sample_idx = np.random.choice(len(X_train_s), size=len(X_train_s), replace=True)\n    X_boot = X_train_s.iloc[sample_idx]\n    y_boot = y_train.iloc[sample_idx]\n    \n    lr_simple.fit(X_boot, y_boot)\n    y_pred_boot = lr_simple.predict(X_test_s)\n    mae_bootstrap.append(mean_absolute_error(y_test, y_pred_boot))\n\nci_lower, ci_upper = np.percentile(mae_bootstrap, [2.5, 97.5])\nprint("95% CI of MAE (Simple LR) via bootstrapping:", (ci_lower, ci_upper))\n')


st.header("Section 16")
st.code('# Features and target\nX_s2 = df[["Assignment", "Quiz", "S_I"]]\ny_s2 = df["S_II"]\n\n# Train/Test split\nX_train_s2, X_test_s2, y_train_s2, y_test_s2 = train_test_split(X_s2, y_s2, test_size=0.2, random_state=42)\n\n# -----------------------------\n# Model 1: Multiple Linear Regression\n# -----------------------------\nlr_s2 = LinearRegression()\nlr_s2.fit(X_train_s2, y_train_s2)\ny_pred_s2 = lr_s2.predict(X_test_s2)\n\nmae_s2 = mean_absolute_error(y_test_s2, y_pred_s2)\nrmse_s2 = mean_squared_error(y_test_s2, y_pred_s2)\nr2_s2 = r2_score(y_test_s2, y_pred_s2)\n\nprint("Multiple LR (S_II)")\nprint("MAE:", mae_s2)\nprint("RMSE:", rmse_s2)\nprint("R²:", r2_s2)\nprint("--------------------------")\n\n# -----------------------------\n# Model 2: Polynomial Regression (degree=2)\n# -----------------------------\nfrom sklearn.preprocessing import PolynomialFeatures\n\npoly = PolynomialFeatures(degree=2)\nX_train_poly = poly.fit_transform(X_train_s2)\nX_test_poly = poly.transform(X_test_s2)\n\nlr_poly = LinearRegression()\nlr_poly.fit(X_train_poly, y_train_s2)\ny_pred_poly = lr_poly.predict(X_test_poly)\n\nmae_poly = mean_absolute_error(y_test_s2, y_pred_poly)\nrmse_poly = mean_squared_error(y_test_s2, y_pred_poly)\nr2_poly = r2_score(y_test_s2, y_pred_poly)\n\nprint("Polynomial LR (degree=2) for S_II")\nprint("MAE:", mae_poly)\nprint("RMSE:", rmse_poly)\nprint("R²:", r2_poly)\nprint("--------------------------")\n\n# -----------------------------\n# Model 3: Dummy Regressor\n# -----------------------------\ndummy_s2 = DummyRegressor(strategy="mean")\ndummy_s2.fit(X_train_s2, y_train_s2)\ny_pred_dummy_s2 = dummy_s2.predict(X_test_s2)\n\nmae_dummy_s2 = mean_absolute_error(y_test_s2, y_pred_dummy_s2)\nrmse_dummy_s2 = mean_squared_error(y_test_s2, y_pred_dummy_s2)\nr2_dummy_s2 = r2_score(y_test_s2, y_pred_dummy_s2)\n\nprint("Dummy Regressor for S_II")\nprint("MAE:", mae_dummy_s2)\nprint("RMSE:", rmse_dummy_s2)\nprint("R²:", r2_dummy_s2)\nprint("--------------------------")\n\n# -----------------------------\n# Bootstrapping MAE (500 samples) for Multiple LR\n# -----------------------------\nn_boot = 500\nmae_boot_s2 = []\n\nfor i in range(n_boot):\n    sample_idx = np.random.choice(len(X_train_s2), size=len(X_train_s2), replace=True)\n    X_boot = X_train_s2.iloc[sample_idx]\n    y_boot = y_train_s2.iloc[sample_idx]\n    \n    lr_s2.fit(X_boot, y_boot)\n    y_pred_boot = lr_s2.predict(X_test_s2)\n    mae_boot_s2.append(mean_absolute_error(y_test_s2, y_pred_boot))\n\nci_lower_s2, ci_upper_s2 = np.percentile(mae_boot_s2, [2.5, 97.5])\nprint("95% CI of MAE (Multiple LR S_II) via bootstrapping:", (ci_lower_s2, ci_upper_s2))\n')


st.header("Section 17")
st.code('# Features and target\nX_final = df[["Assignment", "Quiz", "S_I", "S_II"]]\ny_final = df["Final"]\n\n# Train/Test split\nX_train_f, X_test_f, y_train_f, y_test_f = train_test_split(X_final, y_final, test_size=0.2, random_state=42)\n\n# -----------------------------\n# Model 1: Multiple Linear Regression\n# -----------------------------\nlr_final = LinearRegression()\nlr_final.fit(X_train_f, y_train_f)\ny_pred_final = lr_final.predict(X_test_f)\n\nmae_final = mean_absolute_error(y_test_f, y_pred_final)\nrmse_final = mean_squared_error(y_test_f, y_pred_final)\nr2_final = r2_score(y_test_f, y_pred_final)\n\nprint("Multiple LR (Final)")\nprint("MAE:", mae_final)\nprint("RMSE:", rmse_final)\nprint("R²:", r2_final)\nprint("--------------------------")\n\n# -----------------------------\n# Model 2: Polynomial Regression (degree=2)\n# -----------------------------\npoly_final = PolynomialFeatures(degree=2)\nX_train_poly_f = poly_final.fit_transform(X_train_f)\nX_test_poly_f = poly_final.transform(X_test_f)\n\nlr_poly_f = LinearRegression()\nlr_poly_f.fit(X_train_poly_f, y_train_f)\ny_pred_poly_f = lr_poly_f.predict(X_test_poly_f)\n\nmae_poly_f = mean_absolute_error(y_test_f, y_pred_poly_f)\nrmse_poly_f = mean_squared_error(y_test_f, y_pred_poly_f)\nr2_poly_f = r2_score(y_test_f, y_pred_poly_f)\n\nprint("Polynomial LR (degree=2) for Final")\nprint("MAE:", mae_poly_f)\nprint("RMSE:", rmse_poly_f)\nprint("R²:", r2_poly_f)\nprint("--------------------------")\n\n# -----------------------------\n# Model 3: Dummy Regressor\n# -----------------------------\ndummy_final = DummyRegressor(strategy="mean")\ndummy_final.fit(X_train_f, y_train_f)\ny_pred_dummy_f = dummy_final.predict(X_test_f)\n\nmae_dummy_f = mean_absolute_error(y_test_f, y_pred_dummy_f)\nrmse_dummy_f = mean_squared_error(y_test_f, y_pred_dummy_f)\nr2_dummy_f = r2_score(y_test_f, y_pred_dummy_f)\n\nprint("Dummy Regressor for Final")\nprint("MAE:", mae_dummy_f)\nprint("RMSE:", rmse_dummy_f)\nprint("R²:", r2_dummy_f)\nprint("--------------------------")\n\n# -----------------------------\n# Bootstrapping MAE (500 samples) for Multiple LR\n# -----------------------------\nmae_boot_final = []\n\nfor i in range(n_boot):\n    sample_idx = np.random.choice(len(X_train_f), size=len(X_train_f), replace=True)\n    X_boot = X_train_f.iloc[sample_idx]\n    y_boot = y_train_f.iloc[sample_idx]\n    \n    lr_final.fit(X_boot, y_boot)\n    y_pred_boot = lr_final.predict(X_test_f)\n    mae_boot_final.append(mean_absolute_error(y_test_f, y_pred_boot))\n\nci_lower_f, ci_upper_f = np.percentile(mae_boot_final, [2.5, 97.5])\nprint("95% CI of MAE (Multiple LR Final) via bootstrapping:", (ci_lower_f, ci_upper_f))\n')


st.header("Section 18")
st.code('# ----------------------------------------------------\n# Create Results Comparison Table for RQ1 (Predicting S_I)\n# ----------------------------------------------------\n\nresults_rq1 = pd.DataFrame({\n    "Model": ["Simple Linear Regression", "Multiple Linear Regression", "Dummy Regressor"],\n    "MAE": [mae_simple, mae_multi, mae_dummy],\n    "RMSE": [rmse_simple, rmse_multi, rmse_dummy],\n    "R²": [r2_simple, r2_multi, r2_dummy]\n})\n\nprint("\\n=== RQ1: Model Comparison (Predicting S_I) ===")\nprint(results_rq1)\n')


st.header("Section 19")
st.code('# ----------------------------------------------------\n# Create Results Comparison Table for RQ2 (Predicting S_II)\n# ----------------------------------------------------\n\nresults_rq2 = pd.DataFrame({\n    "Model": ["Multiple Linear Regression", "Polynomial Regression (deg=2)", "Dummy Regressor"],\n    "MAE": [mae_s2, mae_poly, mae_dummy_s2],\n    "RMSE": [rmse_s2, rmse_poly, rmse_dummy_s2],\n    "R²": [r2_s2, r2_poly, r2_dummy_s2]\n})\n\nprint("\\n=== RQ2: Model Comparison (Predicting S_II) ===")\nprint(results_rq2)\n\n')


st.header("Section 20")
st.code('# ----------------------------------------------------\n# Create Results Comparison Table for RQ3 (Predicting Final)\n# ----------------------------------------------------\n\nresults_rq3 = pd.DataFrame({\n    "Model": ["Multiple Linear Regression", "Polynomial Regression (deg=2)", "Dummy Regressor"],\n    "MAE": [mae_final, mae_poly_f, mae_dummy_f],\n    "RMSE": [rmse_final, rmse_poly_f, rmse_dummy_f],\n    "R²": [r2_final, r2_poly_f, r2_dummy_f]\n})\n\nprint("\\n=== RQ3: Model Comparison (Predicting Final Exam Marks) ===")\nprint(results_rq3)\n')


st.header("Section 21")
st.code('# -------------------------------------------\n# BEST MODEL: Polynomial Regression (degree=2)\n# Already fitted earlier:\n#   poly_final.fit_transform(...)\n#   lr_poly_f.fit(...)\n# -------------------------------------------\n\n# Use the already transformed data for evaluation\ny_train_pred_poly_f = lr_poly_f.predict(X_train_poly_f)\ny_test_pred_poly_f = lr_poly_f.predict(X_test_poly_f)\n\n# Metrics\nmae_poly_f = mean_absolute_error(y_test_f, y_test_pred_poly_f)\nrmse_poly_f = mean_squared_error(y_test_f, y_test_pred_poly_f)\nr2_poly_f = r2_score(y_test_f, y_test_pred_poly_f)\n\n# TRAIN / TEST accuracies in percentage\ntrain_acc_f = r2_score(y_train_f, y_train_pred_poly_f) * 100\ntest_acc_f = r2_score(y_test_f, y_test_pred_poly_f) * 100\n\nprint("\\n---- Polynomial Regression (degree=2) — Final ----")\nprint("MAE:", mae_poly_f)\nprint("RMSE:", rmse_poly_f)\nprint("R²:", r2_poly_f)\nprint(f"Train Accuracy: {train_acc_f:.2f}%")\nprint(f"Test Accuracy:  {test_acc_f:.2f}%")\nprint("--------------------------------------------------")\n')


st.header("Section 22")
st.code('df.to_csv("final_dataset.csv",index=False)')
