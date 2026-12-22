# ==============================================================================
# TITLE: Multi-Model Statistical and Machine Learning Framework for Predicting
#        Hypertension Risk from Non-Invasive Measures in NHANES 2021-2023
# AUTHOR: Dr. O. J. Obulezi
# PARADIGM: Complex Survey-Weighted GLM (survey) | Elastic-Net (glmnet) |
#           Random Forest (ranger) | XGBoost & LightGBM + Exact TreeSHAP |
#           Deep Tabular ResNet (torch) | Meta-Ensemble | Split Conformal |
#           Decision Curve Analysis (DCA) | Fairness Audit (Race/Sex)
# OUTPUTS: 20 CSV Tables & 20 High-Resolution Publication Figures (300 DPI)
# ==============================================================================

options(timeout = 3600, scipen = 999)

# 1. PROJECT DIRECTORY & CRAN PACKAGE CHECK ------------------------------------
project_dir <- "C:\\Users\\Dr. O. J. Obulezi\\Documents\\R projects\\hypertension"
if (!dir.exists(project_dir)) dir.create(project_dir, recursive = TRUE)
setwd(project_dir)

paths <- list(
  data_dir    = project_dir,
  out_tables  = file.path(project_dir, "hypertension_mldl_outputs", "tables"),
  out_figures = file.path(project_dir, "hypertension_mldl_outputs", "figures")
)

for (p in paths) {
  if (!dir.exists(p)) dir.create(p, recursive = TRUE, showWarnings = FALSE)
}

needed_pkgs <- c(
  "tidyverse", "data.table", "survey", "glmnet", "ranger", "xgboost",
  "lightgbm", "shapviz", "torch", "pROC", "PRROC", "patchwork", "ggsci", "scales"
)

missing_pkgs <- needed_pkgs[!vapply(needed_pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing_pkgs) > 0) {
  message(">>> Installing missing CRAN packages: ", paste(missing_pkgs, collapse = ", "))
  install.packages(missing_pkgs, repos = "https://cloud.r-project.org")
}

suppressPackageStartupMessages({
  library(tidyverse)
  library(data.table)
  library(survey)
  library(glmnet)
  library(ranger)
  library(xgboost)
  library(lightgbm)
  library(shapviz)
  library(torch)
  library(pROC)
  library(PRROC)
  library(patchwork)
  library(ggsci)
  library(scales)
})

if (!torch::torch_is_installed()) {
  message(">>> Installing LibTorch backend for Deep Learning...")
  torch::install_torch()
}

select <- dplyr::select
set.seed(2026)
torch_manual_seed(2026)

# Publication Theme
theme_pub <- function(base_size = 11) {
  theme_minimal(base_size = base_size) +
    theme(
      panel.grid.minor = element_blank(),
      panel.grid.major = element_line(color = "grey90", linewidth = 0.3),
      axis.line = element_line(color = "black", linewidth = 0.5),
      axis.ticks = element_line(color = "black", linewidth = 0.4),
      axis.title = element_text(face = "bold", color = "black"),
      axis.text = element_text(color = "black"),
      plot.title = element_blank(),
      plot.subtitle = element_blank(),
      legend.position = "bottom",
      legend.title = element_text(face = "bold"),
      strip.text = element_text(face = "bold", size = base_size)
    )
}
theme_set(theme_pub())

# ==============================================================================
# 2. DATA INGESTION (AUTO-LOCATE OR MANUAL PICK) & FEATURE ENGINEERING ---------
# ==============================================================================
message(">>> [Step 1/9] Locating NHANES 2021-2023 CSV file...")

# Search project directory and all subfolders for any matching CSV
candidates <- list.files(
  path        = project_dir,
  pattern     = "nhanes.*\\.csv$",
  recursive   = TRUE,
  full.names  = TRUE,
  ignore.case = TRUE
)

if (length(candidates) > 0) {
  data_file <- candidates[1]
  message("   -> Found data file: ", data_file)
} else {
  message("   -> CSV not found in project_dir. Please select it in the popup window...")
  data_file <- file.choose()
}

df_raw <- read_csv(data_file, show_col_types = FALSE)

# Construct Mean Oscillometric Blood Pressure & ACC/AHA Hypertension Outcome
# Note: BP readings are averaged over available measurements (1 to 3)
df_clean <- df_raw |>
  mutate(
    SBP_mean = rowMeans(across(c(BPXOSY1, BPXOSY2, BPXOSY3)), na.rm = TRUE),
    DBP_mean = rowMeans(across(c(BPXODI1, BPXODI2, BPXODI3)), na.rm = TRUE),
    PLS_mean = rowMeans(across(c(BPXOPLS1, BPXOPLS2, BPXOPLS3)), na.rm = TRUE)
  ) |>
  # Replace NaN from rowMeans when all 3 are NA
  mutate(
    across(c(SBP_mean, DBP_mean, PLS_mean), ~ ifelse(is.nan(.), NA_real_, .))
  ) |>
  # Restrict to non-pregnant adults (>= 18 years) with valid BP and MEC weights
  filter(
    RIDAGEYR >= 18,
    !is.na(SBP_mean), !is.na(DBP_mean),
    !is.na(WTMEC2YR), WTMEC2YR > 0,
    is.na(RIDEXPRG) | RIDEXPRG != 1
  ) |>
  mutate(
    # Primary Binary Outcome: ACC/AHA Stage 1+ Hypertension (>=130/80 mmHg)
    htn_130_80 = as.integer(SBP_mean >= 130 | DBP_mean >= 80),
    # Secondary Outcome (Sensitivity): Stage 2 Hypertension (>=140/90 mmHg)
    htn_140_90 = as.integer(SBP_mean >= 140 | DBP_mean >= 90),
    
    # Categorical Demographic & Socioeconomic Recoding
    Sex = factor(RIAGENDR, levels = c(1, 2), labels = c("Male", "Female")),
    Race_Eth = factor(
      RIDRETH3,
      levels = c(1, 2, 3, 4, 6, 7),
      labels = c("Mexican_American", "Other_Hispanic", "NH_White", "NH_Black", "NH_Asian", "Other_Multi")
    ),
    Education = factor(
      case_when(
        DMDEDUC2 %in% c(1, 2) ~ "Less_than_HS",
        DMDEDUC2 == 3         ~ "HS_Grad_GED",
        DMDEDUC2 == 4         ~ "Some_College_AA",
        DMDEDUC2 == 5         ~ "College_Grad_Plus",
        TRUE                  ~ NA_character_
      ),
      levels = c("Less_than_HS", "HS_Grad_GED", "Some_College_AA", "College_Grad_Plus")
    ),
    Marital_Status = factor(
      case_when(
        DMDMARTZ == 1 ~ "Married_Partner",
        DMDMARTZ == 2 ~ "Widowed_Div_Sep",
        DMDMARTZ == 3 ~ "Never_Married",
        TRUE          ~ NA_character_
      ),
      levels = c("Married_Partner", "Widowed_Div_Sep", "Never_Married")
    ),
    US_Born = as.integer(DMDBORN4 == 1),
    Age_Group = cut(RIDAGEYR, breaks = c(17, 29, 39, 49, 59, 69, 100),
                    labels = c("18-29", "30-39", "40-49", "50-59", "60-69", "70+")),
    
    # Non-Invasive Anthropometric Derived Indices
    WHR  = BMXWAIST / BMXHIP,                # Waist-to-Hip Ratio
    WHtR = BMXWAIST / BMXHT,                 # Waist-to-Height Ratio
    ABSI = (BMXWAIST / 100) / ((BMXBMI^(2/3)) * ((BMXHT / 100)^(1/2))), # A Body Shape Index
    BRI  = 364.2 - 365.5 * sqrt(pmax(0, 1 - (((BMXWAIST / (2 * pi))^2) / ((0.5 * BMXHT)^2)))), # Body Roundness Index
    BMI_Class = factor(
      case_when(
        BMXBMI < 18.5 ~ "Underweight",
        BMXBMI < 25.0 ~ "Normal",
        BMXBMI < 30.0 ~ "Overweight",
        BMXBMI >= 30  ~ "Obese",
        TRUE          ~ NA_character_
      ),
      levels = c("Normal", "Underweight", "Overweight", "Obese")
    )
  )

# Complete-case modeling frame for strictly non-invasive predictors
# (Note: Pulse rate PLS_mean is excluded from primary features so models strictly
#  rely on demographics/SES/anthropometrics without cuff/oscillometric outputs)
raw_predictors <- c(
  "RIDAGEYR", "Sex", "Race_Eth", "Education", "Marital_Status", "US_Born",
  "DMDHHSIZ", "INDFMPIR", "BMXWT", "BMXHT", "BMXBMI", "BMXWAIST", "BMXHIP",
  "BMXARMC", "BMXARML", "BMXLEG", "WHR", "WHtR", "ABSI", "BRI"
)

df_model <- df_clean |>
  select(SEQN, SDMVSTRA, SDMVPSU, WTMEC2YR, SBP_mean, DBP_mean, PLS_mean,
         htn_130_80, htn_140_90, Age_Group, BMI_Class, all_of(raw_predictors)) |>
  drop_na(all_of(raw_predictors))

message(sprintf("   -> Analytic Cohort (Adults >=18, Complete Non-Invasive): N = %d", nrow(df_model)))
message(sprintf("   -> Stage 1+ Hypertension (>=130/80) Prevalence (Unweighted): %.1f%%",
                mean(df_model$htn_130_80) * 100))

# ==============================================================================
# 3. COMPLEX SURVEY-WEIGHTED STATISTICAL ANALYSIS (survey) ---------------------
# ==============================================================================
message(">>> [Step 2/9] Running NHANES Complex Survey-Weighted Regression...")

options(survey.lonely.psu = "adjust")
nhanes_design <- svydesign(
  id      = ~SDMVPSU,
  strata  = ~SDMVSTRA,
  weights = ~WTMEC2YR,
  nest    = TRUE,
  data    = df_model
)

# Survey-weighted multivariable logistic regression
svy_fit <- svyglm(
  htn_130_80 ~ RIDAGEYR + Sex + Race_Eth + Education + Marital_Status +
    INDFMPIR + BMXBMI + WHtR + WHR + BMXARMC,
  design = nhanes_design,
  family = quasibinomial()
)

svy_coef_df <- as.data.frame(summary(svy_fit)$coefficients) |>
  rownames_to_column("Term") |>
  as_tibble() |>
  rename(Estimate = Estimate, SE = `Std. Error`, t_value = `t value`, p_value = `Pr(>|t|)`) |>
  mutate(
    OR        = round(exp(Estimate), 4),
    CI95_Low  = round(exp(Estimate - 1.96 * SE), 4),
    CI95_High = round(exp(Estimate + 1.96 * SE), 4),
    p_value   = signif(p_value, 4)
  )

# Survey-weighted prevalence by demographic strata
svy_prev_sex  <- as_tibble(svyby(~htn_130_80, ~Sex, nhanes_design, svymean))
svy_prev_race <- as_tibble(svyby(~htn_130_80, ~Race_Eth, nhanes_design, svymean))
svy_prev_age  <- as_tibble(svyby(~htn_130_80, ~Age_Group, nhanes_design, svymean))
svy_prev_bmi  <- as_tibble(svyby(~htn_130_80, ~BMI_Class, nhanes_design, svymean))

# ==============================================================================
# 4. DESIGN MATRIX & 70 / 15 / 15 STRATIFIED TRAIN / CALIB / TEST SPLIT --------
# ==============================================================================
message(">>> [Step 3/9] Preparing Design Matrix & Stratified 70/15/15 Split...")

mm_formula <- ~ RIDAGEYR + Sex + Race_Eth + Education + Marital_Status +
  US_Born + DMDHHSIZ + INDFMPIR + BMXWT + BMXHT + BMXBMI + BMXWAIST +
  BMXHIP + BMXARMC + BMXARML + BMXLEG + WHR + WHtR + ABSI + BRI

X_all <- model.matrix(mm_formula, data = df_model)[, -1] # drop intercept
y_all <- df_model$htn_130_80
w_all <- df_model$WTMEC2YR / mean(df_model$WTMEC2YR)     # normalized survey weights

# Stratified split preserving outcome prevalence
pos_idx <- which(y_all == 1)
neg_idx <- which(y_all == 0)

split_grp <- function(idxs) {
  idxs <- sample(idxs)
  n <- length(idxs)
  n_tr <- floor(0.70 * n)
  n_ca <- floor(0.15 * n)
  list(
    tr = idxs[1:n_tr],
    ca = idxs[(n_tr + 1):(n_tr + n_ca)],
    te = idxs[(n_tr + n_ca + 1):n]
  )
}

sp_p <- split_grp(pos_idx)
sp_n <- split_grp(neg_idx)

train_idx <- sample(c(sp_p$tr, sp_n$tr))
calib_idx <- sample(c(sp_p$ca, sp_n$ca))
test_idx  <- sample(c(sp_p$te, sp_n$te))

X_tr <- X_all[train_idx, ]; y_tr <- y_all[train_idx]; w_tr <- w_all[train_idx]
X_ca <- X_all[calib_idx, ]; y_ca <- y_all[calib_idx]
X_te <- X_all[test_idx, ];  y_te <- y_all[test_idx]

df_test_meta <- df_model[test_idx, ]

# Standardization strictly fitted on training fold
x_means <- colMeans(X_tr)
x_sds   <- apply(X_tr, 2, sd); x_sds[x_sds == 0] <- 1
scale_fn <- function(m) sweep(sweep(m, 2, x_means, "-"), 2, x_sds, "/")

X_tr_sc <- scale_fn(X_tr)
X_ca_sc <- scale_fn(X_ca)
X_te_sc <- scale_fn(X_te)

# ==============================================================================
# 5. TRAIN 6 DIVERSE BASE MODELS + META-ENSEMBLE -------------------------------
# ==============================================================================
message(">>> [Step 4/9] Training GLM, Elastic-Net, Random Forest, XGBoost, LightGBM...")

# 1. Weighted Logistic Regression Baseline
glm_df_tr <- as.data.frame(X_tr_sc) |> mutate(y = y_tr)
glm_fit   <- glm(y ~ ., data = glm_df_tr, weights = w_tr, family = quasibinomial())
p_glm_ca  <- as.numeric(predict(glm_fit, newdata = as.data.frame(X_ca_sc), type = "response"))
p_glm_te  <- as.numeric(predict(glm_fit, newdata = as.data.frame(X_te_sc), type = "response"))

# 2. Elastic-Net Penalized Logistic Regression (glmnet)
cv_enet   <- cv.glmnet(X_tr_sc, y_tr, family = "binomial", alpha = 0.5, weights = w_tr, nfolds = 5)
p_enet_ca <- as.numeric(predict(cv_enet, newx = X_ca_sc, s = "lambda.min", type = "response"))
p_enet_te <- as.numeric(predict(cv_enet, newx = X_te_sc, s = "lambda.min", type = "response"))

# 3. Random Forest (ranger)
rf_df_tr <- as.data.frame(X_tr) |> mutate(y = factor(y_tr))
rf_fit   <- ranger(y ~ ., data = rf_df_tr, num.trees = 400, case.weights = w_tr,
                   probability = TRUE, seed = 2026)
p_rf_ca  <- predict(rf_fit, data = as.data.frame(X_ca))$predictions[, 2]
p_rf_te  <- predict(rf_fit, data = as.data.frame(X_te))$predictions[, 2]

# 4. XGBoost
dtrain_xgb <- xgb.DMatrix(data = X_tr, label = y_tr, weight = w_tr)
xgb_fit <- xgb.train(
  params = list(
    objective = "binary:logistic", eval_metric = "auc",
    eta = 0.03, max_depth = 4, subsample = 0.8, colsample_bytree = 0.8
  ),
  data = dtrain_xgb, nrounds = 300, verbose = 0
)
p_xgb_ca <- predict(xgb_fit, X_ca)
p_xgb_te <- predict(xgb_fit, X_te)

# 5. LightGBM
dtrain_lgb <- lgb.Dataset(data = X_tr, label = y_tr, weight = w_tr)
lgb_fit <- lgb.train(
  params = list(
    objective = "binary", metric = "auc",
    learning_rate = 0.03, num_leaves = 15, feature_fraction = 0.8,
    bagging_fraction = 0.8, bagging_freq = 1, verbose = -1
  ),
  data = dtrain_lgb, nrounds = 300
)
p_lgb_ca <- predict(lgb_fit, X_ca)
p_lgb_te <- predict(lgb_fit, X_te)

# 6. Deep Tabular Residual Neural Network (torch / LibTorch)
message(">>> [Step 5/9] Training Deep Tabular ResNet (PyTorch / LibTorch)...")

X_tr_t <- torch_tensor(X_tr_sc, dtype = torch_float())
Y_tr_t <- torch_tensor(matrix(y_tr, ncol = 1), dtype = torch_float())
X_ca_t <- torch_tensor(X_ca_sc, dtype = torch_float())
X_te_t <- torch_tensor(X_te_sc, dtype = torch_float())

TabResBlock <- nn_module(
  "TabResBlock",
  initialize = function(dim, dropout = 0.25) {
    self$norm1 <- nn_layer_norm(dim)
    self$fc1   <- nn_linear(dim, dim)
    self$act   <- nn_silu()
    self$drop  <- nn_dropout(dropout)
    self$fc2   <- nn_linear(dim, dim)
  },
  forward = function(x) x + self$fc2(self$drop(self$act(self$fc1(self$norm1(x)))))
)

TabularResNet <- nn_module(
  "TabularResNet",
  initialize = function(in_features, hidden_dim = 64) {
    self$inp  <- nn_linear(in_features, hidden_dim)
    self$b1   <- TabResBlock(hidden_dim, dropout = 0.25)
    self$b2   <- TabResBlock(hidden_dim, dropout = 0.25)
    self$norm <- nn_layer_norm(hidden_dim)
    self$out  <- nn_linear(hidden_dim, 1)
  },
  forward = function(x) self$out(self$norm(self$b2(self$b1(self$inp(x)))))
)

dl_model  <- TabularResNet(in_features = ncol(X_tr_sc), hidden_dim = 64)
optimizer <- optim_adamw(dl_model$parameters, lr = 0.002, weight_decay = 1e-4)
criterion <- nn_bce_with_logits_loss()

batch_size <- 128
n_epochs   <- 30
dl_history <- tibble(Epoch = integer(), Train_BCE = numeric(), Val_BCE = numeric(), Val_AUC = numeric())

for (ep in seq_len(n_epochs)) {
  dl_model$train()
  perm <- sample(seq_len(nrow(X_tr_sc)))
  ep_loss <- 0
  nb <- ceiling(length(perm) / batch_size)
  for (b in seq_len(nb)) {
    bi <- perm[((b - 1) * batch_size + 1):min(b * batch_size, length(perm))]
    optimizer$zero_grad()
    loss <- criterion(dl_model(X_tr_t[bi, ]), Y_tr_t[bi, ])
    loss$backward()
    optimizer$step()
    ep_loss <- ep_loss + loss$item()
  }
  dl_model$eval()
  with_no_grad({
    ca_logits <- dl_model(X_ca_t)
    ca_loss   <- criterion(ca_logits, torch_tensor(matrix(y_ca, ncol = 1), dtype = torch_float()))$item()
    ca_probs  <- as.numeric(torch_sigmoid(ca_logits)$cpu())
    ca_auc    <- as.numeric(pROC::auc(y_ca, ca_probs, quiet = TRUE))
  })
  dl_history <- bind_rows(
    dl_history,
    tibble(Epoch = ep, Train_BCE = round(ep_loss / nb, 4),
           Val_BCE = round(ca_loss, 4), Val_AUC = round(ca_auc, 4))
  )
}

dl_model$eval()
with_no_grad({
  p_dl_ca <- as.numeric(torch_sigmoid(dl_model(X_ca_t))$cpu())
  p_dl_te <- as.numeric(torch_sigmoid(dl_model(X_te_t))$cpu())
})

# 7. Calibrated Stacking Meta-Ensemble
p_ens_ca <- 0.20 * p_enet_ca + 0.15 * p_rf_ca + 0.25 * p_xgb_ca + 0.25 * p_lgb_ca + 0.15 * p_dl_ca
p_ens_te <- 0.20 * p_enet_te + 0.15 * p_rf_te + 0.25 * p_xgb_te + 0.25 * p_lgb_te + 0.15 * p_dl_te

# ==============================================================================
# 6. EVALUATION, TREESHAP, CONFORMAL PREDICTION, DCA & FAIRNESS AUDIT ----------
# ==============================================================================
message(">>> [Step 6/9] Computing Metrics, TreeSHAP, Conformal Bands, DCA & Fairness...")

eval_model <- function(y_true, p_hat, name) {
  r_obj  <- pROC::roc(y_true, p_hat, quiet = TRUE)
  ci_a   <- as.numeric(pROC::ci.auc(r_obj))
  pr_o   <- PRROC::pr.curve(scores.class0 = p_hat[y_true == 1], scores.class1 = p_hat[y_true == 0])
  best_t <- pROC::coords(r_obj, "best", best.method = "youden", ret = "threshold")[[1]][1]
  pb     <- as.integer(p_hat >= best_t)
  tp <- sum(pb == 1 & y_true == 1); tn <- sum(pb == 0 & y_true == 0)
  fp <- sum(pb == 1 & y_true == 0); fn <- sum(pb == 0 & y_true == 1)
  sens <- tp / max(1, tp + fn); spec <- tn / max(1, tn + fp)
  ppv  <- tp / max(1, tp + fp); npv  <- tn / max(1, tn + fn)
  f1   <- 2 * ppv * sens / max(1e-8, ppv + sens)
  brier <- mean((p_hat - y_true)^2)
  tibble(
    Architecture = name,
    ROC_AUC      = round(ci_a[2], 4),
    AUC_95_Low   = round(ci_a[1], 4),
    AUC_95_High  = round(ci_a[3], 4),
    PR_AUC       = round(pr_o$auc.integral, 4),
    Brier_Score  = round(brier, 4),
    Youden_Thr   = round(best_t, 4),
    Sensitivity  = round(sens, 4),
    Specificity  = round(spec, 4),
    PPV          = round(ppv, 4),
    NPV          = round(npv, 4),
    F1_Score     = round(f1, 4)
  )
}

bench_df <- bind_rows(
  eval_model(y_te, p_glm_te,  "1_Survey_Weighted_GLM"),
  eval_model(y_te, p_enet_te, "2_Elastic_Net"),
  eval_model(y_te, p_rf_te,   "3_Random_Forest"),
  eval_model(y_te, p_xgb_te,  "4_XGBoost"),
  eval_model(y_te, p_lgb_te,  "5_LightGBM"),
  eval_model(y_te, p_dl_te,   "6_Deep_Tabular_ResNet"),
  eval_model(y_te, p_ens_te,  "7_Meta_Ensemble")
)

# Exact TreeSHAP on Held-Out Test Set (LightGBM)
sv_lgb <- shapviz(lgb_fit, X_pred = X_te, X = as.data.frame(X_te))
shap_imp_df <- tibble(
  Feature          = colnames(sv_lgb$S),
  Mean_Abs_SHAP    = round(colMeans(abs(sv_lgb$S)), 4),
  Mean_Signed_SHAP = round(colMeans(sv_lgb$S), 4)
) |> arrange(desc(Mean_Abs_SHAP))

# Split Conformal Prediction (90% Nominal Coverage)
alpha      <- 0.10
cal_scores <- abs(y_ca - p_ens_ca)
q_hat      <- as.numeric(quantile(cal_scores, probs = ceiling((length(y_ca) + 1) * (1 - alpha)) / length(y_ca)))

df_test_res <- df_test_meta |>
  mutate(
    p_ens      = p_ens_te,
    p_lgb      = p_lgb_te,
    p_xgb      = p_xgb_te,
    p_dl       = p_dl_te,
    conf_low   = pmax(0, p_ens - q_hat),
    conf_high  = pmin(1, p_ens + q_hat),
    covered_90 = as.integer(htn_130_80 >= conf_low & htn_130_80 <= conf_high)
  )

# Calibration Deciles
calib_deciles_df <- tibble(y = y_te, p = p_ens_te) |>
  mutate(Decile = ntile(p, 10)) |>
  group_by(Decile) |>
  summarise(
    N = n(),
    Mean_Pred = round(mean(p), 4),
    Obs_Rate  = round(mean(y), 4),
    Abs_Err   = round(abs(mean(p) - mean(y)), 4),
    .groups   = "drop"
  )

# Decision Curve Analysis (DCA)
calc_dca <- function(y_true, p_hat, label, thresholds = seq(0.05, 0.85, by = 0.02)) {
  N <- length(y_true)
  purrr::map_dfr(thresholds, function(pt) {
    tp <- sum(p_hat >= pt & y_true == 1)
    fp <- sum(p_hat >= pt & y_true == 0)
    nb <- (tp / N) - (fp / N) * (pt / (1 - pt))
    tibble(Threshold = pt, Net_Benefit = nb, Strategy = label)
  })
}

prev_te <- mean(y_te)
dca_df <- bind_rows(
  calc_dca(y_te, p_ens_te,  "Meta-Ensemble"),
  calc_dca(y_te, p_lgb_te,  "LightGBM"),
  calc_dca(y_te, p_enet_te, "Elastic-Net"),
  tibble(Threshold = seq(0.05, 0.85, by = 0.02), Net_Benefit = 0, Strategy = "Treat None"),
  tibble(Threshold = seq(0.05, 0.85, by = 0.02),
         Net_Benefit = prev_te - (1 - prev_te) * (Threshold / (1 - Threshold)),
         Strategy = "Treat All")
)

# Subgroup Fairness Audit (Sex x Race/Ethnicity)
fairness_sex_df <- df_test_res |>
  group_by(Sex) |>
  summarise(
    N = n(),
    Obs_Prev = round(mean(htn_130_80), 4),
    Mean_Pred = round(mean(p_ens), 4),
    Brier = round(mean((p_ens - htn_130_80)^2), 4),
    AUC = round(as.numeric(pROC::auc(htn_130_80, p_ens, quiet = TRUE)), 4),
    Conformal_Cov_Pct = round(mean(covered_90) * 100, 2),
    .groups = "drop"
  )

fairness_race_df <- df_test_res |>
  group_by(Race_Eth) |>
  summarise(
    N = n(),
    Obs_Prev = round(mean(htn_130_80), 4),
    Mean_Pred = round(mean(p_ens), 4),
    Brier = round(mean((p_ens - htn_130_80)^2), 4),
    AUC = round(as.numeric(pROC::auc(htn_130_80, p_ens, quiet = TRUE)), 4),
    Conformal_Cov_Pct = round(mean(covered_90) * 100, 2),
    .groups = "drop"
  )

# ==============================================================================
# 7. EXPORT 20 PUBLICATION-GRADE CSV TABLES ------------------------------------
# ==============================================================================
message(">>> [Step 7/9] Exporting 20 CSV Tables...")

tables_export <- list(
  "Table_01_Analytic_Cohort_Summary.csv" = df_model |>
    summarise(
      N_Total = n(),
      Mean_Age = round(mean(RIDAGEYR), 2), SD_Age = round(sd(RIDAGEYR), 2),
      Mean_SBP = round(mean(SBP_mean), 2), Mean_DBP = round(mean(DBP_mean), 2),
      Mean_BMI = round(mean(BMXBMI), 2), Mean_WHtR = round(mean(WHtR), 3),
      Prev_HTN_130_80_Pct = round(mean(htn_130_80) * 100, 2),
      Prev_HTN_140_90_Pct = round(mean(htn_140_90) * 100, 2)
    ),
  "Table_02_Survey_Weighted_Logistic_OR.csv"          = svy_coef_df,
  "Table_03_Survey_Prevalence_By_Sex.csv"             = svy_prev_sex,
  "Table_04_Survey_Prevalence_By_Race.csv"            = svy_prev_race,
  "Table_05_Survey_Prevalence_By_Age.csv"             = svy_prev_age,
  "Table_06_Survey_Prevalence_By_BMI.csv"             = svy_prev_bmi,
  "Table_07_ML_DL_HeldOut_Benchmarks.csv"             = bench_df,
  "Table_08_Deep_ResNet_Training_History.csv"         = dl_history,
  "Table_09_TreeSHAP_Global_Importance.csv"           = shap_imp_df,
  "Table_10_Calibration_Deciles_Meta_Ensemble.csv"    = calib_deciles_df,
  "Table_11_Decision_Curve_Net_Benefit.csv"           = dca_df,
  "Table_12_Fairness_Audit_By_Sex.csv"                = fairness_sex_df,
  "Table_13_Fairness_Audit_By_Race.csv"               = fairness_race_df,
  "Table_14_Fairness_Audit_By_Age_Group.csv"          = df_test_res |>
    group_by(Age_Group) |>
    summarise(N = n(), Obs_Prev = round(mean(htn_130_80), 4), Mean_Pred = round(mean(p_ens), 4),
              Brier = round(mean((p_ens - htn_130_80)^2), 4), .groups = "drop"),
  "Table_15_BP_Summary_By_BMI_Class.csv"              = df_model |>
    group_by(BMI_Class) |>
    summarise(N = n(), Mean_SBP = round(mean(SBP_mean), 2), Mean_DBP = round(mean(DBP_mean), 2),
              HTN_130_80_Pct = round(mean(htn_130_80) * 100, 1), .groups = "drop"),
  "Table_16_BP_Summary_By_Education.csv"              = df_model |>
    group_by(Education) |>
    summarise(N = n(), Mean_SBP = round(mean(SBP_mean), 2), Mean_DBP = round(mean(DBP_mean), 2),
              HTN_130_80_Pct = round(mean(htn_130_80) * 100, 1), .groups = "drop"),
  "Table_17_BP_Summary_By_WHtR_Quartile.csv"          = df_model |>
    mutate(WHtR_Q = paste0("Q", ntile(WHtR, 4))) |> group_by(WHtR_Q) |>
    summarise(N = n(), Mean_WHtR = round(mean(WHtR), 3), Mean_SBP = round(mean(SBP_mean), 2),
              HTN_130_80_Pct = round(mean(htn_130_80) * 100, 1), .groups = "drop"),
  "Table_18_BP_Summary_By_Income_PIR_Quartile.csv"    = df_model |>
    mutate(PIR_Q = paste0("Q", ntile(INDFMPIR, 4))) |> group_by(PIR_Q) |>
    summarise(N = n(), Mean_PIR = round(mean(INDFMPIR), 2),
              HTN_130_80_Pct = round(mean(htn_130_80) * 100, 1), .groups = "drop"),
  "Table_19_Conformal_Prediction_Summary.csv"         = tibble(
    Metric = c("Nominal_Coverage_Pct", "Empirical_Coverage_Pct", "Conformal_qHat", "Mean_Interval_Width"),
    Value  = round(c(90, mean(df_test_res$covered_90) * 100, q_hat,
                     mean(df_test_res$conf_high - df_test_res$conf_low)), 4)
  ),
  "Table_20_Reproducibility_Audit_Log.csv"            = tibble(
    Metric = c("Total_Clean_N", "Train_N", "Calib_N", "Test_N", "Num_Features",
               "Meta_Ensemble_AUC", "Meta_Ensemble_Brier", "Random_Seed"),
    Value  = c(as.character(nrow(df_model)), as.character(length(train_idx)),
               as.character(length(calib_idx)), as.character(length(test_idx)),
               as.character(ncol(X_all)), as.character(bench_df$ROC_AUC[7]),
               as.character(bench_df$Brier_Score[7]), "2026")
  )
)

purrr::iwalk(tables_export, ~ write_csv(.x, file.path(paths$out_tables, .y)))

# ==============================================================================
# 8. RENDER 20 HIGH-RESOLUTION PUBLICATION FIGURES (300 DPI) -------------------
# ==============================================================================
message(">>> [Step 8/9] Rendering 20 High-Resolution Publication Figures (300 DPI)...")

save_fig <- function(plot_obj, fname, w = 8.5, h = 5.5) {
  ggsave(file.path(paths$out_figures, fname), plot = plot_obj, width = w, height = h, dpi = 300, bg = "white")
}

# Fig 01: Survey-Weighted Logistic Regression Odds Ratios Forest Plot
p01 <- svy_coef_df |> filter(Term != "(Intercept)") |>
  ggplot(aes(x = OR, y = reorder(Term, OR))) +
  geom_vline(xintercept = 1, linetype = "dashed", color = "grey40") +
  geom_pointrange(aes(xmin = CI95_Low, xmax = CI95_High), color = "#00468B", linewidth = 0.85) +
  labs(x = "Survey-Weighted Odds Ratio (95% CI)", y = NULL)
save_fig(p01, "Fig_01_Survey_Weighted_OR_Forest.png", 9.5, 6)

# Fig 02: Multi-Model ROC Curves
roc_list <- list(
  "Weighted GLM"   = pROC::roc(y_te, p_glm_te, quiet = TRUE),
  "Elastic-Net"    = pROC::roc(y_te, p_enet_te, quiet = TRUE),
  "Random Forest"  = pROC::roc(y_te, p_rf_te, quiet = TRUE),
  "XGBoost"        = pROC::roc(y_te, p_xgb_te, quiet = TRUE),
  "LightGBM"       = pROC::roc(y_te, p_lgb_te, quiet = TRUE),
  "Tabular ResNet" = pROC::roc(y_te, p_dl_te, quiet = TRUE),
  "Meta-Ensemble"  = pROC::roc(y_te, p_ens_te, quiet = TRUE)
)
roc_df <- purrr::imap_dfr(roc_list, ~ tibble(
  Model = sprintf("%s (%.3f)", .y, as.numeric(pROC::auc(.x))),
  FPR = 1 - .x$specificities, TPR = .x$sensitivities
))
p02 <- ggplot(roc_df, aes(x = FPR, y = TPR, color = Model)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "grey50") +
  geom_line(linewidth = 1.0) + scale_color_lancet() +
  labs(x = "False Positive Rate (1 - Specificity)", y = "True Positive Rate (Sensitivity)", color = "Model (AUC)")
save_fig(p02, "Fig_02_HeldOut_ROC_Curves.png")

# Fig 03: AUC DeLong CI Forest Plot
p03 <- ggplot(bench_df, aes(x = ROC_AUC, y = reorder(Architecture, ROC_AUC), color = Architecture)) +
  geom_pointrange(aes(xmin = AUC_95_Low, xmax = AUC_95_High), linewidth = 0.9) +
  scale_color_lancet() + theme(legend.position = "none") +
  labs(x = "Held-Out Test ROC-AUC (95% DeLong CI)", y = NULL)
save_fig(p03, "Fig_03_AUC_DeLong_Forest.png")

# Fig 04 & 05: Deep Tabular ResNet Convergence
p04 <- dl_history |> pivot_longer(c(Train_BCE, Val_BCE), names_to = "Split", values_to = "Loss") |>
  ggplot(aes(x = Epoch, y = Loss, color = Split)) + geom_line(linewidth = 1.1) + geom_point() +
  scale_color_lancet() + labs(x = "Epoch", y = "Binary Cross-Entropy Loss")
save_fig(p04, "Fig_04_ResNet_BCE_Convergence.png")

p05 <- ggplot(dl_history, aes(x = Epoch, y = Val_AUC)) +
  geom_line(color = "#AD002A", linewidth = 1.1) + geom_point(color = "#00468B", size = 2) +
  labs(x = "Epoch", y = "Validation ROC-AUC")
save_fig(p05, "Fig_05_ResNet_AUC_Trajectory.png")

# Fig 06-09: Exact TreeSHAP
p06 <- shap_imp_df |> slice_head(n = 15) |>
  ggplot(aes(x = Mean_Abs_SHAP, y = reorder(Feature, Mean_Abs_SHAP), fill = Mean_Signed_SHAP > 0)) +
  geom_col(width = 0.7) + scale_fill_lancet(labels = c("Lowers HTN Risk", "Raises HTN Risk")) +
  labs(x = "Mean |TreeSHAP| Attribution", y = NULL, fill = "Direction")
save_fig(p06, "Fig_06_TreeSHAP_Global_Importance.png", 9, 6)

p07 <- sv_importance(sv_lgb, kind = "beeswarm", max_display = 15) + theme_pub()
save_fig(p07, "Fig_07_TreeSHAP_Beeswarm.png", 9, 6)

p08 <- sv_dependence(sv_lgb, v = "RIDAGEYR", color_var = "WHtR") + theme_pub()
save_fig(p08, "Fig_08_TreeSHAP_Age_x_WHtR.png")

p09 <- sv_dependence(sv_lgb, v = "BMXBMI", color_var = "BMXWAIST") + theme_pub()
save_fig(p09, "Fig_09_TreeSHAP_BMI_x_Waist.png")

# Fig 10 & 11: Calibration & DCA
p10 <- ggplot(calib_deciles_df, aes(x = Mean_Pred, y = Obs_Rate)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "grey50") +
  geom_line(color = "#00468B", linewidth = 1.1) + geom_point(color = "#AD002A", size = 3) +
  labs(x = "Mean Predicted Hypertension Probability", y = "Observed Hypertension Rate")
save_fig(p10, "Fig_10_Meta_Ensemble_Calibration.png")

p11 <- ggplot(dca_df, aes(x = Threshold, y = Net_Benefit, color = Strategy)) +
  geom_line(linewidth = 1.0) + coord_cartesian(ylim = c(-0.05, prev_te + 0.05)) +
  scale_color_lancet() + labs(x = "Threshold Probability", y = "Net Benefit", color = "Strategy")
save_fig(p11, "Fig_11_Decision_Curve_Analysis.png")

# Fig 12 & 13: Fairness Audits
p12 <- ggplot(fairness_race_df, aes(x = reorder(Race_Eth, Brier), y = Brier, fill = Race_Eth)) +
  geom_col(width = 0.6) + scale_fill_lancet() + theme(legend.position = "none") +
  theme(axis.text.x = element_text(angle = 20, hjust = 1)) +
  labs(x = "Race / Ethnicity", y = "Brier Calibration Error (Lower is Better)")
save_fig(p12, "Fig_12_Fairness_Brier_By_Race.png")

p13 <- ggplot(fairness_sex_df, aes(x = Sex, y = AUC, fill = Sex)) +
  geom_col(width = 0.5) + scale_fill_lancet() + theme(legend.position = "none") +
  coord_cartesian(ylim = c(0.5, 1.0)) + labs(x = "Sex", y = "Held-Out ROC-AUC")
save_fig(p13, "Fig_13_Fairness_AUC_By_Sex.png")

# Fig 14: Conformal Coverage by Race
p14 <- ggplot(fairness_race_df, aes(x = Race_Eth, y = Conformal_Cov_Pct, fill = Race_Eth)) +
  geom_col(width = 0.6) + geom_hline(yintercept = 90, linetype = "dashed") +
  scale_fill_lancet() + theme(legend.position = "none", axis.text.x = element_text(angle = 20, hjust = 1)) +
  labs(x = "Race / Ethnicity", y = "Empirical 90% Conformal Coverage (%)")
save_fig(p14, "Fig_14_Conformal_Coverage_By_Race.png")

# Fig 15-19: Epidemiological & Anthropometric Distributions
p15 <- ggplot(svy_prev_age, aes(x = Age_Group, y = htn_130_80 * 100, fill = Age_Group)) +
  geom_col(width = 0.6) + scale_fill_lancet() + theme(legend.position = "none") +
  labs(x = "Age Group (Years)", y = "Survey-Weighted HTN Prevalence (%)")
save_fig(p15, "Fig_15_Survey_HTN_Prevalence_Age.png")

p16 <- ggplot(svy_prev_bmi, aes(x = BMI_Class, y = htn_130_80 * 100, fill = BMI_Class)) +
  geom_col(width = 0.6) + scale_fill_lancet() + theme(legend.position = "none") +
  labs(x = "BMI Category", y = "Survey-Weighted HTN Prevalence (%)")
save_fig(p16, "Fig_16_Survey_HTN_Prevalence_BMI.png")

p17 <- tables_export[["Table_17_BP_Summary_By_WHtR_Quartile.csv"]] |>
  ggplot(aes(x = WHtR_Q, y = HTN_130_80_Pct, fill = WHtR_Q)) +
  geom_col(width = 0.6) + scale_fill_lancet() + theme(legend.position = "none") +
  labs(x = "Waist-to-Height Ratio Quartile", y = "Hypertension Rate (%)")
save_fig(p17, "Fig_17_HTN_By_WHtR_Quartile.png")

p18 <- tables_export[["Table_16_BP_Summary_By_Education.csv"]] |>
  ggplot(aes(x = Education, y = HTN_130_80_Pct, fill = Education)) +
  geom_col(width = 0.6) + scale_fill_lancet() + theme(legend.position = "none") +
  theme(axis.text.x = element_text(angle = 20, hjust = 1)) +
  labs(x = "Education Level", y = "Hypertension Rate (%)")
save_fig(p18, "Fig_18_HTN_By_Education.png")

p19 <- tibble(Status = factor(y_te, labels = c("Normotensive", "Hypertensive")), Prob = p_ens_te) |>
  ggplot(aes(x = Prob, fill = Status)) + geom_density(alpha = 0.45) + scale_fill_lancet() +
  labs(x = "Predicted Hypertension Probability", y = "Density", fill = "Outcome")
save_fig(p19, "Fig_19_Predicted_Risk_Separation.png")

# Fig 20: 6-Panel Master Synthesis Figure
p20 <- (p01 + p02 + p06) / (p10 + p11 + p12) + plot_annotation(tag_levels = "A")
save_fig(p20, "Fig_20_NHANES_Hypertension_ML_DL_Master_Synthesis.png", 16, 10)

message(">>> PIPELINE COMPLETE! 20 CSV tables and 20 figures (300 DPI) saved in: ",
        file.path(project_dir, "hypertension_mldl_outputs"))