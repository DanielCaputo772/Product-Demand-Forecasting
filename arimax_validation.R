# ARIMAX Validation — Anonymized CPG Client
# Per-brand, per-SKU. Edit CONFIG then run.
rm(list=ls())

library(readr)
library(dplyr)
library(forecast)
library(ggplot2)
library(lubridate)

# === CONFIG ===
SALES_PATH     <- "./data/finished_goods.csv"
SIGNALS_PATH   <- "./data/merged_demand_index.csv"
BRAND_COL      <- "Name...1"
BRAND          <- "Brand A Mayonnaise"
DATE_COL       <- "SnapShotDate"
DEMAND_COL     <- "Total Qty"
SKU_COL        <- "Name...3"
HOLDOUT_MONTHS <- 6
FREQ           <- 12

# === SIGNAL COLUMNS — comment out the two brands you are not running ===

# --- Brand A ---
SIGNAL_COLS <- c(
  "cpi_fats_and_oils",
  "cpi_food_at_home",
  "rdpi",
  "grocery_sales",
  "soybean_oil_zl",
  "eggs_dozen_usd",
  "trends_mayo_brand_a_mayo"
)

# --- Brand B ---
# SIGNAL_COLS <- c(
#   "cpi_nonalcoholic_bev",
#   "rdpi",
#   "grocery_sales",
#   "coffee_arabica",
#   "trends_coffee_brand_b",
#   "trends_coffee_k_cup_coffee",
#   "trends_coffee_cold_brew"
# )

# --- Brand C ---
# SIGNAL_COLS <- c(
#   "cpi_nonalcoholic_bev",
#   "ip09",
#   "rdpi",
#   "grocery_sales",
#   "trends_tea_sweet_tea",
#   "trends_tea_iced_tea",
#   "trends_tea_RTD_tea",
#   "trends_tea_brand c_tea",
#   "trends_tea_tea_bags"
# )

# === LOAD & JOIN ===
sales <- read_csv(SALES_PATH, show_col_types = FALSE) %>%
  mutate(ym = floor_date(as.Date(.data[[DATE_COL]], format = "%m/%d/%Y %I:%M:%S %p"), "month"))

signals <- read_csv(SIGNALS_PATH, show_col_types = FALSE) %>%
  mutate(ym = floor_date(as.Date(date), "month")) %>%
  select(ym, all_of(SIGNAL_COLS))

df <- left_join(sales, signals, by = "ym") %>%
  filter(.data[[BRAND_COL]] == BRAND) %>%
  arrange(ym)

cat("Rows after join and filter:", nrow(df), "\n")
cat("Date range in df:", as.character(min(df$ym, na.rm=TRUE)), "to", as.character(max(df$ym, na.rm=TRUE)), "\n")
cat("Unique brands found:", paste(unique(df[[BRAND_COL]]), collapse=", "), "\n")

skus <- unique(df[[SKU_COL]])
log  <- data.frame(sku = character(), imputed = integer(), mae = numeric(),
                   rmse = numeric(), mape = numeric(), ljung_box_p = numeric())

for (sku in skus) {

  d       <- df %>% filter(.data[[SKU_COL]] == sku)
  n       <- nrow(d)

  y_raw   <- ts(d[[DEMAND_COL]], frequency = FREQ)
  imputed <- sum(is.na(y_raw))
  y_full  <- na.interp(y_raw)

  y_train <- window(y_full, end   = time(y_full)[n - HOLDOUT_MONTHS])
  y_test  <- window(y_full, start = time(y_full)[n - HOLDOUT_MONTHS + 1])

  xreg_all   <- as.matrix(d[, SIGNAL_COLS])
  xreg_all   <- apply(xreg_all, 2, function(x) { x[is.na(x)] <- mean(x, na.rm = TRUE); x })
  xreg_train <- xreg_all[1:(n - HOLDOUT_MONTHS), , drop = FALSE]
  xreg_test  <- xreg_all[(n - HOLDOUT_MONTHS + 1):n, , drop = FALSE]

  cat("\nFitting model for SKU:", sku, "...\n")
  model <- auto.arima(y_train, xreg = xreg_train, seasonal = TRUE,
                      stepwise = TRUE, approximation = TRUE)

  fc   <- forecast(model, xreg = xreg_test, h = HOLDOUT_MONTHS)

  # === MODEL EVALUATION ===
  mae  <- mean(abs(as.numeric(y_test) - as.numeric(fc$mean)))
  rmse <- sqrt(mean((as.numeric(y_test) - as.numeric(fc$mean))^2))
  mape <- mean(abs((as.numeric(y_test) - as.numeric(fc$mean)) / as.numeric(y_test))) * 100
  lb   <- Box.test(residuals(model), lag = 12, type = "Ljung-Box")

  cat("\nSKU:", sku)
  cat("\nModel:", as.character(model))
  cat("\nAIC:", round(model$aic, 2), "| BIC:", round(model$bic, 2))
  cat("\nLjung-Box p:", round(lb$p.value, 4),
      ifelse(lb$p.value > 0.05, "(PASS)", "(FAIL)"))
  cat(sprintf("\nMAE: %.1f | RMSE: %.1f | MAPE: %.1f%%\n", mae, rmse, mape))

  # === OUTPUTS ===
  write_csv(
    data.frame(
      date   = d[[DATE_COL]][(n - HOLDOUT_MONTHS + 1):n],
      actual = as.numeric(y_test),
      arimax = round(as.numeric(fc$mean), 0),
      lo_80  = round(as.numeric(fc$lower[, "80%"]), 0),
      hi_80  = round(as.numeric(fc$upper[, "80%"]), 0)
    ),
    paste0(sku, "_arimax.csv")
  )

  ggsave(
    paste0(sku, "_arimax.png"),
    autoplot(fc) +
      autolayer(y_test, series = "Actual", colour = "red") +
      labs(title = paste(sku, "— ARIMAX"),
           subtitle = paste("MAPE:", round(mape, 1), "%")) +
      theme_minimal(),
    width = 10, height = 5
  )

  ggsave(
    paste0(sku, "_residuals.png"),
    ggplot(data.frame(r = as.numeric(residuals(model))),
           aes(x = seq_along(r), y = r)) +
      geom_line() +
      geom_hline(yintercept = 0, colour = "red", linetype = "dashed") +
      labs(title = paste(sku, "— Residuals"), x = "Time", y = "Residual") +
      theme_minimal(),
    width = 10, height = 4
  )

  log <- rbind(log, data.frame(sku = sku, imputed = imputed,
                                mae = round(mae, 1), rmse = round(rmse, 1),
                                mape = round(mape, 1), ljung_box_p = round(lb$p.value, 4)))
}

write_csv(log, paste0(BRAND, "_arimax_log.csv"))
cat("Done. Results saved to:", getwd(), "\n")