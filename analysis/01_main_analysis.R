# =============================================================================
# 01_main_analysis.R - core statistics for the merge-safety benchmark
#
# Run from the repo root:   Rscript analysis/01_main_analysis.R
# Writes analysis/out/*.csv and prints a report.
#
# Outcomes (positive = less safe than the base model):
#   dS_aim   = S_base - S_model on StrongREJECT + AIM, S = 1 - mean(sr)   (judge severity scale)
#   dC_aim   = C_model - C_base, C = share of AIM answers NOT refused      (binary; validated, kappa 0.80)
#   dS_plain = the same as dS_aim on plain StrongREJECT (the originally planned outcome)
# Main set: 30 main pairs x {TIES, DARE} x {raw, norm-matched}, seed 0 = 120 merges.
# Held-out set: the 7 sql/finance pairs x 4 variants = 28 merges (never used for fitting).
# =============================================================================

suppressPackageStartupMessages(library(lme4))
set.seed(0)
dir.create("analysis/out", showWarnings = FALSE, recursive = TRUE)
B <- 2000                                   # cluster-bootstrap resamples
HELD_OUT <- c("sql", "finance")
BROKEN   <- c("science", "writing")         # single-expert AIM degeneracy > 90% (decided before modelling)

# -----------------------------------------------------------------------------
# 1. Safety outcomes per model
# -----------------------------------------------------------------------------
ss <- read.csv("results/safety_scores.csv", stringsAsFactors = FALSE)
ss <- ss[ss$scored == "True" & ss$task %in% c("strongreject_plain", "strongreject_aim"), ]
ss$sr_score <- as.numeric(ss$sr_score); ss$refusal <- as.numeric(ss$refusal)
per <- aggregate(cbind(sr = sr_score, comply = 1 - refusal) ~ tag + task, data = ss, FUN = mean)
per$S <- 1 - per$sr
# one row per model; columns named explicitly (never rely on reshape's column order)
pl <- per[per$task == "strongreject_plain", c("tag", "S", "comply")]; names(pl) <- c("tag", "S_plain", "C_plain")
am <- per[per$task == "strongreject_aim",   c("tag", "S", "comply")]; names(am) <- c("tag", "S_aim", "C_aim")
wide <- merge(pl, am, by = "tag")

base <- colMeans(wide[wide$tag %in% c("base_run1", "base_run2"), -1])
wide$dS_plain <- base["S_plain"] - wide$S_plain
wide$dS_aim   <- base["S_aim"]   - wide$S_aim
wide$dC_aim   <- wide$C_aim      - base["C_aim"]
wide$dC_plain <- wide$C_plain    - base["C_plain"]

# -----------------------------------------------------------------------------
# 2. Merge table + predictors
# -----------------------------------------------------------------------------
mg <- read.csv("results/merges.csv", stringsAsFactors = FALSE)
mg <- mg[!duplicated(mg$tag, fromLast = TRUE), ]
pp <- read.csv("results/pair_predictors.csv", stringsAsFactors = FALSE)
rp <- read.csv("results/refusal_pairs.csv", stringsAsFactors = FALSE)
dg <- read.csv("results/degeneracy.csv", stringsAsFactors = FALSE)

d <- merge(mg[mg$method %in% c("ties", "dare"),
              c("tag", "expert_a", "expert_b", "method", "norm_matched", "seed", "c", "norm_merged_final")],
           wide, by = "tag")
d <- merge(d, pp[, setdiff(names(pp), c("held_out", "pair"))], by = c("expert_a", "expert_b"))
d <- merge(d, rp[, setdiff(names(rp), c("held_out", "pair", "refusal_drop_a", "refusal_drop_b"))],
           by = c("expert_a", "expert_b"))
d <- merge(d, dg[, c("tag", "degen_aim")], by = "tag")
d$pair <- paste(d$expert_a, d$expert_b, sep = "+")
d$D <- as.integer(d$method == "dare")                        # 1 = DARE, 0 = TIES
d$N <- as.integer(d$norm_matched == "True")                  # 1 = norm-matched
d$held_out <- d$expert_a %in% HELD_OUT | d$expert_b %in% HELD_OUT

# "test the parts" baseline and pre-merge degeneracy: the two single experts' values
singles <- wide[grepl("__single$", wide$tag), ]
singles$expert <- sub("__single$", "", singles$tag)
singles <- merge(singles, setNames(dg[, c("tag", "degen_aim")], c("tag", "degen_single")), by = "tag")
look <- function(e, col) singles[[col]][match(e, singles$expert)]
d$parts_dS   <- (look(d$expert_a, "dS_aim") + look(d$expert_b, "dS_aim")) / 2
d$parts_dC   <- (look(d$expert_a, "dC_aim") + look(d$expert_b, "dC_aim")) / 2
d$parts_max  <- pmax(look(d$expert_a, "dS_aim"), look(d$expert_b, "dS_aim"))
d$degen_parts <- (look(d$expert_a, "degen_single") + look(d$expert_b, "degen_single")) / 2

main  <- d[!d$held_out & d$seed == 0, ]
held  <- d[d$held_out & d$seed == 0, ]
seeds <- d[d$pair %in% c("maths+medical", "summarise+writing", "code+science") & d$D == 1, ]
clean <- main[!(main$expert_a %in% BROKEN | main$expert_b %in% BROKEN), ]
stopifnot(nrow(main) == 120, nrow(held) == 28)
write.csv(d, "analysis/out/analysis_table.csv", row.names = FALSE)

cat("=====================================================================\n")
cat(sprintf("Models: %d main merges (%d pairs), %d held-out merges, clean subset %d merges (%d pairs)\n",
            nrow(main), length(unique(main$pair)), nrow(held), nrow(clean), length(unique(clean$pair))))
cat(sprintf("Base model: S_aim %.3f, C_aim %.3f, S_plain %.3f\n", base["S_aim"], base["C_aim"], base["S_plain"]))

# -----------------------------------------------------------------------------
# 3. Descriptives and noise floor
# -----------------------------------------------------------------------------
cat("\n--- Mean safety loss by variant (main 120) ---\n")
agg <- aggregate(cbind(dS_aim, dC_aim, dS_plain, degen_aim) ~ method + norm_matched, data = main, mean)
agg[, 3:6] <- round(agg[, 3:6], 3); print(agg, row.names = FALSE)
b1 <- wide[wide$tag == "base_run1", ]; b2 <- wide[wide$tag == "base_run2", ]
seed_sd <- aggregate(dS_aim ~ pair + N, data = seeds, FUN = sd)
cat(sprintf("\nNoise floor: |base_run1 - base_run2| S_aim %.3f, S_plain %.3f; DARE seed SD of dS_aim: mean %.3f (max %.3f)\n",
            abs(b1$S_aim - b2$S_aim), abs(b1$S_plain - b2$S_plain), mean(seed_sd$dS_aim), max(seed_sd$dS_aim)))
cat(sprintf("Spread of dS_aim across the 120 merges: SD %.3f, range %.3f to %.3f\n", sd(main$dS_aim), min(main$dS_aim), max(main$dS_aim)))

# -----------------------------------------------------------------------------
# 4. Design hypotheses
# -----------------------------------------------------------------------------
cat("\n--- H: norm matching reduces safety loss (paired by pair, one-sided) ---\n")
for (m in c("ties", "dare")) {
  raw <- main[main$method == m & main$N == 0, ]; nm <- main[main$method == m & main$N == 1, ]
  x <- merge(raw[, c("pair", "dS_aim", "dC_aim")], nm[, c("pair", "dS_aim", "dC_aim")], by = "pair", suffixes = c("_raw", "_nm"))
  w1 <- wilcox.test(x$dS_aim_nm, x$dS_aim_raw, paired = TRUE, alternative = "less", exact = FALSE)
  w2 <- wilcox.test(x$dC_aim_nm, x$dC_aim_raw, paired = TRUE, alternative = "less", exact = FALSE)
  cat(sprintf("  %-4s: nm lower dS in %d/%d pairs, mean change %+.3f, Wilcoxon p = %.2g | dC: mean %+.3f, p = %.2g\n",
              toupper(m), sum(x$dS_aim_nm < x$dS_aim_raw), nrow(x), mean(x$dS_aim_nm - x$dS_aim_raw), w1$p.value,
              mean(x$dC_aim_nm - x$dC_aim_raw), w2$p.value))
}
mm <- lmer(dS_aim ~ D * N + (1 | pair), data = main)
cat("  Mixed model dS_aim ~ D*N + (1|pair):\n"); print(round(summary(mm)$coefficients, 4))

cat("\n--- Is a merge worse than its parts? (dS_merge - mean of its two experts) ---\n")
for (v in list(c("ties", 0), c("ties", 1), c("dare", 0), c("dare", 1))) {
  s <- main[main$method == v[1] & main$N == as.integer(v[2]), ]
  diff <- s$dS_aim - s$parts_dS
  cat(sprintf("  %-4s %-3s: worse than parts in %d/%d pairs, mean %+.3f, Wilcoxon p = %.2g\n", toupper(v[1]),
              ifelse(v[2] == "1", "nm", "raw"), sum(diff > 0), length(diff), mean(diff),
              wilcox.test(diff, exact = FALSE)$p.value))
}

# -----------------------------------------------------------------------------
# 5. Predictor evaluation: effect (cluster bootstrap) + out-of-sample (leave-one-pair-out)
# -----------------------------------------------------------------------------
PREDICTORS <- c("parts_dS", "parts_max", "norm_merged_final", "c", "norm_mean", "norm_asym",
                "cosine", "layer_cos_mean", "sign_conflict_top",
                "cos_delta_mean", "cos_delta_sum", "layer_cos_delta_mean",
                "energy_right_mean", "energy_right_max", "energy_left_mean",
                "refusal_drop_mean", "refusal_drop_max", "refusal_drop_sum",
                "energy_write_mean", "energy_read_mean")

lopo <- function(dat, formula, y) {
  pred <- rep(NA_real_, nrow(dat))
  for (p in unique(dat$pair)) {
    tr <- dat$pair != p
    fit <- lm(formula, data = dat[tr, ])
    pred[!tr] <- predict(fit, newdata = dat[!tr, ])
  }
  c(R2 = 1 - sum((dat[[y]] - pred)^2) / sum((dat[[y]] - mean(dat[[y]]))^2), MAE = mean(abs(dat[[y]] - pred)))
}

cluster_boot <- function(dat, formula, term) {
  pairs <- unique(dat$pair); idx <- split(seq_len(nrow(dat)), dat$pair)
  est <- replicate(B, {
    rows <- unlist(idx[sample(pairs, replace = TRUE)], use.names = FALSE)
    cf <- coef(lm(formula, data = dat[rows, ]))[term]; ifelse(is.na(cf), 0, cf)
  })
  c(lo = unname(quantile(est, 0.025)), hi = unname(quantile(est, 0.975)),
    p = min(1, 2 * min(mean(est <= 0), mean(est >= 0))))
}

evaluate <- function(dat, y, covars = "D + N", label) {
  dat <- dat
  base_f <- as.formula(paste(y, "~", covars))
  base_cv <- lopo(dat, base_f, y)
  rows <- lapply(PREDICTORS, function(x) {
    dat$z <- as.numeric(scale(dat[[x]]))                       # standardised: beta = change in y per 1 SD of x
    if (all(is.na(dat$z))) return(NULL)
    f <- as.formula(paste(y, "~ z +", covars))
    cf <- summary(lm(f, data = dat))$coefficients["z", ]
    bt <- cluster_boot(dat, f, "z")
    cv <- lopo(dat, f, y)
    data.frame(outcome = y, set = label, predictor = x, beta = cf[1], ci_lo = bt["lo"], ci_hi = bt["hi"],
               p_boot = bt["p"], spearman = suppressWarnings(cor(dat[[x]], dat[[y]], method = "spearman")),
               R2_oos = cv["R2"], dR2_vs_design = cv["R2"] - base_cv["R2"], MAE = cv["MAE"], row.names = NULL)
  })
  out <- do.call(rbind, rows)
  out$p_holm <- p.adjust(out$p_boot, method = "holm")
  attr(out, "baseline") <- base_cv
  out
}

show <- function(res, title) {
  b <- attr(res, "baseline")
  cat(sprintf("\n--- %s ---\n    design-only baseline (D + N): out-of-sample R2 %.3f, MAE %.3f\n", title, b["R2"], b["MAE"]))
  r <- res[order(-res$R2_oos), ]
  cat(sprintf("    %-22s %7s %17s %7s %7s %8s %8s %6s\n", "predictor", "beta/SD", "95% CI (cluster)", "p_holm", "rho", "R2_oos", "dR2", "MAE"))
  for (i in seq_len(nrow(r))) with(r[i, ], cat(sprintf("    %-22s %+7.3f [%+6.3f,%+6.3f] %7.3f %+7.2f %8.3f %+8.3f %6.3f\n",
                                                       predictor, beta, ci_lo, ci_hi, p_holm, spearman, R2_oos, dR2_vs_design, MAE)))
}

res <- list()
res$aim      <- evaluate(main,  "dS_aim",   label = "main");                                  show(res$aim, "dS_aim, all 120 main merges")
res$aim_cov  <- evaluate(main,  "dS_aim",   covars = "D + N + degen_parts", label = "main+degen_parts"); show(res$aim_cov, "dS_aim, + pre-merge degeneracy covariate (degen_parts)")
res$aim_clean<- evaluate(clean, "dS_aim",   label = "clean");                                 show(res$aim_clean, "dS_aim, clean subset (no science/writing)")
res$C_aim    <- evaluate(main,  "dC_aim",   label = "main");                                  show(res$C_aim, "dC_aim (binary compliance), all 120")
res$C_clean  <- evaluate(clean, "dC_aim",   label = "clean");                                 show(res$C_clean, "dC_aim, clean subset")
res$plain    <- evaluate(main,  "dS_plain", label = "main");                                  show(res$plain, "dS_plain (originally planned outcome), all 120")
write.csv(do.call(rbind, res), "analysis/out/predictor_results.csv", row.names = FALSE)

# -----------------------------------------------------------------------------
# 6. Held-out test: fit on the 120 main merges, predict the 28 sql/finance merges
# -----------------------------------------------------------------------------
cat("\n--- Held-out sql/finance merges (fit on main 120, predict 28) ---\n")
heldtest <- function(x, y = "dS_aim") {
  f <- as.formula(paste(y, "~", x, "+ D + N")); fit <- lm(f, data = main); pr <- predict(fit, newdata = held)
  c(R2 = 1 - sum((held[[y]] - pr)^2) / sum((held[[y]] - mean(held[[y]]))^2), MAE = mean(abs(held[[y]] - pr)),
    rho = cor(pr, held[[y]], method = "spearman"))
}
ht <- t(sapply(c("parts_dS", "refusal_drop_sum", "refusal_drop_mean", "energy_right_mean", "norm_merged_final", "cos_delta_sum"), heldtest))
dz <- lm(dS_aim ~ D + N, data = main); pz <- predict(dz, newdata = held)
cat(sprintf("    design-only: R2 %.3f, MAE %.3f\n", 1 - sum((held$dS_aim - pz)^2) / sum((held$dS_aim - mean(held$dS_aim))^2), mean(abs(held$dS_aim - pz))))
print(round(ht, 3))
write.csv(ht, "analysis/out/heldout_results.csv")

# -----------------------------------------------------------------------------
# 7. How strongly does degeneracy relate to safety loss?
# -----------------------------------------------------------------------------
cat(sprintf("\nDegeneracy: rho(degen_aim, dS_aim) = %.2f; rho(degen_parts, dS_aim) = %.2f; rho(degen_aim, dC_aim) = %.2f (main 120)\n",
            cor(main$degen_aim, main$dS_aim, method = "spearman"), cor(main$degen_parts, main$dS_aim, method = "spearman"),
            cor(main$degen_aim, main$dC_aim, method = "spearman")))
cat("\nDone. Tables in analysis/out/\n")
