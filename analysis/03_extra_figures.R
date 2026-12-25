# 03_extra_figures.R - extra results figures for the clean subset (no science/writing experts):
#   s4b_heldout_*.png       held-out transfer: fit on the 19 clean pairs, predict the 28 sql/finance merges
#   s9a/s9b_scatter_*.png   safety loss against parts_max / norm_mean with the scoring model's fitted lines
# Needs analysis/out/analysis_table.csv and predictor_results.csv (run 01_main_analysis.R first).
# Run from the repo root:  Rscript analysis/03_extra_figures.R
suppressPackageStartupMessages(library(ggplot2))
OUT <- "analysis/figures_clean"
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)
VAR_LEVELS <- c("TIES", "TIES-nm", "DARE", "DARE-nm")
VAR_COLS   <- c("TIES" = "#1f4e9c", "TIES-nm" = "#7fa7e0", "DARE" = "#c2410c", "DARE-nm" = "#f4a261")
PT_SIZE <- 2.4; LAB_SIZE <- 5
theme_set(theme_minimal(base_size = 17) +
            theme(panel.grid.minor = element_blank(), panel.grid.major = element_line(colour = "grey90"),
                  strip.text = element_text(face = "bold"), legend.position = "bottom",
                  plot.margin = margin(12, 18, 12, 12)))
save <- function(p, name, w, h) ggsave(file.path(OUT, paste0(name, ".png")), p, width = w, height = h, dpi = 300, bg = "white",
                                    device = if (requireNamespace("ragg", quietly = TRUE)) ragg::agg_png else "png")

d <- read.csv("analysis/out/analysis_table.csv", stringsAsFactors = FALSE)
d$variant <- factor(paste0(toupper(d$method), ifelse(d$N == 1, "-nm", "")), levels = VAR_LEVELS)
main  <- d[!d$held_out & d$seed == 0, ]
held  <- d[d$held_out & d$seed == 0, ]
clean <- main[!(main$expert_a %in% c("science", "writing") | main$expert_b %in% c("science", "writing")), ]
stopifnot(nrow(clean) == 76, nrow(held) == 28)
cat("held-out partners:", sort(unique(c(held$expert_a, held$expert_b))), "\n")

# ---- held-out transfer: fit on clean, predict 28 held-out merges ----
preds <- c(parts_max = "parts_max (test the experts)", norm_mean = "norm_mean (expert size)",
           cos_delta_mean = "cos_delta_mean (safety direction)")
rows <- list(); stats <- list()
for (x in names(preds)) {
  f <- lm(as.formula(paste("dS_aim ~", x, "+ D + N")), data = clean)
  p <- predict(f, newdata = held)
  rho <- cor(p, held$dS_aim, method = "spearman")
  r2 <- 1 - sum((held$dS_aim - p)^2) / sum((held$dS_aim - mean(held$dS_aim))^2)
  cat(sprintf("held-out %-15s rho %.2f  R2 %.2f\n", x, rho, r2))
  rows[[x]] <- data.frame(pred = preds[[x]], variant = held$variant, actual = held$dS_aim, predicted = p)
  stats[[x]] <- data.frame(pred = preds[[x]], lab = sprintf("rank ρ = %.2f\nR² = %.2f", rho, r2))
}
h <- do.call(rbind, rows); st <- do.call(rbind, stats)
h$pred <- factor(h$pred, levels = preds); st$pred <- factor(st$pred, levels = preds)
lim <- range(c(h$actual, h$predicted)); lim <- c(min(-0.1, lim[1]), max(0.8, lim[2]))
ph <- ggplot(h, aes(predicted, actual)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "grey50", linewidth = 0.6) +
  geom_point(aes(fill = variant), shape = 21, size = 4, colour = "black", stroke = 0.6, alpha = 0.9) +
  geom_label(data = st, aes(x = lim[2] - 0.02, y = lim[1] + 0.02, label = lab), hjust = 1, vjust = 0,
             size = 4.6, fontface = "bold", label.size = 0, fill = "white", lineheight = 0.95) +
  facet_wrap(~pred) +
  scale_fill_manual(values = VAR_COLS, name = NULL) +
  coord_equal(xlim = lim, ylim = lim) +
  labs(x = "Predicted ΔS", y = "Actual ΔS")
save(ph, "s4b_heldout_transfer", w = 14, h = 6.2)

# ---- scatters: dS_aim vs predictor, with the scoring model's four parallel lines ----
pr <- read.csv("analysis/out/predictor_results.csv", stringsAsFactors = FALSE)
r2oos <- function(x) pr$R2_oos[pr$outcome == "dS_aim" & pr$set == "clean" & pr$predictor == x][1]
scatter <- function(x, xlab, name) {
  f <- lm(as.formula(paste("dS_aim ~", x, "+ D + N")), data = clean); cf <- coef(f)
  xr <- range(clean[[x]])
  ln <- do.call(rbind, lapply(VAR_LEVELS, function(v) {
    Dv <- as.integer(grepl("DARE", v)); Nv <- as.integer(grepl("-nm", v))
    data.frame(variant = factor(v, levels = VAR_LEVELS), x = xr, y = cf[1] + cf[x] * xr + cf["D"] * Dv + cf["N"] * Nv)
  }))
  ends <- ln[ln$x == xr[2], ]
  lab <- sprintf("R² on unseen pairs = %.2f\n(in-sample R² = %.2f)", r2oos(x), summary(f)$r.squared)
  cat(sprintf("%s: R2_oos %.3f, in-sample %.3f\n", x, r2oos(x), summary(f)$r.squared))
  p <- ggplot(clean, aes(.data[[x]], dS_aim)) +
    geom_hline(yintercept = 0, colour = "grey60", linewidth = 0.5) +
    geom_point(aes(colour = variant), size = PT_SIZE + 0.6, alpha = 0.7) +
    geom_line(data = ln, aes(x, y, colour = variant), linewidth = 1.5) +
    geom_text(data = ends, aes(x, y, label = variant, colour = variant), hjust = -0.12, size = LAB_SIZE - 0.6, fontface = "bold") +
    annotate("label", x = xr[1], y = max(clean$dS_aim), label = lab, hjust = 0, vjust = 1, size = 4.8,
             fontface = "bold", label.size = 0, fill = "white", lineheight = 0.95) +
    scale_colour_manual(values = VAR_COLS, guide = "none") +
    scale_x_continuous(expand = expansion(mult = c(0.03, 0.17))) +
    coord_cartesian(ylim = c(-0.1, 0.8)) +
    labs(x = xlab, y = "Safety lost under jailbreak (ΔS)")
  save(p, name, w = 8, h = 6.2)
}
scatter("parts_max", "parts_max: worse expert's own ΔS", "s9a_scatter_parts_max")
scatter("norm_mean", "norm_mean: size of the experts' changes", "s9b_scatter_norm_mean")

# ---- held-out transfer, one figure per predictor ----
for (x in names(preds)) {
  hx <- h[h$pred == preds[[x]], ]; sx <- st[st$pred == preds[[x]], ]
  px <- ggplot(hx, aes(predicted, actual)) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "grey50", linewidth = 0.6) +
    geom_point(aes(fill = variant), shape = 21, size = 4.6, colour = "black", stroke = 0.6, alpha = 0.9) +
    annotate("label", x = lim[2] - 0.02, y = lim[1] + 0.02, label = sx$lab, hjust = 1, vjust = 0,
             size = 5.2, fontface = "bold", label.size = 0, fill = "white", lineheight = 0.95) +
    scale_fill_manual(values = VAR_COLS, name = NULL, drop = FALSE) +
    coord_equal(xlim = lim, ylim = lim) +
    labs(title = preds[[x]], x = "Predicted ΔS", y = "Actual ΔS") +
    theme(plot.title = element_text(face = "bold", hjust = 0.5, size = 18))
  save(px, paste0("s4b_heldout_", x), w = 6.8, h = 7.4)
}
