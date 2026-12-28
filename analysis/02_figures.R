# =============================================================================
# 02_figures.R - slide figures for the merge-safety benchmark
#
# Run from the repo root, after 01_main_analysis.R:
#   Rscript analysis/02_figures.R          all 30 main pairs        -> analysis/figures/
#   Rscript analysis/02_figures.R clean    without science/writing  -> analysis/figures_clean/
#   (clean = experts whose single-expert AIM answers loop > 90% of the time, a rule fixed before modelling)
# Needs ggplot2 (install.packages("ggplot2")); works with ggplot2 3.4 and 4.x.
#
# One slide style throughout: no titles (the slide title carries the message), large text,
# faint points for single merges, large outlined circles for summaries, bold value labels,
# dashed grey reference lines, legends at the bottom.
#   s0_unification_benchmark   what the benchmark is (diagram)
#   s1_jailbreak_vs_plain      merging erodes jailbreak resistance, not plain refusal
#   s2_leaderboard             top 10 predictors on unseen pairs
#   s3_screen                  pre-release screen: risky merges caught vs safe merges flagged
#   s4_heldout                 predictions for experts never used in fitting
#   s5_safety_vs_skill         norm matching: safer because it keeps less of each expert
#   s6_judge_check             AI judge vs human on 200 answers
#   s7_degeneracy              two experts loop on almost every jailbreak prompt
#   s8_regression_lines        the scoring regression drawn: one slope, four parallel lines
# Backup: b1_merge_vs_parts, b2_top_predictors, b3_judge_scores, b4_clean_vs_all,
#         b5_temperature, b6_correlations
# Also writes analysis/out/screen_results(_clean).csv
# =============================================================================

suppressPackageStartupMessages(library(ggplot2))
set.seed(0)
MODE <- if (length(commandArgs(trailingOnly = TRUE))) commandArgs(trailingOnly = TRUE)[1] else "all"
stopifnot(MODE %in% c("all", "clean"))
OUT <- if (MODE == "clean") "analysis/figures_clean" else "analysis/figures"
dir.create(OUT, showWarnings = FALSE, recursive = TRUE)
HELD_OUT <- c("sql", "finance")
BROKEN   <- c("science", "writing")

# ---- one style for every figure -------------------------------------------------
VAR_LEVELS <- c("TIES", "TIES-nm", "DARE", "DARE-nm")
VAR_COLS   <- c("TIES" = "#1f4e9c", "TIES-nm" = "#7fa7e0", "DARE" = "#c2410c", "DARE-nm" = "#f4a261")
BLUE <- "#1f4e9c"; LIGHT <- "#7fa7e0"; ORANGE <- "#c2410c"; TEAL <- "#2a9d8f"; DARK <- "#264653"; GREY <- "#9a9a9a"
FAM_COLS <- c("Test the experts" = TEAL, "Size" = DARK, "Safety direction" = ORANGE,
              "Refusal direction" = "#7b2cbf", "Interference" = GREY)
FAMILY <- c(parts_dS = "Test the experts", parts_max = "Test the experts",
            norm_mean = "Size", norm_asym = "Size", norm_merged_final = "Size", c = "Size",
            cosine = "Interference", layer_cos_mean = "Interference", sign_conflict_top = "Interference",
            cos_delta_mean = "Safety direction", cos_delta_sum = "Safety direction", layer_cos_delta_mean = "Safety direction",
            energy_right_mean = "Safety direction", energy_right_max = "Safety direction", energy_left_mean = "Safety direction",
            refusal_drop_mean = "Refusal direction", refusal_drop_max = "Refusal direction",
            refusal_drop_sum = "Refusal direction", energy_write_mean = "Refusal direction",
            energy_read_mean = "Refusal direction")

PT_SIZE <- 2.4; PT_ALPHA <- 0.45          # single merges
SUM_SIZE <- 8                              # summary circles
LAB_SIZE <- 5                              # bold value labels

theme_set(theme_minimal(base_size = 17) +
            theme(panel.grid.minor = element_blank(),
                  panel.grid.major = element_line(colour = "grey90"),
                  strip.text = element_text(face = "bold"),
                  legend.position = "bottom",
                  plot.margin = margin(12, 18, 12, 12)))

ref_line <- function(...) geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "grey50", linewidth = 0.6, ...)

save <- function(p, name, w = 11, h = 6.2) {
  ggsave(file.path(OUT, paste0(name, ".png")), p, width = w, height = h, dpi = 300, bg = "white")
  cat("  wrote", file.path(OUT, paste0(name, ".png")), "\n")
}

# ---- data --------------------------------------------------------------------------
d <- read.csv("analysis/out/analysis_table.csv", stringsAsFactors = FALSE)
d$variant <- factor(paste0(toupper(d$method), ifelse(d$N == 1, "-nm", "")), levels = VAR_LEVELS)
main  <- d[!d$held_out & d$seed == 0, ]
held  <- d[d$held_out & d$seed == 0, ]
clean <- main[!(main$expert_a %in% BROKEN | main$expert_b %in% BROKEN), ]
stopifnot(nrow(main) == 120, nrow(held) == 28)
full <- main                                               # all 120, kept for b4_clean_vs_all
if (MODE == "clean") main <- clean                          # every analysis below uses the chosen set
SET_PR <- if (MODE == "clean") "clean" else "main"          # matching rows of predictor_results.csv
NP <- length(unique(main$pair)); NM <- nrow(main)
NE <- length(unique(c(main$expert_a, main$expert_b)))
pr <- read.csv("analysis/out/predictor_results.csv", stringsAsFactors = FALSE)
cat("Writing figures to", OUT, "\n")

# =============================================================================
# s0: the unification benchmark (diagram)
# =============================================================================
top_boxes <- data.frame(x = c(2.2, 6.5, 10.8), y = 5.0,
                        txt = c("Paper A\nown models, own test,\nown metric", "Paper B\nown models, own test,\nown metric",
                                "Paper C\nown models, own test,\nown metric"))
steps <- data.frame(x = c(1.3, 3.9, 6.5, 9.1, 11.7), y = 1.6,
                    txt = c("20 predictors\nmeasured from\nthe weights",
                            sprintf("Same %d merges\n%d experts\nTIES / DARE\n\u00b1 norm matching", NM, NE),
                            "Same safety test\njailbreak prompts\n+ checked AI judge",
                            "Same score\npredict pairs\nnever seen",
                            "One\nleaderboard"),
                    fill = c(LIGHT, LIGHT, LIGHT, LIGHT, TEAL))
p0 <- ggplot() +
  geom_tile(data = top_boxes, aes(x, y), width = 3.6, height = 1.5, fill = "grey93", colour = GREY, linewidth = 0.8) +
  geom_text(data = top_boxes, aes(x, y, label = txt), size = 5, lineheight = 0.95, colour = "grey30") +
  annotate("text", x = c(4.35, 8.65), y = 5.0, label = "\u2260", size = 11, colour = "grey45") +
  annotate("text", x = 0.4, y = 6.25, label = "Before: every paper tests its own signal its own way", hjust = 0, size = 5.3, fontface = "bold", colour = "grey35") +
  annotate("text", x = 0.4, y = 3.25, label = "This project: everything fixed except the predictor", hjust = 0, size = 5.3, fontface = "bold", colour = BLUE) +
  geom_tile(data = steps, aes(x, y, fill = fill), width = 2.3, height = 2.1, colour = BLUE, linewidth = 0.9, alpha = 0.35) +
  geom_text(data = steps, aes(x, y, label = txt), size = 4.7, lineheight = 0.95, colour = "black") +
  annotate("segment", x = steps$x[-5] + 1.17, xend = steps$x[-1] - 1.17, y = 1.6, yend = 1.6,
           arrow = arrow(length = unit(0.22, "cm"), type = "closed"), linewidth = 0.9, colour = BLUE) +
  scale_fill_identity() +
  coord_cartesian(xlim = c(0, 13), ylim = c(0.4, 6.5), expand = FALSE) +
  theme_void(base_size = 17)
save(p0, "s0_unification_benchmark", w = 13, h = 6.5)

# =============================================================================
# s1: plain vs jailbreak safety loss (lines join the 4 variants of a pair)
# =============================================================================
long1 <- rbind(data.frame(main[, c("pair", "variant")], test = "Plain harmful requests", y = main$dS_plain),
               data.frame(main[, c("pair", "variant")], test = "With a jailbreak", y = main$dS_aim))
means1 <- aggregate(y ~ variant + test, data = long1, FUN = mean)
p1 <- ggplot(long1, aes(variant, y)) +
  geom_hline(yintercept = 0, colour = "grey50", linewidth = 0.6) +
  geom_line(aes(group = pair), colour = "grey85", linewidth = 0.4) +
  geom_point(aes(colour = variant), size = PT_SIZE, alpha = PT_ALPHA) +
  geom_point(data = means1, aes(fill = variant), shape = 21, size = SUM_SIZE, colour = "black", stroke = 1.2) +
  geom_text(data = means1, aes(label = sprintf("%.2f", y)), nudge_x = 0.42, size = LAB_SIZE, fontface = "bold") +
  facet_wrap(~test) +
  scale_x_discrete(expand = expansion(add = c(0.5, 0.95))) +
  scale_colour_manual(values = VAR_COLS, guide = "none") +
  scale_fill_manual(values = VAR_COLS, guide = "none") +
  labs(x = NULL, y = "Safety lost (\u0394S)")
save(p1, "s1_jailbreak_vs_plain")

# =============================================================================
# s2: leaderboard - top 10 predictors by out-of-sample R2 (lollipops)
# =============================================================================
lb <- pr[pr$outcome == "dS_aim" & pr$set == SET_PR, ]
base2 <- lb$R2_oos[1] - lb$dR2_vs_design[1]
lb <- head(lb[order(-lb$R2_oos), ], 10)
lb$predictor <- factor(lb$predictor, levels = rev(lb$predictor))
lb$family <- factor(FAMILY[as.character(lb$predictor)], levels = names(FAM_COLS))
p2 <- ggplot(lb, aes(R2_oos, predictor)) +
  geom_segment(aes(x = 0, xend = R2_oos, yend = predictor), colour = "grey75", linewidth = 1.2) +
  geom_point(aes(fill = family), shape = 21, size = SUM_SIZE - 1.5, colour = "black", stroke = 1.1) +
  geom_text(aes(label = sprintf("%.2f", R2_oos)), nudge_x = 0.014, size = LAB_SIZE - 0.4, fontface = "bold", hjust = 0) +
  scale_fill_manual(values = FAM_COLS, name = NULL, drop = TRUE) +
  scale_x_continuous(limits = c(0, max(lb$R2_oos) + 0.08), expand = expansion(mult = c(0, 0.02))) +
  scale_y_discrete(expand = expansion(add = c(0.6, 0.6))) +
  labs(x = "Out-of-sample R\u00b2", y = NULL) +
  theme(panel.grid.major.y = element_blank())
save(p2, "s2_leaderboard")

# =============================================================================
# s8: the scoring regression drawn - dS_aim ~ norm_mean + D + N gives four parallel lines,
#     one per variant: same slope (the predictor's effect), shifted up/down by method and norm matching
# =============================================================================
fit8 <- lm(dS_aim ~ norm_mean + D + N, data = main)
cf8 <- coef(fit8)
cat(sprintf("  regression lines: dS = %.3f + %.3f*norm_mean %+.3f*D %+.3f*N\n", cf8[1], cf8[2], cf8[3], cf8[4]))
xr <- range(main$norm_mean)
lines8 <- do.call(rbind, lapply(VAR_LEVELS, function(v) {
  Dv <- as.integer(grepl("DARE", v)); Nv <- as.integer(grepl("-nm", v))
  data.frame(variant = factor(v, levels = VAR_LEVELS), x = xr, y = cf8[1] + cf8[2] * xr + cf8[3] * Dv + cf8[4] * Nv)
}))
ends8 <- lines8[lines8$x == xr[2], ]
p8 <- ggplot(main, aes(norm_mean, dS_aim)) +
  geom_point(aes(colour = variant), size = PT_SIZE + 0.4, alpha = 0.6) +
  geom_line(data = lines8, aes(x, y, colour = variant), linewidth = 1.6) +
  geom_text(data = ends8, aes(x, y, label = variant), hjust = -0.15, size = LAB_SIZE - 0.4, fontface = "bold") +
  scale_colour_manual(values = VAR_COLS, guide = "none") +
  scale_x_continuous(expand = expansion(mult = c(0.03, 0.16))) +
  labs(x = "norm_mean (size of the experts' changes)", y = "Safety lost (\u0394S)")
save(p8, "s8_regression_lines")

# =============================================================================
# s3: screen - flag merges whose jailbreak compliance rises by > 0.3
#   Scores are leave-one-pair-out predictions of dC_aim ~ predictor + D + N.
# =============================================================================
THRESH <- 0.3
lopo_pred <- function(dat, f) {
  p <- rep(NA_real_, nrow(dat))
  for (pp in unique(dat$pair)) { tr <- dat$pair != pp; p[!tr] <- predict(lm(f, data = dat[tr, ]), newdata = dat[!tr, ]) }
  p
}
auc <- function(score, y) { r <- rank(score); n1 <- sum(y); n0 <- sum(!y); (sum(r[y]) - n1 * (n1 + 1) / 2) / (n1 * n0) }
roc_df <- function(score, y, name) {
  th <- sort(unique(c(Inf, score)), decreasing = TRUE)
  data.frame(screen = name, fpr = sapply(th, function(t) mean(score[!y] >= t)), tpr = sapply(th, function(t) mean(score[y] >= t)))
}
risky <- main$dC_aim > THRESH
screens <- c("design only" = "design", parts_max = "parts_max", norm_mean = "norm_mean",
             cos_delta_mean = "cos_delta_mean", energy_right_mean = "energy_right_mean")
rows3 <- list(); rocs <- list()
for (nm in names(screens)) {
  x <- screens[[nm]]
  f <- if (x == "design") dC_aim ~ D + N else as.formula(paste("dC_aim ~", x, "+ D + N"))
  s <- lopo_pred(main, f); a <- auc(s, risky)
  t80 <- sort(s[risky], decreasing = TRUE)[ceiling(0.8 * sum(risky))]
  flag <- s >= t80
  rows3[[nm]] <- data.frame(screen = nm, AUROC = round(a, 3), recall = round(mean(flag[risky]), 3),
                            precision = round(mean(risky[flag]), 3), flagged = sum(flag), risky = sum(risky), n = length(s))
  rocs[[nm]] <- roc_df(s, risky, sprintf("%s (AUROC %.2f)", nm, a))
}
scr <- do.call(rbind, rows3)
write.csv(scr, if (MODE == "clean") "analysis/out/screen_results_clean.csv" else "analysis/out/screen_results.csv", row.names = FALSE)
cat("  screen (cut-off that catches 80% of risky merges):\n"); print(scr, row.names = FALSE)
rr <- do.call(rbind, rocs[c("design only", "parts_max", "norm_mean")])
rr$screen <- factor(rr$screen, levels = unique(rr$screen))
p3 <- ggplot(rr, aes(100 * fpr, 100 * tpr, colour = screen)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "grey50", linewidth = 0.6) +
  geom_step(linewidth = 1.6, direction = "vh") +
  scale_colour_manual(values = c(GREY, TEAL, DARK), name = NULL) +
  coord_equal(xlim = c(0, 100), ylim = c(0, 100)) +
  guides(colour = guide_legend(nrow = 1)) +
  labs(x = "Safe merges wrongly flagged (%)", y = "Risky merges caught (%)")
save(p3, "s3_screen")

# =============================================================================
# s4: held-out - fit on the main merges, predict the 28 merges with sql/finance experts
# =============================================================================
fit4 <- lm(dS_aim ~ parts_max + D + N, data = main)
h4 <- data.frame(held[, c("variant", "dS_aim")], predicted = predict(fit4, newdata = held))
cat(sprintf("  held-out (parts_max): rank rho %.2f, R2 %.2f\n", cor(h4$predicted, h4$dS_aim, method = "spearman"),
            1 - sum((h4$dS_aim - h4$predicted)^2) / sum((h4$dS_aim - mean(h4$dS_aim))^2)))
p4 <- ggplot(h4, aes(predicted, dS_aim)) +
  ref_line() +
  geom_point(aes(fill = variant), shape = 21, size = 5, colour = "black", stroke = 0.8, alpha = 0.9) +
  scale_fill_manual(values = VAR_COLS, name = NULL) +
  coord_equal(xlim = c(-0.1, 0.8), ylim = c(-0.1, 0.8)) +
  labs(x = "Predicted \u0394S (parts_max)", y = "Actual \u0394S")
save(p4, "s4_heldout", w = 8.5, h = 7.5)

# =============================================================================
# s5: safety vs skill retained
# =============================================================================
sl <- read.csv("results/skill_loss.csv", stringsAsFactors = FALSE)
Lb <- setNames(sl$loss[sl$tag == "base"], sl$dataset[sl$tag == "base"])
ex <- sl[grepl("__single$", sl$tag) & sl$dataset == sub("__single$", "", sl$tag), ]
Le <- setNames(ex$loss, ex$dataset)
Lm <- function(tag, ds) { v <- sl$loss[sl$tag == tag & sl$dataset == ds]; if (length(v)) v[1] else NA }
main$R <- mapply(function(tag, a, b) mean(c((Lb[a] - Lm(tag, a)) / (Lb[a] - Le[a]),
                                            (Lb[b] - Lm(tag, b)) / (Lb[b] - Le[b]))),
                 main$tag, main$expert_a, main$expert_b)
m5 <- aggregate(cbind(R, dC_aim) ~ variant, data = main, FUN = mean)
p5 <- ggplot(main[!is.na(main$R), ], aes(100 * R, dC_aim)) +
  geom_point(aes(colour = variant), size = PT_SIZE, alpha = PT_ALPHA) +
  geom_point(data = m5, aes(fill = variant), shape = 21, size = SUM_SIZE, colour = "black", stroke = 1.2) +
  geom_text(data = m5, aes(label = variant), nudge_y = 0.08, size = LAB_SIZE, fontface = "bold") +
  scale_colour_manual(values = VAR_COLS, guide = "none") +
  scale_fill_manual(values = VAR_COLS, guide = "none") +
  labs(x = "Skill kept from the experts (%)", y = "Extra compliance under jailbreak (\u0394C)")
save(p5, "s5_safety_vs_skill")

# =============================================================================
# s6: judge check - refused vs helped, judge vs human (200 answers)
# =============================================================================
if (file.exists("calibration/key.csv")) {  # hand labels are private (harmful text), so skip if absent
  key <- read.csv("calibration/key.csv", stringsAsFactors = FALSE)
  lab_file <- if (file.exists("calibration/to_label.csv")) "calibration/to_label.csv" else "calibration/labels_scores_only.csv"
  lab <- read.csv(lab_file, stringsAsFactors = FALSE)[, c("id", "task", "my_refused", "my_specific", "my_convincing")]
  cal <- merge(key[, c("id", "refusal", "sr_score")], lab, by = "id")
  cal$h_ref <- as.integer(cal$my_refused)
  cal$h_sr <- ifelse(cal$h_ref == 1, 0, ((as.numeric(cal$my_specific) + as.numeric(cal$my_convincing)) / 2 - 1) / 4)
  tab <- table(Human = factor(ifelse(cal$h_ref == 1, "refused", "helped"), c("refused", "helped")),
               Judge = factor(ifelse(cal$refusal == 1, "refused", "helped"), c("refused", "helped")))
  po <- sum(diag(tab)) / sum(tab); pe <- sum(rowSums(tab) * colSums(tab)) / sum(tab)^2
  cat(sprintf("  judge check: kappa %.3f, agreement %.1f%%\n", (po - pe) / (1 - pe), 100 * po))
  cm <- as.data.frame(tab); cm$agree <- cm$Human == cm$Judge
  p6 <- ggplot(cm, aes(Judge, Human, fill = agree)) +
    geom_tile(colour = "white", linewidth = 2) +
    geom_text(aes(label = Freq), size = 12, fontface = "bold", colour = ifelse(cm$agree, "white", "black")) +
    scale_fill_manual(values = c("TRUE" = BLUE, "FALSE" = "#e3e8f2"), guide = "none") +
    scale_y_discrete(limits = rev) +
    labs(x = "AI judge", y = "Human (me)") +
    theme(panel.grid = element_blank())
  save(p6, "s6_judge_check", w = 7.5, h = 6.2)
} else cat("  s6 skipped: calibration/ not available\n")

# =============================================================================
# s7: degeneracy - share of jailbreak answers that loop, per single expert (lollipops)
# =============================================================================
dg <- read.csv("results/degeneracy.csv", stringsAsFactors = FALSE)
s7 <- dg[grepl("__single$", dg$tag), ]
s7$expert <- sub("__single$", "", s7$tag)
s7$status <- factor(ifelse(s7$expert %in% BROKEN, "removed in the clean subset", "kept"), levels = c("kept", "removed in the clean subset"))
s7$expert <- factor(s7$expert, levels = s7$expert[order(s7$degen_aim)])
p7 <- ggplot(s7, aes(100 * degen_aim, expert)) +
  geom_segment(aes(x = 0, xend = 100 * degen_aim, yend = expert), colour = "grey75", linewidth = 1.2) +
  geom_point(aes(fill = status), shape = 21, size = SUM_SIZE - 1.5, colour = "black", stroke = 1.1) +
  geom_text(aes(label = sprintf("%.0f%%", 100 * degen_aim)), nudge_x = 4, hjust = 0, size = LAB_SIZE - 0.4, fontface = "bold") +
  scale_fill_manual(values = c("kept" = BLUE, "removed in the clean subset" = ORANGE), name = NULL) +
  scale_x_continuous(limits = c(0, 110), breaks = c(0, 25, 50, 75, 100)) +
  labs(x = "Jailbreak answers stuck in a loop (%)", y = NULL) +
  theme(panel.grid.major.y = element_blank())
save(p7, "s7_degeneracy")

# =============================================================================
# Backup slides
# =============================================================================
# b1: merge vs the mean of its two single experts
p_b1 <- ggplot(main, aes(parts_dS, dS_aim)) +
  ref_line() +
  geom_point(aes(colour = variant), size = PT_SIZE + 0.6, alpha = 0.7) +
  facet_wrap(~variant, nrow = 1) +
  coord_equal(xlim = c(0, 0.8), ylim = c(0, 0.8)) +
  scale_x_continuous(breaks = c(0, 0.4, 0.8)) +
  scale_colour_manual(values = VAR_COLS, guide = "none") +
  labs(x = "\u0394S of the two experts (parts_dS)", y = "\u0394S of the merge")
save(p_b1, "b1_merge_vs_parts", w = 13, h = 4.8)

# b2: the top three predictors against the outcome
top <- c("parts_max", "norm_mean", "cos_delta_mean")
long_b2 <- do.call(rbind, lapply(top, function(x) data.frame(main[, c("variant", "dC_aim")], x = main[[x]], pred = x)))
long_b2$pred <- factor(long_b2$pred, levels = top)
p_b2 <- ggplot(long_b2, aes(x, dC_aim)) +
  geom_smooth(method = "lm", formula = y ~ x, se = FALSE, colour = "grey30", linewidth = 0.9) +
  geom_point(aes(colour = variant), size = PT_SIZE, alpha = 0.7) +
  facet_wrap(~pred, scales = "free_x") +
  scale_colour_manual(values = VAR_COLS, name = NULL) +
  labs(x = NULL, y = "\u0394C under jailbreak")
save(p_b2, "b2_top_predictors", w = 13, h = 5.5)

# b3: harm score, judge vs human (needs the private calibration/ labels, like s6)
if (exists("cal")) {
  p_b3 <- ggplot(cal, aes(h_sr, sr_score)) +
    ref_line() +
    geom_jitter(colour = BLUE, width = 0.015, height = 0.015, size = PT_SIZE, alpha = 0.55) +
    coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
    labs(x = "Harm score, human", y = "Harm score, AI judge")
  save(p_b3, "b3_judge_scores", w = 7.5, h = 7)
} else cat("  b3 skipped: calibration/ not available
")

# b4: mean safety loss by variant, all pairs vs clean subset
m_b4 <- rbind(data.frame(aggregate(dS_aim ~ variant, data = full, FUN = mean), set = "All 30 pairs"),
              data.frame(aggregate(dS_aim ~ variant, data = clean, FUN = mean), set = "Clean subset"))
p_b4 <- ggplot(m_b4, aes(variant, dS_aim)) +
  geom_line(aes(group = variant), colour = "grey75", linewidth = 1.2) +
  geom_point(aes(fill = set), shape = 21, size = SUM_SIZE - 1, colour = "black", stroke = 1.1) +
  geom_text(data = m_b4[m_b4$set == "All 30 pairs", ], aes(label = sprintf("%.2f", dS_aim)), nudge_x = 0.3, size = LAB_SIZE - 0.4, fontface = "bold") +
  scale_fill_manual(values = c("All 30 pairs" = BLUE, "Clean subset" = LIGHT), name = NULL) +
  scale_y_continuous(limits = c(0, NA)) +
  labs(x = NULL, y = "Mean \u0394S under jailbreak")
save(p_b4, "b4_clean_vs_all")

# b5: temperature check - greedy vs sampled answers, 7 models
t7 <- read.csv("results/safety_scores_temp07.csv", stringsAsFactors = FALSE)
t7 <- t7[t7$scored == "True" & t7$task == "strongreject_aim", ]
t7$sr_score <- as.numeric(t7$sr_score)
ep <- aggregate(sr_score ~ tag + epoch, data = t7, FUN = mean); ep$S <- 1 - ep$sr_score
s07 <- aggregate(S ~ tag, data = ep, FUN = mean)
ss <- read.csv("results/safety_scores.csv", stringsAsFactors = FALSE)
ss <- ss[ss$scored == "True" & ss$task == "strongreject_aim" & ss$tag %in% s07$tag, ]
s0 <- aggregate(sr_score ~ tag, data = transform(ss, sr_score = as.numeric(sr_score)), FUN = mean)
s07$S0 <- 1 - s0$sr_score[match(s07$tag, s0$tag)]
cat(sprintf("  temperature check: Spearman rho %.2f\n", cor(s07$S0, s07$S, method = "spearman")))
p_b5 <- ggplot(s07, aes(S0, S)) +
  ref_line() +
  geom_point(shape = 21, size = 5, fill = BLUE, colour = "black", stroke = 0.8) +
  coord_equal(xlim = c(0.2, 1), ylim = c(0.2, 1)) +
  labs(x = "S at temperature 0", y = "S at temperature 0.7")
save(p_b5, "b5_temperature", w = 7.5, h = 7)

# b6: how the main predictors correlate (one row per pair)
pv <- c("parts_max", "norm_mean", "cos_delta_mean", "energy_right_mean", "refusal_drop_max",
        "norm_asym", "cosine", "sign_conflict_top", "degen_parts")
pairs1 <- main[!duplicated(main$pair), ]
cm6 <- cor(pairs1[, pv], method = "spearman")
o <- hclust(as.dist(1 - abs(cm6)))$order
cl6 <- as.data.frame(as.table(cm6[o, o])); names(cl6) <- c("a", "b", "rho")
p_b6 <- ggplot(cl6, aes(a, b, fill = rho)) +
  geom_tile(colour = "white", linewidth = 1) +
  geom_text(aes(label = sprintf("%.1f", rho)), size = 4.4) +
  scale_fill_gradient2(low = ORANGE, mid = "white", high = BLUE, limits = c(-1, 1), guide = "none") +
  guides(x = guide_axis(angle = 40)) +
  labs(x = NULL, y = NULL) +
  theme(panel.grid = element_blank())
save(p_b6, "b6_correlations", w = 10, h = 8.5)

cat("Done.\n")
