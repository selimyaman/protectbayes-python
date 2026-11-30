# Run at the Python repository root with the matching R development version installed.
# Optionally set PROTECTBAYES_R_SOURCE to load an R source checkout with pkgload.
source_path <- Sys.getenv("PROTECTBAYES_R_SOURCE")
if (nzchar(source_path)) pkgload::load_all(source_path, quiet = TRUE) else library(protectBayes)
d <- read.csv("validation/extended-parity-data.csv")
X <- as.matrix(d[c("x1", "x2")])
specs <- list(
  gaussian = list(w = d$precision, fitter = protect_lasso),
  binomial = list(w = d$frequency, fitter = protect_elastic_net),
  poisson = list(w = d$frequency, fitter = protect_lasso)
)
rows <- lapply(names(specs), function(family) {
  a <- specs[[family]]
  fit <- a$fitter(x = X, y = d[[family]], protected = "x1", family = family,
                  offset = d$offset, weights = a$w, na.action = na.omit,
                  draws = 3500, warmup = 700, chains = 4, seed = 560)
  s <- as.data.frame(posterior::summarise_draws(
    as_draws(fit), "mean", "sd", "mcse_mean", "mcse_sd", "rhat", "ess_bulk"
  ))
  s$family <- family
  s
})
write.csv(do.call(rbind, rows), "validation/extended-parity-r.csv", row.names = FALSE)
