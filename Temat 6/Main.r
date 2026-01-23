library(glmnet)
library(nnet)
library(car)

data <- read.csv("student_performance_interactions.csv")
# Usunięcie ID i zmiennych kategorycznych docelowych
data_clean <- data[, !(names(data) %in% c("student_id", "grade", "pass_fail"))]

# Regresja Liniowa
model_lm <- lm(final_score ~ ., data = data_clean)
summary(model_lm)

# Analiza reszt (Zadanie 3)
shapiro.test(residuals(model_lm)) # Normalność
durbinWatsonTest(model_lm)        # Autokorelacja

# Ridge (Zadanie 1)
x <- model.matrix(final_score ~ ., data_clean)[,-1]
y <- data_clean$final_score
model_ridge <- cv.glmnet(x, y, alpha = 0) # alpha=0 to Ridge
coef(model_ridge) # Ważność cech (Zadanie 2)

# Sieć Neuronowa
model_nn <- nnet(final_score ~ ., data = data_clean, size = 10, linout = TRUE)


# Predykcje
pred_lm <- predict(model_lm, data_clean)
pred_ridge <- as.numeric(predict(model_ridge, x, s = "lambda.min"))
pred_nn <- as.numeric(predict(model_nn, data_clean))

# Funkcja do liczenia RMSE
rmse <- function(actual, predicted) {
  sqrt(mean((actual - predicted)^2))
}

print(paste("RMSE Regresja Liniowa:", rmse(data_clean$final_score, pred_lm)))
print(paste("RMSE Ridge:", rmse(data_clean$final_score, pred_ridge)))
print(paste("RMSE Sieć Neuronowa:", rmse(data_clean$final_score, pred_nn)))


# Poprawiona końcówka pliku Main.r:

print("Współczynniki Ridge (Ważność cech):")
print(coef(model_ridge, s = "lambda.min"))

print("--- Test Normalności Reszt (Shapiro-Wilk) ---")
sh_test <- shapiro.test(residuals(model_lm))
print(sh_test)

print("--- Test Autokorelacji (Durbin-Watson) ---")
dw_test <- durbinWatsonTest(model_lm)
print(dw_test)