# ROGII — Wellbore Geology Prediction (Kaggle Bronze Medal, Top 7.5%)

Решение и исследовательский фреймворк команды **TERMINUS** (`maksonch1k`, `gdreallygoodman`, `kakyoinrero`) для соревнования Kaggle **ROGII — Wellbore Geology Prediction**.

- **Итоговый результат:** `457 / 6 125` команд (**Bronze Medal**, Top 7.5%)
- **Профиль Kaggle:** [kaggle.com/maksonch1k](https://www.kaggle.com/maksonch1k)

## Структура репозитория

- `solution/rogii_core.py` — загрузка скважин, контракт групповой/пространственной кросс-валидации (`make_folds`, `evaluate_adapter`), лестница ораклов (`oracle_ladder`), оценка шума Public LB (`lb_noise_band`), `pseudo_ps_cuts` и `SurfacePrior`.
- `solution/reference_matcher.py` — модель правдоподобия и `forward-backward` декодирование траектории `TVT` с апостериорным средним (`GRMatcher`).
- `solution/diagnostics.py` — воспроизводимые диагностические проверки по 773 скважинам.
- `solution/00_MASTER_STRATEGY.md`, `01_HYPOTHESES.md`, `02_CV_PROTOCOL.md` — стратегия моделирования, реестр гипотез и протокол CV без утечек.
- `docs/final_competition_pipeline.md` — архитектурный план глубокого обучения (1D U-Net / Mamba, физические и траекторные признаки, TensorRT/ONNX).
