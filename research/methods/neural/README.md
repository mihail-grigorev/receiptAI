# Нейросетевые эксперименты

## Фактические результаты

В [experiments/experiment_1.ipynb](experiments/experiment_1.ipynb) и [experiments/experiment_2.ipynb](experiments/experiment_2.ipynb) сохранены исходные код и выводы выполненных запусков. Эти файлы неизменяемые исследовательские снимки. [Таблицы и 17 графиков](../../test/neural/) извлечены из них; оригинальные веса и Kaggle output не предоставлены.

Опыт 1: ruBERT-tiny2 и E5-small, 25 эпох, seed=35, mean pooling, d=256, ID включён. Сентябрь выбирает ruBERT; максимум октябрьского Hit@3 среди энкодеров у E5-small — 20,47%.

Опыт 2: ruBERT (CLS), E5-small/base (mean), BGE-M3 и RoSBERTa (SentenceTransformer), максимум 50 эпох, patience=7, август и сентябрь, seed 35/71/123. Головы 128/256 × ID выкл./вкл. сравниваются сначала на seed=35; выбранные подтверждаются на остальных. Всего 60 валидационных обучений (1370 эпох), 15 refit (235 эпох). Backbone заморожен, `PARTIAL_FINE_TUNING=False`. Выбрано по валидации `rosberta+rules_scores@0.8`; октябрьский Hit@3=23,83%. Наибольшее наблюдаемое значение у BGE-M3 — 24,61%; это не независимая смена победителя по тесту.

## Текущая версия для будущих запусков

[kaggle_receipt_ai_hf_v2.ipynb](kaggle_receipt_ai_hf_v2.ipynb) самодостаточен: на Kaggle подключите Dataset, GPU и Internet, затем Run All. Отдельный Python-файл для Kaggle не нужен. `train_neural_v2.py` — тот же код для CLI.

```powershell
python -m pip install -r research/methods/neural/requirements-v2.txt
python research/methods/neural/train_neural_v2.py --data research/data/raw/baskets.csv --profile standard --out output_v2
```

`standard`: пять энкодеров, четыре головы, два среза, три seed для выбранных голов. `full` дополнительно проверяет dropout=0.35, weight_decay=0.05, LR=3e-4. `smoke`: ruBERT, одна голова, один срез/seed, две эпохи; для выбора модели не годится. `--partial-ft` добавляет прогрев головы три эпохи и разморозку только последнего блока ruBERT с LR=1e-5; в опубликованных опытах этого не было.

После эксперимента 2 исправлены два дефекта: товары в MaskedBasketDataset теперь сортируются до семплирования; категориальный UNKNOWN действительно имеет нулевой вектор через `padding_idx=0`. Это изменения будущего пайплайна, а не переписывание истории. Прежние проценты не объявляются результатом исправленной версии.

Максимум 50 эпох задаёт горизонт cosine LR и на валидации, и при refit; epoch refit фиксируется медианой лучших эпох до теста. Validation CE считается только для известных целей; Hit@3 — по всем задачам. Новые видимые SKU учитываются при строгом историческом каталоге кандидатов.

Сырые данные, embedding cache, `.pt/.npz/.npy` не коммитятся. Записи в `output_v2` содержат больше показателей, чем сохранилось в ipynb; отсутствующие файлы не восстановлены вымышленными значениями.
