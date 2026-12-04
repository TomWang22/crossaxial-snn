# MHEALTH: аудит и предлагаемый протокол пяти LOSOCV folds

Дата: 11 ноября 2026. Проверенная ветка: `mhealth-sergey`, HEAD `00b6d75`.

**Статус.** CLI для пяти folds и короткого CPU-пилота реализован.
Базовый конфиг находится в `configs/mhealth/losocv_5fold_v1.json`.
Результаты пяти folds появятся после обучения и тестирования.
Старые `methodology.md`, `results.md` и конфиги описывают исторический fixed split;
фраза в них о том, что LOSO ещё не согласована, устарела после ответа Абишека.

Прогресс 12 ноября: Сергей повторил исходный набор тестов — 96 passed,
1 прежний warning. Подготовлен `scripts/inspect_mhealth_errors.py` и отдельный
модуль диагностики. Новые targeted проверки дали 19 passed; read-only проверка
всех 12 выбранных source windows подтвердила совпадение input pixel counts
со frozen report. Все 64 legacy hashes сохранились. Сергей создал все 12 GIF;
run `final10_errors_v1_f4du742x` завершён, hashes артефактов проверены повторно.
Просмотрены сравнительный график и выборочные кадры трёх основных GIF.
Наблюдения и неотправленный черновик ответа Абишеку записаны в
[`error_inspection_2026-11-12.md`](error_inspection_2026-11-12.md).
Подготовлен и проверен отдельный модуль `datasets/mhealth_protocol.py` для 30 Гц
и CLI `scripts/verify_mhealth_30hz.py`. Read-only preflight на fit subject 7
сохранил все 119 source window keys и label fractions; окна стали `(300,3)`.
После реализации интеграционная проверка дала 152 passed, 1 прежний warning.
Методика и следующий шаг: [`preprocessing_30hz_v1.md`](preprocessing_30hz_v1.md).
Для диагностики старых
ошибок нужен исходный 50 Гц вход; перенос старого predicted label на новый
30 Гц raster не является проверкой того входа, на котором модель ошиблась.

Прогресс 16 ноября. Сергей запустил проверку 30 Гц для участника №7 и получил
119 окон с прежними метками и границами. Добавлены маркеры 1×1 и 3×3 в
`mhealth_encoding.py` и скрипт `verify_mhealth_markers.py`. На сохранённом
окне ходьбы суммарное число активных пикселей за 10 с выросло с 3467 до
17259. Тот же шаг времени и значения 0/2 сохранены. Прошли 46 тестов
кодировщика и растеризации. Качество сравним после обучения и validation.

### Запуск базовой модели

Из корня репозитория запустить короткий пилот на четырёх окнах
обучающего участника №7:

```bash
.venv/bin/python scripts/run_mhealth_losocv.py pilot
```

В пилоте используется 30 Гц и маркер 1×1. Отчёт сохраняет время подготовки
входа, обучения и inference, пиковую память и проверку сохранённых весов.
По его результату можно оценить бюджет пяти folds.

После пилота запустить обучение первого fold:

```bash
.venv/bin/python scripts/run_mhealth_losocv.py fit --run baseline30 --fold 1
```

Для folds 2–5 используется тот же `--run` и соответствующее значение
`--fold`. Повтор команды с теми же аргументами возобновляет работу
из последнего сохранённого checkpoint. В каталоге каждого fold
`validation.json` содержит метрики двух эпох и выбранную эпоху.
Когда готовы все пять folds, запустить:

```bash
.venv/bin/python scripts/run_mhealth_losocv.py test --run baseline30
```

Команда фиксирует пять выбранных checkpoints перед test и сохраняет
`summary.json` в `outputs/mhealth/experiments/mhealth_losocv_5fold_v1/baseline30/`.
В сводке есть результаты каждого тестового участника, среднее и стандартное
отклонение macro-F1, матрицы ошибок и показатели активности.

## 1. Что требует Абишек

- LOSOCV обязательна. Разрешённое сокращение трактуем как пять запусков:
  один test subject, другой validation subject, восемь fit subjects в каждом.
  Test subjects различаются между folds; validation subjects тоже различаются.
- 30 Гц предложены для ускорения. Это новый вариант preprocessing, который
  сначала необходимо проверить, а не подмена частоты в metadata.
- Увеличение маркера предложено как эксперимент. Абишек не задавал число
  вариантов или требование выполнить десять обучений.
- Нужен просмотр конкретных ошибочных cycling → crouching GIF.
- В следующем ответе 12 ноября Абишек также предложил попробовать изменение
  архитектуры vision model. Это новая отдельная исследовательская ветка;
  конкретную замену он не задал и причина ошибки модели пока не установлена.
  После проверки 30 Гц и marker нужно определить один кандидат, сравнить
  его с исходной архитектурой на одинаковых входах и validation, проверить
  сохранение SNN/LIF semantics и измерить CPU cost. Бюджет пяти baseline folds
  ниже не включает такие дополнительные обучения автоматически. До test phase
  необходимо зафиксировать, какие кандидаты участвуют в validation selection.

## 2. Результат аудита текущей копии

| Узел | Что есть сейчас | Что требуется |
|---|---|---|
| `datasets/mhealth.py` | Колонки 14/15/16, label 23; 50 Гц, 500/250, trim 100; majority 350/500 | Явный новый preprocessing spec и provenance двух временных сеток |
| `datasets/mhealth_signal_processing.py` | Частота 50 зашита в `filter_mhealth_recording`; фильтрация полной записи | Resampling перед фильтрами; фильтры с фактическими 30 Гц |
| `encoder.py`, `events_to_frames.py` | Bresenham, бинарный raster, один пиксель; неподвижный шаг после t=0 пуст | Отдельный конфигурируемый spatial marker, без накопления во времени |
| `mhealth_pilot.py` | Четыре окна subject 1; старые конфиг и длительность | Новый pilot только из fit выбранного fold, T=300, оба размера маркера |
| `three_branch.py` | T берётся из входа; общий Conv, отдельные LIF, reset per window | Геометрию менять не нужно; проверить T=300 и reset тестами |
| `mhealth_training.py` | Конкретный fixed split из `development_v1.json`; одна эпоха/continuation | Отдельная orchestration folds, fresh model/Adam, выбор лучшей эпохи |
| `mhealth_evaluation.py` | Только старый split и `final_test_v1`; duration через 500/50 | Отдельная frozen test phase для новых folds, duration из spec |
| Checkpointing | Atomic write/readback, lock, model/Adam/Torch RNG, fingerprints, порядок окон | Сохранить механизм; добавить protocol/fold/rate/marker/epoch/selection identity |
| Тесты | Есть fixed-split isolation, resume, gain, фильтры, LIF reset, метрики | Нет покрытия нового LOSOCV orchestration, 30 Гц и marker >1 |

Проверен фактический старый `final_test_v1/report.json`: complete,
macro-F1 `0.7753347881806381`, `weights_unchanged=true`. SHA-256 выбранного
checkpoint совпал с отчётом:
`387f0770ee0b8f44236abd15aa4a5c8e5fae597786973b01d3ce8c8c704ca0ab`.
Это результат только subject 10, не LOSOCV.

Доступны все десять raw recordings и семь старых experiment reports.
Единственный untracked файл до аудита — `scripts/plot_mhealth_xyz_window.py`.
Его нельзя потерять. Проверенные версии: numpy 2.4.6, scipy 1.17.1,
torch 2.15.0, snntorch 1.0.0, pytest 9.2.0.

На момент первоначального аудита 11 ноября тесты заново не запускались:
`96 passed, 1 warning` были историческим результатом. Сергей затем повторил
этот набор; после добавления диагностики и preprocessing 30 Гц последняя
интеграционная проверка дала 152 passed, 1 прежний warning (см. прогресс выше).

## 3. Конкретные folds

Правило выбора по номерам, без просмотра новых recognition scores:
test = 1..5, validation = test + 5, fit = остальные восемь.
Уже использованные для оценки subjects 9 и 10 не входят в новый test набор.
Новые test subjects раньше участвовали в старом fit; весь проект уже имел
exploratory этап. Не представлять CV как совершенно нерассмотренную внешнюю
выборку. Внутри каждого нового fold test полностью исключён из обучения
и выбора checkpoint; старые обученные веса не используются.

| Fold | Fit subjects | Validation | Test | Fit / val / test окон, 50 Гц reference |
|---|---|---|---|---|
| 01 | 2, 3, 4, 5, 7, 8, 9, 10 | 6 | 1 | 998 / 116 / 128 |
| 02 | 1, 3, 4, 5, 6, 8, 9, 10 | 7 | 2 | 993 / 119 / 130 |
| 03 | 1, 2, 4, 5, 6, 7, 9, 10 | 8 | 3 | 990 / 123 / 129 |
| 04 | 1, 2, 3, 5, 6, 7, 8, 10 | 9 | 4 | 991 / 124 / 127 |
| 05 | 1, 2, 3, 4, 6, 7, 8, 9 | 10 | 5 | 996 / 122 / 124 |

В каждом fold роли попарно не пересекаются и покрывают 1..10. Каждый subject
обучающий в четырёх folds и один раз отложен: subjects 1..5 как test,
6..10 как validation. Всего 638 test windows по исторической сетке.
При сохранении label/window policy ожидаются те же counts на 30 Гц;
новый inventory должен подтвердить это до обучения, расхождения не скрывать.

Название результата: **сокращённая LOSOCV, пять test subjects / пять folds**.
Это не полная LOSOCV по десяти участникам и не обычная 5-fold CV с двумя
test subjects на fold. Считать все десять участников протестированными нельзя.

## 4. Основной бюджет и checkpoint selection

Предлагаемый первый основной вариант: 30 Гц, radial-log + mean XYZ,
исходный marker 1×1. Это пять независимых обучений, по две эпохи каждое
(десять fold-epochs), и пять итоговых test evaluations. Первая эпоха входит
в двухэпоховую траекторию; отдельное обучение для неё не требуется.
Предел в две эпохи фиксируется до новых validation/test scores.

- Fresh model и fresh Adam в каждом fold; seed 0, CPU threads 2, batch 1,
  Adam lr=0.001. Одинаковый seed допустим: состояние создаётся заново,
  обученные веса, optimizer и pilot checkpoint между folds не переносятся.
- Геометрия прежняя: 224×224, Conv [8,1,5,5], stride 4, padding 2, bias off,
  shared weights, pool 4×4, четыре temporal bins, 1536 features, 11 logits.
- Gain 2 после occupancy; beta 0.9, threshold 1, subtract, reset_delay=True.
  Mean XYZ head начинается с нулевых весов.
- Mean XYZ для нового режима — среднее **resampled, unfiltered** XYZ в g
  внутри того же 10 s окна; не среднее radial-log координат.
- Shuffle каждой эпохи сохраняется. Предлагаемый generator seed:
  `seed + 1000 * fold_number + epoch_number`, fold и epoch начинаются с 1.
  При marker ablation для одного fold использовать идентичные init и order.
- После каждой полной эпохи — validation в inference mode без updates.
  Checkpoint выбирается по максимальному fixed 11-class validation macro-F1;
  при точном равенстве — более ранняя эпоха. Не выбирать по test/accuracy.
- Сохранять отдельно `last.pt` (resume) и `best.pt` (selection), обе epoch
  metrics, best epoch и hash. Если best — epoch 1, test не получает epoch 2.
- Сначала закончить обучение/validation всех пяти folds и записать frozen
  selection manifest для всех пяти. Только затем открывать test scoring.
  Не исправлять параметры следующих folds после просмотра первых test scores.
- В каждой test phase нет optimizer, веса заморожены; проверить model state
  и checkpoint hash до/после. Test windows и результаты сохраняются по одному.

Beta — коэффициент на timestep. Сохранение beta=0.9 при 30 Гц меняет
физическое время затухания: по `tau=-1/(fs*ln(beta))` примерно 0.190 → 0.316 s.
Это осознанная фиксированная настройка нового режима; не утверждать, что
изменилось только время вычисления или что динамика эквивалентна 50 Гц.
Сохранение tau потребовало бы beta=0.9**(50/30); такой дополнительный вариант
в первый бюджет не включаем и по test не подбираем.

## 5. Preprocessing 30 Гц: точные правила

1. Прочитать и проверить schema, целочисленные labels 0..12 и finite XYZ
   отдельно для каждого участника. Не объединять файлы, не выбрасывать строки
   с labels 0/12, не вырезать activity segments.
2. Первая сигнальная операция над полной XYZ записью в float64 m/s²:
   `scipy.signal.resample_poly(xyz, up=3, down=5, axis=0,
   window=('kaiser', 5.0), padtype='line')`. FIR anti-alias входит в эту
   операцию. Граничное продолжение `line` фиксируем в spec, а не оставляем
   скрытым default. Затем деление на 9.80665 и float32 unfiltered g.
3. Полную resampled запись фильтровать с fs=30: Butterworth order argument 4,
   b/a + filtfilt axis=0, low-pass 0.5, band-pass 0.5–12 Гц. Потом slicing.
   Проверять finite output и достаточную длину для padding. Это offline метод.
4. Окна определять исходными границами `[s,e)`, где s=100+250*k, e=s+500,
   e<=N-100. Target slice `[3*s/5,3*e/5)` всегда целочисленный на этой сетке:
   start=60+150*k, length=300, hop=150. Trim сохраняет минимум 2 s с каждого
   края исходной записи. Не создавать последнее окно из одного лишь округления
   длины resampled массива, если оно нарушает исходную правую границу.
5. **Метки вообще не фильтровать и не интерполировать.** Label окна и его
   fraction считать по исходным 500 дискретным labels в `[s,e)`: majority
   по всем IDs 0..12, победитель 1..11 и count>=350. Это сохраняет исходное
   правило ≥7 s из 10 s и границы. Не заменять его незаметно на 210/300.
   Поотсчётные labels на новой сетке для обучения не нужны.
6. Сохранять source subject/file/hash, source bounds/rate, processed bounds/rate,
   physical start/end/duration, label fraction и полный preprocessing spec.
   `start_index` без указания сетки в новом формате недостаточен.
7. Radial-log и координатные bounds ±2.5 прежние, далее marker occupancy и gain 2.
   Один input plane `(B,300,1,224,224)`, физическое окно `[0,10)` s,
   последняя точка 299/30 s. Никакой обрезки старого 500-точечного raster.

SciPy описывает polyphase FIR resampling и boundary modes в
[официальной документации resample_poly](https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.signal.resample_poly.html).
Коэффициент beta и delayed subtract reset описаны в
[документации snnTorch Leaky](https://snntorch.readthedocs.io/en/latest/snn.neurons_leaky.html).
Выбор `padtype='line'`, labels policy и сохранение beta — решения этого
предлагаемого протокола, а не требования этих библиотек или Абишека.

## 6. Увеличенный маркер и границы бюджета

Точно определённые кандидаты: radius 0 (1×1) и radius 1 (3×3 square).
Каждый пиксель существующего Bresenham event расширяется смещениями
dx,dy∈[-radius,radius] **в том же timestep**. Координаты центра сначала
клиппируются старым mapping; соседние пиксели вне canvas отбрасываются.
Дубликаты объединяются OR, интенсивность остаётся binary; gain применяется
один раз после расширения. Неподвижные пустые timesteps остаются пустыми.
Это увеличение входного маркера, а не только масштаба отображения GIF.

Не включать десять обучений автоматически. После pilot:

- Основной бюджет выше — пять folds с заранее фиксированным 1×1.
- Минимальная отдельная ablation: один дополнительный fresh run 3×3 на
  **fold 01 fit/validation**, те же две эпохи/init/order; сравнить с 1×1
  по validation subject 6. Альтернативный marker не оценивать на test 1.
  Это всего шесть полных обучений, а результат сравнения относится к одному
  validation subject. Основной marker для пяти-fold результата остаётся 1×1;
  один такой результат не доказывает общее улучшение и не меняет folds.
- Если бюджет позволит полноценный подбор marker внутри каждого fold,
  оформить новую версию протокола **до test phase**: два fresh runs на fold,
  десять обучений × две эпохи. Выбрать (marker,epoch) по validation F1,
  ties → earlier epoch, затем 1×1. Заморозить все пять selections перед test;
  primary test получает только выбранный checkpoint каждого fold.

Честное сравнение качества marker требует нового обучения с новым marker.
Изменение raster только при inference на старом checkpoint — другая проверка.
Сравнение старого 50 Гц final10 и нового LOSOCV не измеряет эффект marker.

## 7. Диагностика конкретных старых ошибок

Источник — сохранённые predictions `final_test_v1/report.json`, без нового
scoring и без изменения старого checkpoint. Все следующие bounds — строки
исходного subject 10, 50 Гц, end exclusive.

| Примеры | Source bounds |
|---|---|
| Cycling → crouching, все десять | [69350,69850), [69600,70100), [69850,70350), [70100,70600), [70350,70850), [70600,71100), [71100,71600), [71350,71850), [71600,72100), [71850,72350) |
| Единственный cycling → cycling | [70850,71350) |
| Контроль crouching → crouching, первое pure окно | [59600,60100) |

Labels перепроверены в исходном файле: первая cycling ошибка имеет fraction
0.948, остальные девять ошибок и единственный верный cycling — 1.0.
Следовательно, mixed labels не объясняют все десять ошибок; другая причина
пока не установлена. Контроль crouching [59600,60100) также pure.

Подготовить все десять ошибочных GIF, верный cycling и контроль crouching.
Для первоначального сравнения показать первое pure ошибочное cycling
[69600,70100), верное cycling и pure crouching. Не выбирать только визуально
удобные ошибки. Для каждого: raw XYZ в g, band/low-pass, radial-log coordinates,
exact XY/YZ/XZ occupancy GIF из тех же arrays, clipping/occupancy статистика,
source report hash, window key и true/predicted label.
Держать одинаковые оси, цвет, масштаб и playback; для старых 50 Гц примеров
25 fps = half speed, 20 s playback. Увеличение изображения для читабельности
подписывать отдельно от размера входного marker. Сначала визуально проверить
PNG/контрольные GIF кадры против сохранённых input arrays, затем описать
наблюдения. Это post-hoc анализ старого результата, не подбор по новым tests.

## 8. Реализация по этапам

Названия новых файлов ниже — план, существующих CLI для них пока нет.

1. **Зафиксировать legacy и baseline.** Snapshot hashes старых experiment
   reports/checkpoints, исходников и конфигов — соседний JSON. Заново выполнить
   существующие MHEALTH/shared tests и проверить вывод вместе с Сергеем.
2. **Старые ошибки.** Новый `scripts/inspect_mhealth_errors.py` читает frozen
   report и exact source windows. Outputs только в новом
   `outputs/mhealth/verification/final10_errors_v1/`, существующий каталог
   отказывается перезаписывать чужой manifest.
3. **Новый data/marker путь.** Добавить `datasets/mhealth_protocol.py` с
   preprocessing spec, новым window provenance и 30 Гц загрузкой; пользоваться
   существующими schema/constants и `filter_full_signal(...,fs=30)` / radial-log,
   не копировать общую математику. Новый `mhealth_encoding.py` адаптирует
   существующие encoder/occupancy и расширяет только spatial marker.
   Legacy 50 Гц modules не менять: их hashes нужны старым resume/evaluator.
4. **Fold orchestration.** Новый `configs/mhealth/losocv_5fold_v1.json`, модуль
   `mhealth_losocv.py` и отдельный CLI `scripts/run_mhealth_losocv.py`.
   Отдельные фазы inventory, fit/validation, freeze-selection, test, aggregate;
   команды печатают roles и никогда не считают test как побочный эффект fit.
   Заимствовать проверенные atomic/lock/finite-gradient/reset механизмы,
   переиспользовать модель и fixed-class metrics. Fingerprint включает новый
   код и все транзитивные helpers; версии numpy/scipy/torch/snntorch/Python.
5. **Новый pilot.** Команда `pilot` в `scripts/run_mhealth_losocv.py`
   использует fit subject 7 и базовый маркер 1×1.
6. **Основные пять folds.** Только после тестов и измеренного pilot — выдать
   Сергею реальную проверенную команду. По одному CPU процессу, с resume.
   По измеренному бюджету отдельно решить объём marker ablation до test phase.
7. **Aggregate и отчёт.** Отдельный aggregator после всех frozen test runs.
   Обновить tracked methodology/results с явной историей fixed split и нового CV.

Новые run directories, например
`outputs/mhealth/experiments/losocv_5fold_v1/<unique_run>/fold_01/fs30_marker1/`.
Один frozen protocol manifest на run. Отказ при несовпадении конфигов, folds,
code/data hashes, marker, seed, окон или порядка; не расширять старый hash
allowlist для обхода несовместимости. Checkpoint каждые 10 fit windows,
atomic progress test — каждое окно, exclusive flock. Interrupted resume не
повторяет уже сохранённые updates; completed run не обучается вновь.
Resume между эпохами сохраняет optimizer/RNG, между folds перенос запрещён.
Старые `outputs`, `final_test_v1`, raw data и PAMAP2 не изменять.
Snapshot — контроль целостности, не отдельная резервная копия больших файлов.

## 9. Проверки и условия перехода к длительному обучению

| Проверка | Обязательное поведение |
|---|---|
| Folds | 8/1/1, все 10 ровно в одной роли внутри fold; уникальные пять test и пять val; spy loader не читает test в fit/validation/pilot |
| Resampling | 50→30 по полной записи до activity filters; test spy проверяет порядок; DC, 3 Гц, near-passband и подавление alias от 20 Гц на независимых синтетических сигналах; конечные значения |
| Время/границы | 300/150/60, source↔target indices, 10 s и 5 s hop; N, не делящееся на 5; нет лишнего крайнего окна или пересечения субъектов |
| Labels | Сохранены исходные counts/fraction и inventory keys; 349/350/500, labels 0/12 в знаменателе, переходы меток, fractional/invalid labels отвергаются |
| Legacy | Старый loader/filter/raster побитово прежний; старые source/config hashes не меняются |
| Marker | radius 0 exact старый raster; radius 1 ручные interior/edge/corner cases, OR duplicates, all planes, zero-move silence, gain только один раз |
| Модель | T=300, четыре bins по 75 шагов; 1536 features; shared Conv один; независимые LIF состояния и reset; finite loss/grads, updates Conv/readout/mean head |
| Checkpoint/selection | Synthetic двухfold/twoepoch runs; fresh model/Adam/RNG; validation выбирает epoch 1 при её лучшем F1; test только после frozen manifests; resume после fit и evaluation interruption равен непрерывному run; повреждённые identities/locks отклоняются |
| Rates/aggregate | Counts независимы от gain; duration=300/30=10 s; 25088 neurons/plane; fixed 11-class F1, missing class=0; fold mean не подменён pooled F1 |
| Артефакты | Ошибочные window keys/labels совпадают с frozen report; контрольные GIF pixels совпадают с serialized inputs; legacy snapshot hashes совпадают |

Короткий CPU pilot: fold 01, **fit subject 7**, первые pure windows activities
1, 4, 8, 9. По четыре полных updates для marker 1×1 и 3×3, каждый вариант
в отдельном процессе с fresh seed/model/Adam; никаких validation/test scores.
Измерить loading/preprocessing отдельно, encode/train и frozen inference на
этих fit windows, peak RSS, checkpoint write/readback. Проверить finite gradients,
изменение весов и reset. Лимиты на вариант: 4 GiB и 180 s между окнами;
они не являются жёстким прерыванием одного backward. Pilot weights выбросить
из будущей training chain, файлы оставить как evidence.

Бюджет оценить по реальному pilot: 2×4968=9936 fit updates для пяти folds,
плюс 2×604=1208 validation windows и 638 test windows, setup/checkpoints.
Тёплое среднее steps 2..4 и максимум step time показать отдельно; это короткая
оценка, не гарантия времени полного run. Старые 3.28 s/window не выдавать
за измерение 30 Гц. Main invocation limits: 4 GiB, 7200 s с безопасным resume;
не останавливать и не продлевать число эпох на основании test F1.

## 10. Итоговые метрики

- Primary: fixed 11-class macro-F1 каждого из пяти test subjects,
  невзвешенное среднее и sample SD (`ddof=1`) по пяти folds. Напечатать IDs.
- Accuracy, support, per-class F1 и confusion matrix каждого fold;
  невзвешенные средние per-class F1. Pooled confusion и pooled macro-F1
  по всем saved predictions — отдельная secondary статистика, не mean F1.
- По fold и XY/YZ/XZ: input active pixels и actual LIF spikes, counts и rates.
  Denominator — сумма 10 s обработанных окон, overlap считается повторно.
  Aggregate rates — суммарные counts / суммарная physical duration; при
  необходимости отдельно показать невзвешенное среднее fold rates.
- Per-neuron rate: denominator duration×25088 для plane, ×3 для total.
  Mean XYZ continuous head исключён из input/LIF counts. Это не энергия.
- Не считать перекрывающиеся окна независимыми людьми; не заявлять
  статистическое превосходство по пяти folds или по одному validation subject.
  Старое 0.7753 остаётся отдельным историческим fixed-split результатом.
