---
title: Homework 4 - Solving Ukrainian Grade-5 Math Word Problems with 4B SLMs
author: Oleh Hombosh
course: UCU, Artificial Intelligence
date: 2026-12-12
---

**Code:** https://github.com/Hombosh-dev/ucu-ai-hw-4 | **Best public score:** 1.00000 (v3)

## Data and validation

### Task and data

Потрібно розв'язувати текстові задачі з математики 5 класу українською мовою. У train.csv є 1 526 задач із 29 тем, у test.csv 3 561 задача. Метрика змагання: exact-match accuracy після приведення відповіді до єдиного формату (ціле число без пробілів як 1220, десятковий дріб через крапку без зайвих нулів як 17.7 або нескоротний дріб як 9/10).

### What we found

У 25 із 29 тем відповіді цілі (навіть у F-REDUCE питають чисельник, знаменник або НСД), а дроби й десяткові є лише в D-ADD, D-SUB, F-MIXED і D-MUL10. У D-MUL10 ділення цілого на 10, 100 або 1000 записане як нескоротний дріб, а вхід із десятковою комою як десяткове число, через що базові моделі часто помиляються форматом. Покрокові розв'язання в train.csv є лише в 47.7% задач, тому не можна просто донавчити модель на готових текстах із датасету.

### Validation

Розбили train.csv 80/20 на 1 220 тренувальних і 306 валідаційних задач, стратифіковано за темою і типом відповіді. У валідацію потрапили всі 29 тем і 16 задач із новими числовими шаблонами, яких немає в тренуванні. Усі експерименти порівнювали на цих 306 задачах.

## Prompting baselines

Спершу оцінили базові Gemma-3-4B та MamayLM-4B на п'яти стратегіях (Table 1 в Appendix): zero_shot_cot, few_shot_cot (2 приклади з теми), plan_then_solve, python_tool_use (генерація і запуск Python-коду в пісочниці) та Self-Consistency (5 спроб генерації коду при temperature 0.6).

На zero_shot_cot MamayLM-4B показала 76.80% проти 62.42% у Gemma-3-4B, ймовірно через краще розуміння української. У few_shot_cot Gemma-3-4B виросла до 76.14%, а MamayLM-4B впала до 72.22%. Перехід на Python підняв MamayLM-4B до 81.05% і втричі прискорив інференс (170 с проти 480 с), а Self-Consistency дав 81.37% (різниця в одну задачу з 306, у межах похибки).

Лишилося 57 помилок, з них 45 у темах N-GCD, N-LCM, N-POWER, F-MIXED, N-ROUND, F-REDUCE та EQ-ADD-SUB. Моделі помилялися в перекладі умови в код або в Python, наприклад використовували round(), який округлює половину до парного замість округлення вгору (як в школі).

## Fine-tuning and bonus

### Distillation and QLoRA

Щоб зібрати приклади Python-коду, прогнали Qwen/Qwen3-4B як модель-учитель лише на 1 220 тренувальних задачах і лишали скрипти з точною відповіддю. Перші два проходи дали 1 204 робочі програми (v1), режим мислення Qwen3-4B довів їх до 1 212 (v2), а уточнення для решти 8 задач закрило всі 1 220 (v3).

На цих даних донавчили MamayLM-Gemma-3-4B-IT-v1.0 через QLoRA з функцією втрат лише по відповіді моделі (Table 2 і Fig. 1 в Appendix). На Fig. 1 також показано референс Qwen3-4B без режиму мислення (97.5% на 203 задачах), який наші моделі перевищили.

QLoRA v1 підняла валідацію з 81.37% до 99.02% (303 із 306) і дала 0.98595 на Public LB, а всі 3 помилки лишилися в F-REDUCE. У QLoRA v2 перезапуск learning rate до 5e-5 на 3-й епосі знизив train loss удвічі, лишив 99.02% на валідації, але просадив Public LB до 0.97940, ймовірно через перенавчання.

### Synthetic data (bonus)

У QLoRA v3 повернули розклад v1 і додали 345 синтетичних задач, згенерованих Python по 13 темах (60 для F-REDUCE, 50 для D-MUL10, 95 для одиниць вимірювання; разом 1 565 прикладів), перевіривши нульовий перетин із train, val і test. Валідація зросла до 99.67% (305 із 306, Fig. 2): усі 3 помилки F-REDUCE зникли, лишилася одна в P-PCT (438.75 замість 780). Оскільки приріст у 2 задачі невеликий, а синтетику генерували під проблемні на валідації теми, чистим held-out його вважати не можна; переконливішим підтвердженням є ріст Public LB з 0.98595 до 1.00000. Адаптер v3: https://huggingface.co/Legacz/mamaylm-4b-ucu-math-pot-lora-v3.

## What did not work

Додавання hints у few_shot_cot для MamayLM-4B опустило точність до 70.26% проти 76.80% у zero_shot_cot (Table 1), бо модель почала повторювати навідні запитання замість обчислень.

На старті частка робочого коду була 33-70%: ми заборонили while (заміна на таймаут 2 с прибрала збої), а моделі імпортували fractions.gcd, видалену ще в Python 3.9. Після перенаправлення на math.gcd запуск коду перевищив 92%.

Self-Consistency після донавчання (у QLoRA v2) опустив валідацію з 99.02% до 98.69% (помилка в U-MASS) і вдвічі сповільнив інференс (398 с проти 211 с).

## Final model and how to run it

Ноутбук: HW4.ipynb (датасет змагання, FAST_DEBUG = False, клітинки 1-17).
Середовище: Kaggle GPU Tesla T4, Python 3.13, seed 42.
Час: навчання ~47 хв, валідація 3 хв, генерація submission_v3.csv 29.5 хв.

## Conclusions

Найбільший приріст дало донавчання MamayLM-4B через QLoRA на Python-коді від Qwen3-4B (з 81.37% до 99.02%), а 345 синтетичних задач підняли Public LB до 1.00000. Не спрацювали підказки hints, рестарт learning rate у v2 та Self-Consistency після донавчання. Модель навчалася з одним seed і має одну помилку на валідації (P-PCT), тож на прихованому тесті результат може бути трохи нижчим за 1.0.

### Sources of code and ideas

MamayLM-Gemma-3-4B-IT-v1.0, Gemma-3-4B-it, Qwen3-4B, transformers, peft, bitsandbytes, scikit-learn.

## Appendix

Table 1: Validation results for prompting strategies (n = 306).

| Model | Strategy | Val Acc (%) | New templates (%) | Code ran OK (%) | Time (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| Gemma-3-4B | zero_shot_cot | 62.42 | 93.75 | - | 471.9 |
| Gemma-3-4B | plan_then_solve | 67.65 | 100.00 | - | 524.8 |
| Gemma-3-4B | few_shot_cot | 76.14 | 93.75 | - | 530.3 |
| Gemma-3-4B | python_tool_use | 76.80 | 93.75 | 92.81 | 160.7 |
| MamayLM-4B | few_shot_cot + hints | 70.26 | - | - | 721.5 |
| MamayLM-4B | few_shot_cot | 72.22 | 81.25 | - | 430.9 |
| MamayLM-4B | plan_then_solve | 75.82 | 93.75 | - | 496.8 |
| MamayLM-4B | zero_shot_cot | 76.80 | 100.00 | - | 478.2 |
| MamayLM-4B | python_tool_use | 81.05 | 100.00 | 96.73 | 169.7 |
| MamayLM-4B | python_tool_use (Self-Consistency, 5 спроб) | 81.37 | 100.00 | 99.67 | 996.4 |

Table 2: QLoRA versions vs best prompting baseline on validation (n = 306) and Public LB.

| Model / Version | Training data | Val Acc (%) | New templates (%) | Code ran OK (%) | Public LB |
| --- | --- | ---: | ---: | ---: | ---: |
| MamayLM-4B (Self-Consistency, 5 спроб) | без донавчання | 81.37 | 100.00 | 99.67 | - |
| QLoRA v1 | 1 204 реальні задачі | 99.02 | 100.00 | 100.00 | 0.98595 |
| QLoRA v2 | 1 212 реальних, рестарт LR | 99.02 | 100.00 | 100.00 | 0.97940 |
| **QLoRA v3 (Final)** | **1 220 реальних + 345 синтетичних** | **99.67** | **100.00** | **100.00** | **1.00000** |

![Fig. 1. Validation accuracy across models and strategies (n = 306).](images/model_strategy_comparison.png)

![Fig. 2. Per-skill validation accuracy on the 12 hardest skills.](images/per_skill_gains.png)
