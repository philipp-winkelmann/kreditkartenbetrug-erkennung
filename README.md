# Kreditkartenbetrug erkennen

Supervised Machine Learning in R: Auf **100.000 Kreditkartentransaktionen** werden fünf Klassifikationsmodelle trainiert und verglichen. Das finale Modell (**CatBoost**) wird über einen **betriebswirtschaftlich optimierten Schwellenwert** eingesetzt, also nicht nach Accuracy, sondern nach dem erwarteten Ertrag für die Bank.

Fallstudie im Modul *Advanced Data Science* an der FH Münster (2026)

---

## Fragestellung

Wie lassen sich betrügerische Transaktionen zuverlässig erkennen, wenn Betrug nur **0,565 %** aller Fälle ausmacht und Fehler unterschiedlich teuer sind?

Ein Modell, das jede Transaktion als „kein Betrug“ einstuft, hätte bereits eine Accuracy von 99,4 %, würde aber keinen einzigen Betrugsfall finden. Bewertet wird deshalb über ROC-AUC und eine Kosten-/Ertragsmatrix:

| | Betrug erkannt | Betrug nicht erkannt |
|---|---|---|
| **Tatsächlich Betrug** | +65 € (True Positive) | −100 € (False Negative) |
| **Kein Betrug** | −25 € (False Positive) | 0 € (True Negative) |

![Klassenverteilung](plots/klassenverteilung.png)

## Vorgehen

| Schritt | Inhalt |
|---|---|
| 1. Explorative Analyse | Datenqualität, Plausibilitätsprüfungen, Betrugsanteil nach Betrag, Kategorie, Uhrzeit, Wochentag, Alter |
| 2. Feature Engineering | Alter, Stunde, Monat, Wochentag, Nacht- und Wochenendkennzeichen, Distanz Karteninhaber–Händler (Haversine), Log-Transformationen |
| 3. Zeitbasierter Split | Frühere 80 % für Training und Modellwahl, letzte 20 % als echter Zukunftstest |
| 4. Modellierung | Logistische Regression, Entscheidungsbaum, Random Forest, XGBoost, CatBoost; Tuning über **zeitbasierte Cross Validation** (`rolling_origin`) |
| 5. Modellwahl | Ausschließlich auf **Out-of-Fold-Vorhersagen**: ROC-AUC und Gesamtertrag beim jeweils optimalen Schwellenwert |
| 6. Holdout-Test | Einmalige Bewertung des finalen Modells mit festem Schwellenwert |
| 7. Interpretation | Feature Importance und Partial Dependence Plots |

**Vermeidung von Data Leakage:** Modellwahl, Hyperparameter, Schwellenwert und Ensemble-Gewichte werden nur auf den Trainingsdaten bestimmt. Die Testdaten fließen in keine Entscheidung ein.

![Betrugsanteil nach Kategorie](plots/betrug_nach_kategorie.png)

## Ergebnisse

### Modellvergleich (Cross Validation auf den Trainingsdaten)

| Modell | ROC-AUC | Ertrag beim optimalen Schwellenwert |
|---|---:|---:|
| **CatBoost** | **0,990** | **4.870 €** |
| Random Forest | 0,988 | 4.565 € |
| Ensemble XGBoost/Random Forest | 0,986–0,987 | unter Random Forest |
| XGBoost | 0,980 | |
| Entscheidungsbaum | 0,964 | |

![ROC-Kurven](plots/roc_kurven_cv.png)

### Wirtschaftlich optimaler Schwellenwert

Der Standard-Schwellenwert von 0,5 ist bei seltenem Betrug zu streng. Der ertragsmaximale Schwellenwert für CatBoost liegt bei **0,114**: Eine Transaktion wird schon ab rund 11 % geschätzter Betrugswahrscheinlichkeit markiert, weil ein übersehener Betrug (−100 €) deutlich teurer ist als eine unnötige Prüfung (−25 €).

![Ertrag nach Schwellenwert](plots/ertrag_nach_schwellenwert.png)

### Finale Bewertung auf den Testdaten

| Kennzahl | Wert |
|---|---:|
| ROC-AUC | 0,993 |
| Erkannte Betrugsfälle (TP) | 98 von 114 |
| Übersehene Betrugsfälle (FN) | 16 |
| Fälschlich markierte Transaktionen (FP) | 18 |
| Sensitivität / Spezifität | 0,860 / 0,999 |
| **Gesamtertrag** | **4.320 €** |

Von 100 Betrugsfällen erkennt das Modell also etwa 86. Dafür werden auf rund 20.000 Transaktionen nur 18 unauffällige Zahlungen unnötig geprüft.

### Wichtigste Treiber

Das Modell nutzt vor allem **Alter, Uhrzeit, Transaktionskategorie und Betrag** sowie die Nachtstunden. Sehr hohe Beträge erhöhen die vorhergesagte Betrugswahrscheinlichkeit deutlich, mittlere Beträge werden als weniger riskant eingestuft.

| Feature Importance | Partial Dependence: Betrag |
|---|---|
| ![Feature Importance](plots/feature_importance.png) | ![PDP Betrag](plots/pdp_betrag.png) |

## Grenzen der Analyse

- **Kostenannahmen:** Schwellenwert und Ertrag hängen direkt von der angenommenen Kostenmatrix ab. Andere Kosten führen zu einem anderen optimalen Schwellenwert.
- **Ein einzelner Zeitraum:** Der Test deckt nur die letzten 20 % des Zeitraums ab. Betrugsmuster ändern sich, ein Modell im Einsatz müsste regelmäßig neu trainiert werden.
- **Keine Kartenhistorie:** Merkmale wie Anzahl der Transaktionen pro Karte in der letzten Stunde wurden nicht gebildet. Sie gelten in der Praxis als sehr aussagekräftig.
- **Fairness:** Geschlecht wurde bewusst nicht als Prädiktor genutzt. Das Alter ist jedoch einer der wichtigsten Treiber, was vor einem realen Einsatz kritisch geprüft werden müsste.
- **Keine Kausalität:** Feature Importance und PDPs zeigen, welche Muster das Modell nutzt, nicht, was Betrug verursacht.

## Dateien

| Datei | Inhalt |
|---|---|
| `kreditkartenbetrug_erkennung.R` | Vollständiges Skript: EDA, Feature Engineering, Modellierung, Bewertung, Interpretation, Scoring neuer Transaktionen |
| `credit_card_transactions.rds` | Trainingsdaten (100.000 Transaktionen mit Zielvariable) |
| `credit_card_transactions_prediction.rds` | Neue Transaktionen ohne Zielvariable für das Scoring |
| `plots/` | Zentrale Grafiken |

Das Skript liest beide Datensätze direkt aus dem Projektordner und kann ohne Anpassungen ausgeführt werden. Ergebnisse und Zwischenstände werden in `output/` gespeichert. Hinweis: Der vollständige Lauf inklusive Tuning dauert je nach Rechner mehrere Stunden.

## Technologien

R · tidyverse · tidymodels · ranger · xgboost · CatBoost · stacks · future/doFuture
