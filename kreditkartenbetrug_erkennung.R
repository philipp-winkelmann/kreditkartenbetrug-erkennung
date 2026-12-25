# ============================================================
# msbank: Kreditkartenbetrug erkennen
# Fallstudie im Modul Advanced Data Science, FH Münster (2026)
# inklusive Erstellung der Vorhersagedatei
# ============================================================


# ------------------------------------------------------------
# 0. Pakete laden
# ------------------------------------------------------------

library(tidyverse)
library(tidymodels)
library(ranger)
library(rpart)
library(xgboost)
library(future)
library(doFuture)
library(parallel)
library(stacks)


# CatBoost ist nicht auf CRAN verfügbar und wird daher bei fehlender
# Installation direkt aus dem offiziellen GitHub-Repository installiert.
# Dieser Schritt läuft nur, wenn CatBoost noch nicht vorhanden ist.
install.packages("remotes")

if (!requireNamespace("catboost", quietly = TRUE)) {
  install.packages("remotes")
  remotes::install_github("catboost/catboost", subdir = "catboost/R-package")
}

catboost_verfügbar <- requireNamespace("catboost", quietly = TRUE)

if (catboost_verfügbar) {
  library(catboost)
}

# dplyr wird bewusst zuletzt geladen, damit dplyr-Funktionen wie slice()
# und slice_head() Vorrang vor gleichnamigen Funktionen anderer Pakete haben.
library(dplyr)

# Ordner für Zwischenstände und Ergebnisse anlegen (falls noch nicht vorhanden)
dir.create("output", showWarnings = FALSE)

# ============================================================
# 1: DATA UNDERSTANDING & EDA
# ============================================================


# ------------------------------------------------------------
# 1.1 Datensatz einlesen
# ------------------------------------------------------------

# Dateipfad gegebenenfalls anpassen
df_raw <- readRDS("credit_card_transactions.rds")

# Erste Kontrolle des Rohdatensatzes
head(df_raw, 10)
dim(df_raw)
names(df_raw)
str(df_raw)
summary(df_raw)


# ------------------------------------------------------------
# 1.2 Datentypen korrekt anpassen
# ------------------------------------------------------------

df <- df_raw %>%
  mutate(
    # Zeit- und Datumsvariablen
    trans_date_trans_time = as.POSIXct(
      trans_date_trans_time
    ),
    dob = as.Date(dob),
    
    # Zielvariable:
    # "yes" steht an erster Stelle, da Betrug später
    # die relevante Ereignisklasse bei der Modellbewertung ist.
    is_fraud = factor(
      if_else(is_fraud == TRUE, "yes", "no"),
      levels = c("yes", "no")
    ),
    
    # Lesbare Zielvariable ausschließlich für Tabellen und Grafiken (aus Designgründen erzeugt)
    is_fraud_eda = factor(
      as.character(is_fraud),
      levels = c("no", "yes"),
      labels = c("Kein Betrug", "Betrug")
    ),
    
    # Identifikatoren bzw. Codes
    cc_num = as.character(cc_num), #Kreditkartennummer ist lediglich eine Kennung. 
    #Eine höhere Kreditkartennummer bedeutet nicht, 
    #dass eine Person wichtiger, älter oder betrugsanfälliger ist.
    
    # Transaktionsnummer:
    # trans_num ist die eindeutige ID einer einzelnen Transaktion.
    # Sie wird später benötigt, um Vorhersagen der richtigen Transaktion
    # zuzuordnen, darf aber nicht als erklärende Modellvariable verwendet
    # werden. Als character wird ihr reiner Identifikatorcharakter deutlich.
    trans_num = as.character(trans_num),
    
    # Postleitzahl der Karteninhaberin bzw. des Karteninhabers:
    # zip beschreibt eine geografische Zuordnung, jedoch keine metrische Größe.
    # Unterschiede zwischen Postleitzahlen können nicht sinnvoll berechnet
    # oder als Größenunterschied interpretiert werden. Die Speicherung als
    # character verhindert eine fehlerhafte numerische Interpretation und
    # erhält gegebenenfalls führende Nullen.
    zip = as.character(zip),
    
    # Postleitzahl des Händlers:
    # merch_zipcode ist ebenfalls ein geografischer Code und keine metrische
    # Variable. Die Umwandlung in character verhindert unzulässige numerische
    # Auswertungen und erhält gegebenenfalls führende Nullen. Zusätzlich enthält
    # diese Variable fehlende Werte, die später gesondert behandelt werden.
    merch_zipcode = as.character(merch_zipcode),
    
    # Kategoriale Variablen
    merchant = as.factor(merchant),
    category = as.factor(category),
    gender = as.factor(gender),
    city = as.factor(city),
    state = as.factor(state),
    job = as.factor(job)
  )

# Kontrolle der angepassten Datentypen
str(df)


# ------------------------------------------------------------
# 1.3 Grundlegender Überblick über den Datensatz
# ------------------------------------------------------------

daten_überblick <- tibble(
  kennzahl = c(
    "Anzahl Beobachtungen",
    "Anzahl Variablen im Rohdatensatz",
    "Beginn Untersuchungszeitraum",
    "Ende Untersuchungszeitraum",
    "Anzahl eindeutiger Transaktionen",
    "Anzahl Kreditkarten",
    "Anzahl Händler",
    "Anzahl Transaktionskategorien",
    "Anzahl Betrugsfälle",
    "Anteil Betrugsfälle in Prozent"
  ),
  wert = c(
    as.character(nrow(df_raw)),
    as.character(ncol(df_raw)),
    as.character(min(df$trans_date_trans_time, na.rm = TRUE)),
    as.character(max(df$trans_date_trans_time, na.rm = TRUE)),
    as.character(n_distinct(df$trans_num)),
    as.character(n_distinct(df$cc_num)),
    as.character(n_distinct(df$merchant)),
    as.character(n_distinct(df$category)),
    as.character(sum(df$is_fraud == "yes", na.rm = TRUE)),
    as.character(
      round(mean(df$is_fraud == "yes", na.rm = TRUE) * 100, 3)
    )
  )
)

daten_überblick


# ------------------------------------------------------------
# 1.4 Übersicht der Variablen und Datentypen
# ------------------------------------------------------------

datentypen <- tibble(
  variable = names(df),
  datentyp = sapply(df, function(x) class(x)[1])
)

datentypen


# ------------------------------------------------------------
# 1.5 Datenqualität: Fehlende Werte prüfen
# ------------------------------------------------------------

# Für jede ursprüngliche Variable wird die Anzahl und der Anteil
# fehlender Werte berechnet. Da für die Interpretation nur tatsächlich
# betroffene Variablen relevant sind, werden anschließend ausschließlich
# Variablen mit fehlenden Werten ausgegeben.

fehlende_werte <- df %>%
  select(-is_fraud_eda) %>%
  summarise(
    across(
      everything(),
      ~ sum(is.na(.x))
    )
  ) %>%
  pivot_longer(
    cols = everything(),
    names_to = "variable",
    values_to = "anzahl_fehlend"
  ) %>%
  mutate(
    anteil_fehlend_prozent = round(
      anzahl_fehlend / nrow(df) * 100,
      2
    )
  ) %>%
  filter(anzahl_fehlend > 0) %>%
  arrange(desc(anzahl_fehlend))

fehlende_werte

# ------------------------------------------------------------
# 1.6 Datenqualität: Duplikate und eindeutige Transaktions-ID
# ------------------------------------------------------------

# Vollständig doppelte Zeilen im Rohdatensatz
anzahl_vollständige_duplikate <- sum(duplicated(df_raw))
#Im Rohdatensatz gibt es keine vollständig doppelten Beobachtungen.
#Ergebnis: =0L
# L = ganze Zahl von Typ Integer

# Mehrfach vorkommende Transaktionsnummern
doppelte_trans_num <- df %>%
  count(trans_num) %>%
  filter(n > 1)
# Da in der Tabelle "No data available in table" steht,
# gibt es keine mehrfach vorkommenden Transaktionsnummern.


# Zusammenfassung der Prüfung
duplikat_prüfung <- tibble(
  pruefung = c(
    "Vollständig doppelte Zeilen",
    "Eindeutige Transaktions-IDs",
    "Mehrfach vorkommende Transaktions-IDs"
  ),
  ergebnis = c(
    anzahl_vollständige_duplikate,
    n_distinct(df$trans_num),
    nrow(doppelte_trans_num)
  )
)

duplikat_prüfung
doppelte_trans_num

# Der Datensatz enthält keine vollständig doppelten Beobachtungen. 
# Zudem ist trans_num für alle 100.000 Transaktionen eindeutig
# und es liegen keine mehrfach vorkommenden Transaktions-IDs vor.

# ------------------------------------------------------------
# Zusätzliche Variablen für die EDA ableiten
# ------------------------------------------------------------

# Der bestehende Arbeitsdatensatz df wird um sechs neue Variablen erweitert.
# Die ursprünglichen Beobachtungen und Variablen bleiben erhalten.
# Aus Datum, Uhrzeit und Geburtsdatum werden leichter interpretierbare
# Merkmale abgeleitet, um mögliche zeitliche und altersbezogene Muster
# bei Betrugsfällen untersuchen zu können.

df <- df %>%
  mutate(
    # Aus dem vollständigen Zeitstempel wird das reine Transaktionsdatum
    # ohne Uhrzeit extrahiert.
    trans_date = as.Date(trans_date_trans_time),
    
    # Aus Geburtsdatum und Transaktionsdatum wird das vollendete Alter
    # der Karteninhaberin bzw. des Karteninhabers zum Zeitpunkt der
    # jeweiligen Transaktion berechnet.
    alter = floor(
      as.numeric(
        difftime(trans_date, dob, units = "days")
      ) / 365.25
    ),
    
    # Aus dem Transaktionszeitpunkt wird die Tagesstunde extrahiert,
    # um den Betrugsanteil im Tagesverlauf untersuchen zu können.
    stunde = as.numeric(format(trans_date_trans_time, "%H")),
    
    # Der Wochentag wird zunächst numerisch kodiert:
    # Sonntag = 1, Montag = 2, ..., Samstag = 7.
    # Diese Kodierung kann später beispielsweise für die Bildung
    # eines Wochenendmerkmals genutzt werden.
    wochentag_num = as.POSIXlt(trans_date_trans_time)$wday + 1,
    
    # Für Tabellen und Grafiken wird zusätzlich eine lesbare
    # Wochentagsvariable erzeugt und chronologisch von Montag
    # bis Sonntag geordnet.
    wochentag = factor(
      wochentag_num,
      levels = c(2, 3, 4, 5, 6, 7, 1),
      labels = c("Mo", "Di", "Mi", "Do", "Fr", "Sa", "So")
    ),
    
    # Die Stunden zwischen 22 Uhr und 3 Uhr werden zusammengefasst,
    # um zu prüfen, ob in diesem Zeitraum ein erhöhter Anteil
    # betrügerischer Transaktionen vorliegt.
    nachtstunden = factor(
      if_else(
        stunde %in% c(22, 23, 0, 1, 2, 3),
        "22 bis 3 Uhr",
        "Übrige Uhrzeiten"
      ),
      levels = c("Übrige Uhrzeiten", "22 bis 3 Uhr")
    )
  )

# ------------------------------------------------------------
# 1.7 Datenqualität: Plausibilitätsprüfung numerischer Variablen
# ------------------------------------------------------------

# Neben fehlenden Werten und Duplikaten werden numerische Variablen
# auf fachlich unplausible oder auffällige Werte untersucht.
# Geprüft werden insbesondere positive Transaktionsbeträge,
# gültige geografische Koordinaten sowie plausible Alterswerte.
#
# Die Ergebnisse zeigen keine unplausiblen Beträge, Einwohnerzahlen
# oder Koordinaten. Auch negative Alterswerte oder Alter über 100 Jahre
# treten nicht auf. Auffällig sind jedoch 1.167 Transaktionen von
# Karteninhaberinnen und Karteninhabern unter 18 Jahren.
# Diese Beobachtungen werden nicht automatisch entfernt, da sie
# grundsätzlich realistisch sein können, werden aber
# als Auffälligkeit dokumentiert.

plausibilitätsprüfung <- tibble(
  prüfung = c(
    "Transaktionsbetrag kleiner oder gleich 0",
    "Einwohnerzahl kleiner oder gleich 0",
    "Breitengrad Karteninhaber außerhalb -90 bis 90",
    "Längengrad Karteninhaber außerhalb -180 bis 180",
    "Breitengrad Händler außerhalb -90 bis 90",
    "Längengrad Händler außerhalb -180 bis 180",
    "Alter kleiner als 0",
    "Alter unter 18 Jahren",
    "Alter über 100 Jahren"
  ),
  anzahl_auffällig = c(
    sum(df$amt <= 0, na.rm = TRUE),
    sum(df$city_pop <= 0, na.rm = TRUE),
    sum(df$lat < -90 | df$lat > 90, na.rm = TRUE),
    sum(df$long < -180 | df$long > 180, na.rm = TRUE),
    sum(df$merch_lat < -90 | df$merch_lat > 90, na.rm = TRUE),
    sum(df$merch_long < -180 | df$merch_long > 180, na.rm = TRUE),
    sum(df$alter < 0, na.rm = TRUE),
    sum(df$alter < 18, na.rm = TRUE),
    sum(df$alter > 100, na.rm = TRUE)
  )
)

plausibilitätsprüfung

# ------------------------------------------------------------
# 1.8 Deskriptive Statistik wichtiger numerischer Variablen
# ------------------------------------------------------------

# Für die deskriptive Analyse werden ausschließlich Variablen ausgewählt,
# die inhaltlich als numerische Merkmale interpretiert werden können.
# Dazu gehören der Transaktionsbetrag, das abgeleitete Alter, die
# Einwohnerzahl sowie die geografischen Koordinaten von Karteninhaber
# und Händler.
#
# Identifikatoren und Codes wie Kreditkartennummer, Transaktions-ID
# oder Postleitzahlen werden nicht berücksichtigt, da numerische
# Kennzahlen wie Mittelwert oder Standardabweichung für diese Variablen
# keine inhaltlich sinnvolle Bedeutung besitzen.
#
# Die Koordinaten werden zusätzlich benötigt, um später im Feature
# Engineering die Distanz zwischen Karteninhaber und Händler abzuleiten.

numerische_variablen <- df %>%
  select(
    amt,
    alter,
    city_pop,
    lat,
    long,
    merch_lat,
    merch_long
  )

# Für jede numerische Variable werden zentrale Kennzahlen berechnet:
# Minimum, erstes Quartil, Median, Mittelwert, drittes Quartil,
# Maximum und Standardabweichung.
#
# Bei der anschließenden Umformung wird berücksichtigt, dass einige
# ursprüngliche Variablennamen bereits einen Unterstrich enthalten,
# z.B. city_pop, merch_lat oder merch_long.
# Deshalb wird die jeweilige Kennzahl nur am Ende des Namens abgetrennt.

deskriptive_statistik <- numerische_variablen %>%
  summarise(
    across(
      everything(),
      list(
        minimum = ~ min(.x, na.rm = TRUE),
        q25 = ~ as.numeric(quantile(.x, 0.25, na.rm = TRUE)),
        median = ~ median(.x, na.rm = TRUE),
        mittelwert = ~ mean(.x, na.rm = TRUE),
        q75 = ~ as.numeric(quantile(.x, 0.75, na.rm = TRUE)),
        maximum = ~ max(.x, na.rm = TRUE),
        standardabweichung = ~ sd(.x, na.rm = TRUE)
      )
    )
  ) %>%
  pivot_longer(
    cols = everything(),
    names_to = c("variable", "kennzahl"),
    names_pattern = "(.+)_(minimum|q25|median|mittelwert|q75|maximum|standardabweichung)$",
    values_to = "wert"
  ) %>%
  pivot_wider(
    names_from = kennzahl,
    values_from = wert
  ) %>%
  mutate(
    across(
      where(is.numeric),
      ~ round(.x, 2)
    )
  )

deskriptive_statistik

# Die deskriptive Statistik wurde korrekt für alle ausgewählten
# numerischen Variablen berechnet und auf zwei Nachkommastellen gerundet.
#
# Besonders auffällig ist der Transaktionsbetrag amt: Der Median beträgt
# 47,87, während der Mittelwert bei 69,99 und der Maximalwert bei
# 28.948,90 liegt. Dies deutet auf eine rechtsschiefe Verteilung mit
# einzelnen sehr hohen Transaktionen hin.
#
# Das Alter der Karteninhaberinnen und Karteninhaber reicht von 13 bis
# 95 Jahren und weist mit einem Median von 43 Jahren auf eine breitere
# Zielgruppe als ausschließlich Studierende und junge Erwachsene hin.
#
# Die geografischen Koordinaten liegen in plausiblen Wertebereichen und
# werden später zur Ableitung der Distanz zwischen Karteninhaber und
# Händler genutzt.

# ------------------------------------------------------------
# 1.9 Zielvariable: Klassenverteilung und Baseline-Accuracy
# ------------------------------------------------------------

# Zunächst wird untersucht, wie stark die beiden Klassen der
# Zielvariable im Datensatz vertreten sind.
# Neben der absoluten Anzahl wird der prozentuale Anteil
# von Betrug und keinem Betrug berechnet.

fraud_häufigkeit <- df %>%
  count(is_fraud_eda) %>%
  mutate(
    anteil_prozent = round(n / sum(n) * 100, 3)
  )

fraud_häufigkeit

# Ergebnis:
# Der Datensatz enthält 565 Betrugsfälle und 99.435 reguläre
# Transaktionen. Betrugsfälle machen damit lediglich 0,565 %
# aller Beobachtungen aus. Die Zielvariable ist somit stark
# unausgewogen verteilt.


# Baseline-Accuracy:
# Anschließend wird berechnet, welche Accuracy bereits ein Modell
# erreichen würde, das jede Transaktion pauschal als "Kein Betrug"
# einstuft.

baseline_accuracy <- df %>%
  summarise(
    baseline_accuracy_prozent = round(
      mean(is_fraud == "no", na.rm = TRUE) * 100,
      3
    )
  )

baseline_accuracy

# Ergebnis:
# Da 99.435 von 100.000 Transaktionen keine Betrugsfälle sind,
# beträgt die Baseline-Accuracy 99,435 %.
#
# Diese hohe Baseline zeigt, dass Accuracy allein für die spätere
# Modellbewertung nicht ausreichend ist: Ein Modell könnte trotz
# hoher Accuracy keinen einzigen Betrugsfall erkennen.

# ------------------------------------------------------------
# 1.10 Visualisierung 1: Klassenverteilung
# ------------------------------------------------------------

# Die Verteilung der Zielvariable wird grafisch dargestellt,
# um das Klassenungleichgewicht zwischen regulären und
# betrügerischen Transaktionen sichtbar zu machen.
#
# Der sehr kleine Balken der Betrugsfälle ist kein Darstellungsfehler,
# sondern verdeutlicht, dass Betrug im Datensatz nur sehr selten vorkommt.

plot_zielvariable <- ggplot(
  fraud_häufigkeit,
  aes(x = is_fraud_eda, y = n)
) +
  geom_col() +
  geom_text(
    aes(label = paste0(n, " (", anteil_prozent, " %)")),
    vjust = -0.5
  ) +
  labs(
    title = "Verteilung der Zielvariable",
    subtitle = "Starkes Klassenungleichgewicht zwischen Betrug und keinem Betrug",
    x = "Betrugsstatus",
    y = "Anzahl Transaktionen"
  ) +
  theme_minimal()

plot_zielvariable

# Ergebnis:
# Die Grafik verdeutlicht das starke Klassenungleichgewicht im Datensatz.
# Während 99.435 Transaktionen als "Kein Betrug" klassifiziert sind,
# liegen lediglich 565 Betrugsfälle vor. Der Anteil der Betrugsfälle
# beträgt somit nur 0,565 %. Dieses Ungleichgewicht muss bei der
# späteren Modellbewertung berücksichtigt werden.

# ------------------------------------------------------------
# 1.11 Transaktionsbeträge untersuchen
# ------------------------------------------------------------

betrag_statistik <- df %>%
  summarise(
    minimum = round(min(amt, na.rm = TRUE), 2),
    q25 = round(as.numeric(quantile(amt, 0.25, na.rm = TRUE)), 2),
    median = round(median(amt, na.rm = TRUE), 2),
    mittelwert = round(mean(amt, na.rm = TRUE), 2),
    q75 = round(as.numeric(quantile(amt, 0.75, na.rm = TRUE)), 2),
    q95 = round(as.numeric(quantile(amt, 0.95, na.rm = TRUE)), 2),
    q99 = round(as.numeric(quantile(amt, 0.99, na.rm = TRUE)), 2),
    maximum = round(max(amt, na.rm = TRUE), 2),
    standardabweichung = round(sd(amt, na.rm = TRUE), 2)
  )

betrag_statistik


# ------------------------------------------------------------
# 1.12 Visualisierung 2: Verteilung der Transaktionsbeträge
# ------------------------------------------------------------

# Die logarithmische Achse berücksichtigt auch sehr hohe Beträge,
# ohne diese aus dem Datensatz zu entfernen.

plot_betrag_histogramm <- ggplot(
  df,
  aes(x = amt)
) +
  geom_histogram(bins = 60) +
  scale_x_log10() +
  labs(
    title = "Verteilung der Transaktionsbeträge",
    subtitle = "Logarithmische Skalierung aufgrund der Rechtsschiefe",
    x = "Transaktionsbetrag (logarithmische Skala)",
    y = "Anzahl Transaktionen"
  ) +
  theme_minimal()


plot_betrag_histogramm


# ------------------------------------------------------------
# 1.13 Transaktionsbeträge nach Betrugsstatus vergleichen
# ------------------------------------------------------------

betrag_nach_betrug <- df %>%
  group_by(is_fraud_eda) %>%
  summarise(
    anzahl_transaktionen = n(),
    minimum = round(min(amt, na.rm = TRUE), 2),
    median_betrag = round(median(amt, na.rm = TRUE), 2),
    mittelwert_betrag = round(mean(amt, na.rm = TRUE), 2),
    maximum = round(max(amt, na.rm = TRUE), 2)
  )

betrag_nach_betrug


# ------------------------------------------------------------
# 1.14 Visualisierung 3: Betrag nach Betrugsstatus
# ------------------------------------------------------------

plot_betrag_nach_betrug <- ggplot(
  df,
  aes(x = is_fraud_eda, y = amt)
) +
  geom_boxplot() +
  scale_y_log10() +
  labs(
    title = "Transaktionsbeträge nach Betrugsstatus",
    subtitle = "Logarithmische Skalierung aufgrund hoher Einzelbeträge",
    x = "Betrugsstatus",
    y = "Transaktionsbetrag (logarithmische Skala)"
  ) +
  theme_minimal()

plot_betrag_nach_betrug


# ------------------------------------------------------------
# 1.15 Transaktionskategorien untersuchen
# ------------------------------------------------------------

category_häufigkeit <- df %>%
  count(category) %>%
  arrange(desc(n))

category_häufigkeit

fraud_nach_category <- df %>%
  group_by(category) %>%
  summarise(
    anzahl_transaktionen = n(),
    anzahl_betrug = sum(is_fraud == "yes", na.rm = TRUE),
    betrugsanteil_prozent = round(
      anzahl_betrug / anzahl_transaktionen * 100,
      2
    )
  ) %>%
  arrange(desc(betrugsanteil_prozent))

fraud_nach_category


# ------------------------------------------------------------
# 1.16 Visualisierung 4: Betrugsanteil nach Kategorie
# ------------------------------------------------------------

plot_fraud_category <- ggplot(
  fraud_nach_category,
  aes(
    x = reorder(category, betrugsanteil_prozent),
    y = betrugsanteil_prozent
  )
) +
  geom_col() +
  coord_flip() +
  labs(
    title = "Betrugsanteil nach Transaktionskategorie",
    x = "Transaktionskategorie",
    y = "Betrugsanteil in Prozent"
  ) +
  theme_minimal()

plot_fraud_category


# ------------------------------------------------------------
# 1.17 Zeitliche Muster: Betrugsanteil nach Uhrzeit
# ------------------------------------------------------------

fraud_nach_stunde <- df %>%
  group_by(stunde) %>%
  summarise(
    anzahl_transaktionen = n(),
    anzahl_betrug = sum(is_fraud == "yes", na.rm = TRUE),
    betrugsanteil_prozent = round(
      anzahl_betrug / anzahl_transaktionen * 100,
      2
    )
  ) %>%
  arrange(stunde)

fraud_nach_stunde


# ------------------------------------------------------------
# 1.18 Visualisierung 5: Betrugsanteil nach Uhrzeit
# ------------------------------------------------------------

plot_fraud_stunde <- ggplot(
  fraud_nach_stunde,
  aes(x = stunde, y = betrugsanteil_prozent)
) +
  geom_col() +
  labs(
    title = "Betrugsanteil nach Uhrzeit",
    subtitle = "Untersuchung möglicher Auffälligkeiten im Tagesverlauf",
    x = "Stunde des Tages",
    y = "Betrugsanteil in Prozent"
  ) +
  theme_minimal()

plot_fraud_stunde


# ------------------------------------------------------------
# 1.19 Nachtstunden zusammengefasst untersuchen
# ------------------------------------------------------------

fraud_nach_nachtstunden <- df %>%
  group_by(nachtstunden) %>%
  summarise(
    anzahl_transaktionen = n(),
    anzahl_betrug = sum(is_fraud == "yes", na.rm = TRUE),
    betrugsanteil_prozent = round(
      anzahl_betrug / anzahl_transaktionen * 100,
      2
    )
  )

fraud_nach_nachtstunden

anteil_betrug_nacht <- df %>%
  summarise(
    anzahl_betrug_gesamt = sum(is_fraud == "yes", na.rm = TRUE),
    anzahl_betrug_nacht = sum(
      is_fraud == "yes" & nachtstunden == "22 bis 3 Uhr",
      na.rm = TRUE
    ),
    anteil_betrugsfälle_nacht_prozent = round(
      anzahl_betrug_nacht / anzahl_betrug_gesamt * 100,
      2
    )
  )

anteil_betrug_nacht


# ------------------------------------------------------------
# 1.20 Wochentage untersuchen
# ------------------------------------------------------------

fraud_nach_wochentag <- df %>%
  group_by(wochentag) %>%
  summarise(
    anzahl_transaktionen = n(),
    anzahl_betrug = sum(is_fraud == "yes", na.rm = TRUE),
    betrugsanteil_prozent = round(
      anzahl_betrug / anzahl_transaktionen * 100,
      2
    )
  )

fraud_nach_wochentag


# ------------------------------------------------------------
# 1.21 Visualisierung 6: Betrugsanteil nach Wochentag
# ------------------------------------------------------------

plot_fraud_wochentag <- ggplot(
  fraud_nach_wochentag,
  aes(x = wochentag, y = betrugsanteil_prozent)
) +
  geom_col() +
  labs(
    title = "Betrugsanteil nach Wochentag",
    x = "Wochentag",
    y = "Betrugsanteil in Prozent"
  ) +
  theme_minimal()

plot_fraud_wochentag


# ------------------------------------------------------------
# 1.22 Altersstruktur untersuchen
# ------------------------------------------------------------

alter_statistik <- df %>%
  summarise(
    minimum_alter = min(alter, na.rm = TRUE),
    median_alter = round(median(alter, na.rm = TRUE), 2),
    durchschnittsalter = round(mean(alter, na.rm = TRUE), 2),
    maximum_alter = max(alter, na.rm = TRUE),
    anteil_unter_25_prozent = round(
      mean(alter < 25, na.rm = TRUE) * 100,
      2
    ),
    anteil_ab_65_prozent = round(
      mean(alter >= 65, na.rm = TRUE) * 100,
      2
    )
  )

alter_statistik

alter_nach_betrug <- df %>%
  group_by(is_fraud_eda) %>%
  summarise(
    anzahl_transaktionen = n(),
    median_alter = round(median(alter, na.rm = TRUE), 2),
    durchschnittsalter = round(mean(alter, na.rm = TRUE), 2)
  )

alter_nach_betrug


# ------------------------------------------------------------
# 1.23 Visualisierung 7: Altersverteilung
# ------------------------------------------------------------

plot_altersverteilung <- ggplot(
  df,
  aes(x = alter)
) +
  geom_histogram(bins = 40) +
  labs(
    title = "Altersverteilung der Karteninhaberinnen und Karteninhaber",
    x = "Alter zum Transaktionszeitpunkt",
    y = "Anzahl Transaktionen"
  ) +
  theme_minimal()

plot_altersverteilung


# ------------------------------------------------------------
# 1.24 Sensitives Merkmal Geschlecht nur explorativ untersuchen
# ------------------------------------------------------------

fraud_nach_gender <- df %>%
  group_by(gender) %>%
  summarise(
    anzahl_transaktionen = n(),
    anzahl_betrug = sum(is_fraud == "yes", na.rm = TRUE),
    betrugsanteil_prozent = round(
      anzahl_betrug / anzahl_transaktionen * 100,
      2
    )
  )

fraud_nach_gender


# ------------------------------------------------------------
# 1.25 Zentrale EDA-Ergebnisse gesammelt ausgeben
# ------------------------------------------------------------

daten_überblick
datentypen
fehlende_werte
duplikat_prüfung
plausibilitätsprüfung
fraud_häufigkeit
baseline_accuracy
betrag_statistik
betrag_nach_betrug
fraud_nach_category
fraud_nach_stunde
fraud_nach_nachtstunden
anteil_betrug_nacht
fraud_nach_wochentag
alter_statistik
alter_nach_betrug
fraud_nach_gender


# ------------------------------------------------------------
# 1.26 Relevante EDA-Grafiken gesammelt anzeigen
# ------------------------------------------------------------

plot_zielvariable
plot_betrag_histogramm
plot_betrag_nach_betrug
plot_fraud_category
plot_fraud_stunde
plot_fraud_wochentag
plot_altersverteilung

# ============================================================
# 2: DATA PREPARATION & FEATURE ENGINEERING
# ============================================================


# ------------------------------------------------------------
# 2.1 Fachlich sinnvolle neue Variablen ableiten
# ------------------------------------------------------------

# Die Koordinaten des Karteninhabers und des Händlers werden genutzt,
# um die räumliche Distanz der Transaktion zu berechnen.
# Dafür wird die Haversine-Formel verwendet.

haversine_km <- function(lat1, long1, lat2, long2) {
  erdradius_km <- 6371
  lat1_rad <- lat1 * pi / 180
  lat2_rad <- lat2 * pi / 180
  lat_diff <- (lat2 - lat1) * pi / 180
  long_diff <- (long2 - long1) * pi / 180
  a <- sin(lat_diff / 2)^2 +
    cos(lat1_rad) * cos(lat2_rad) * sin(long_diff / 2)^2
  distanz <- 2 * erdradius_km * asin(pmin(1, sqrt(a)))
  return(distanz)
}


# Neue Variablen erzeugen

df_features <- df %>%
  mutate(
    # Zeitbasierte Merkmale:
    # Auffällige Nachtstunden wurden aus der EDA abgeleitet.
    is_night = factor(
      if_else(
        stunde %in% c(22, 23, 0, 1, 2, 3),
        "yes",
        "no"
      ),
      levels = c("no", "yes")
    ),
    
    # Wochenende als weiteres zeitbezogenes Merkmal
    is_weekend = factor(
      if_else(
        wochentag_num %in% c(1, 7),
        "yes",
        "no"
      ),
      levels = c("no", "yes")
    ),
    
    # Monat der Transaktion als zusätzliches zeitliches Merkmal
    monat = as.numeric(
      format(
        trans_date_trans_time,
        "%m")
    ),
    
    # Distanz zwischen Wohnort und Händlerstandort
    dist_km = haversine_km(
      lat,
      long,
      merch_lat,
      merch_long
    ),
    # Logarithmische Transformationen stark rechtsschiefer Variablen.
    # log1p erlaubt eine Transformation auch dann, wenn ein Wert 0 wäre.
    log_amt = log1p(amt),
    log_city_pop = log1p(city_pop),
    log_dist_km = log1p(dist_km)
  )

# Hinweis zur Vermeidung von Data Leakage:
# Die hier erzeugten Features sind deterministisch aus der jeweiligen
# Transaktion ableitbar. Deshalb ist die Berechnung vor dem Split
# unproblematisch. Aggregierte Features wie Händler-Median, Kartenhistorie
# oder Fraud-Raten je Kategorie dürften dagegen nur innerhalb des
# jeweiligen Trainingsdatensatzes bzw. Fold-Trainingsfensters berechnet
# werden.


# ------------------------------------------------------------
# 2.2 Neu erzeugte Variablen kontrollieren
# ------------------------------------------------------------

feature_überblick <- df_features %>%
  select(
    is_fraud,
    amt,
    log_amt,
    alter,
    city_pop,
    log_city_pop,
    dist_km,
    log_dist_km,
    stunde,
    monat,
    wochentag,
    is_night,
    is_weekend
  )

glimpse(feature_überblick)
summary(feature_überblick)


# ------------------------------------------------------------
# 2.3 Distanzvariable explorativ prüfen
# ------------------------------------------------------------

distanz_nach_betrug <- df_features %>%
  group_by(is_fraud_eda) %>%
  summarise(
    anzahl_transaktionen = n(),
    mittelwert_distanz_km = round(mean(dist_km, na.rm = TRUE), 2),
    median_distanz_km = round(median(dist_km, na.rm = TRUE), 2),
    maximum_distanz_km = round(max(dist_km, na.rm = TRUE), 2)
  )

distanz_nach_betrug

# ------------------------------------------------------------
# 2.4 Variablenauswahl für den späteren Modelldatensatz
# ------------------------------------------------------------

# Ausgeschlossene Variablen:
#
# trans_date_trans_time: Wird nur als Hilfsvariable für den zeitbasierten
#                        Train/Test-Split genutzt, aber nicht als Prädiktor.
# trans_date: Das genaue Datum wird nicht direkt als Modellvariable genutzt,
#             da allgemeinere zeitliche Muster bereits über Stunde, Monat,
#             Wochentag, is_night und is_weekend abgebildet werden.
# cc_num: Identifikator einer Kreditkarte.
# trans_num: Eindeutiger Transaktions-Identifier.
# first, last, street: Personenbezogene Identifikatoren.
# zip, merch_zipcode: Postleitzahl-Codes; merch_zipcode enthält zudem NAs.
# dob: Alter wurde bereits abgeleitet.
# merchant: Sehr viele einzelne Händler; Risiko unnötiger Granularität.
# job, city: Sehr granulare kategoriale Informationen.
# lat, long, merch_lat, merch_long: Distanz wurde bereits daraus berechnet.
# gender: Sensitives Merkmal; wird analysiert, aber nicht als Prädiktor genutzt.
# city_pop: Stattdessen wird die logarithmierte Variante log_city_pop verwendet.
# is_fraud_eda, wochentag_num, nachtstunden: Nur für die explorative Darstellung erzeugt.

# Bewusst aufgenommene Variablen:
# category: Fachlich relevante Transaktionsart, da Betrugsrisiken je Kategorie variieren können.
# state: Geografische Information auf aggregierter Ebene; weniger granular als Stadt, PLZ oder Koordinaten.
# amt und dist_km:
#                         Werden zusätzlich zu ihren logarithmierten
#                         Varianten aufgenommen. Baumverfahren und XGBoost
#                         können auch mit schief verteilten numerischen
#                         Variablen umgehen. Die Rohwerte können zusätzliche
#                         Informationen über absolute Betrags- und
#                         Distanzunterschiede liefern.
#
# stunde, wochentag:
#                         Werden zusätzlich als Modellvariablen genutzt,
#                         um feinere zeitliche Muster abzubilden.
#
# monat:
#                         Wird als zusätzliches zeitliches Merkmal genutzt,
#                         um mögliche saisonale Muster abzubilden.

df_model_mit_zeit <- df_features %>%
  select(
    trans_date_trans_time,
    is_fraud,
    amt,
    log_amt,
    category,
    state,
    alter,
    log_city_pop,
    dist_km,
    log_dist_km,
    stunde,
    monat,
    wochentag,
    is_night,
    is_weekend
  )

df_model <- df_model_mit_zeit %>%
  select(-trans_date_trans_time)


# ------------------------------------------------------------
# 2.5 Finalen Modelldatensatz prüfen
# ------------------------------------------------------------

# Struktur des finalen Datensatzes
glimpse(df_model)

# Anzahl Beobachtungen und Variablen
dim(df_model)

# Fehlende Werte im finalen Modelldatensatz
fehlende_werte_model <- df_model %>%
  summarise(
    across(
      everything(),
      ~ sum(is.na(.x))
    )
  ) %>%
  pivot_longer(
    cols = everything(),
    names_to = "variable",
    values_to = "anzahl_fehlend"
  )

fehlende_werte_model

# Prüfen der Faktorstufen von is_fraud.
# Für die spätere Modellbewertung soll "yes" als Betrugsfall die positive Klasse sein.
# Wenn die Reihenfolge "no", "yes" lautet, steht "yes" an zweiter Stelle.
# Dann kann später bei ROC-AUC event_level = "second" verwendet werden.

levels(df_model$is_fraud)

# ------------------------------------------------------------
# 2.6 Separaten Datensatz für spätere Fairnessprüfung vorbereiten
# ------------------------------------------------------------

# Geschlecht wird nicht für die Modellschätzung genutzt,
# kann aber später zur Prüfung der Modellresultate verwendet werden.

df_fairness <- df_features %>%
  select(
    trans_num,
    gender,
    alter,
    state,
    is_fraud
  )

glimpse(df_fairness)


# ============================================================
# 3: MODELING
# Geeignete Klassifikationsverfahren trainieren und
# Hyperparameter tunen
# ============================================================


# ------------------------------------------------------------
# 3.1 Benötigte Pakete für die Modellierung kontrollieren
# ------------------------------------------------------------

# Alle Pakete werden zentral in Abschnitt 0 geladen. Dadurch bleibt die
# Paket-Reihenfolge stabil. Besonders wichtig ist, dass dplyr nach xgboost
# geladen wird, damit slice() und slice_head() aus dplyr verwendet werden.

catboost_verfuegbar


# ------------------------------------------------------------
# 3.2 Zielvariable für die Modellierung kontrollieren
# ------------------------------------------------------------

# Die Zielvariable wurde bereits bei der Anpassung der Datentypen (Abschnitt 1.2) vorbereitet.
# "yes" steht für Betrug und ist als erste Faktorstufe definiert,
# da Betrug die relevante Ereignisklasse ist.
#
# Erwarteter Output:
# "yes" "no"

levels(df_model$is_fraud)

# ------------------------------------------------------------
# 3.3 Trainings- und Testdaten erstellen
# ------------------------------------------------------------

# Der vorbereitete Modelldatensatz wird chronologisch in Trainings- und
# Testdaten aufgeteilt. Die früheren 80 % der Transaktionen werden für
# Training, Tuning und Modellauswahl genutzt. Die letzten 20 % bleiben
# als echter Zukunftstest bis zur finalen Evaluation reserviert.
#
# trans_date_trans_time dient dabei nur als Sortier- und Splitvariable.
# Sie wird vor dem Modelltraining wieder entfernt und geht nicht als
# Prädiktor in die Modelle ein.

set.seed(123)

daten_sortiert <- df_model_mit_zeit %>%
  arrange(trans_date_trans_time)

anzahl_train <- floor(0.8 * nrow(daten_sortiert))
anzahl_test <- nrow(daten_sortiert) - anzahl_train

train_data <- daten_sortiert %>%
  slice_head(n = anzahl_train) %>%
  select(-trans_date_trans_time)

test_data <- daten_sortiert %>%
  slice_tail(n = anzahl_test) %>%
  select(-trans_date_trans_time)


# ------------------------------------------------------------
# 3.4 Klassenverteilung in Trainings- und Testdaten kontrollieren
# ------------------------------------------------------------

klassenverteilung_train <- train_data %>%
  count(is_fraud) %>%
  mutate(
    anteil_prozent = round(n / sum(n) * 100, 3)
  )

klassenverteilung_test <- test_data %>%
  count(is_fraud) %>%
  mutate(
    anteil_prozent = round(n / sum(n) * 100, 3)
  )

klassenverteilung_train
klassenverteilung_test

# Ergebnis:
# Durch den zeitbasierten 80/20-Split simuliert der Testdatensatz die
# spätere Anwendung auf zukünftige Transaktionen. Da Betrug selten ist,
# wird die Klassenverteilung in beiden Teilmengen explizit kontrolliert.
# Die Testdaten werden weder für Modellwahl noch für Schwellenwertsuche
# oder Ensemble-Gewichtung verwendet.


# ------------------------------------------------------------
# 3.5 Recipe für die Modellierung erstellen
# ------------------------------------------------------------

# Das Recipe legt fest, wie die Daten vor dem Modelltraining vorbereitet werden.
#
# is_fraud ist die Zielvariable.
# Die übrigen Variablen werden als Prädiktoren genutzt.
#
# Kategoriale Prädiktoren wie category, state, wochentag,
# is_night und is_weekend werden in Dummy-Variablen umgewandelt.
#
# step_zv() entfernt mögliche Variablen ohne Streuung.
# Solche Variablen liefern keine Information zur Unterscheidung
# zwischen Betrugsfällen und regulären Transaktionen.
#
# Eine zusätzliche Standardisierung numerischer Variablen wird nicht
# durchgeführt. Die stark rechtsschiefen numerischen Merkmale wurden
# bereits im Feature Engineering (Abschnitt 2.1) logarithmiert. Für Entscheidungsbaum und
# Random Forest ist eine Standardisierung zudem nicht erforderlich.

model_recipe <- recipe(
  is_fraud ~ .,
  data = train_data
) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_zv(all_predictors())

model_recipe

# ------------------------------------------------------------
# 3.6 Recipe testweise auf Trainingsdaten anwenden
# ------------------------------------------------------------

# Das Recipe wird einmal testweise auf die Trainingsdaten angewendet,
# um zu prüfen, ob die Verarbeitung technisch funktioniert.
# Im späteren Workflow passiert dies automatisch.

recipe_vorbereitet <- prep(
  model_recipe,
  training = train_data
)

train_data_verarbeitet <- bake(
  recipe_vorbereitet,
  new_data = NULL
)

glimpse(train_data_verarbeitet)
dim(train_data_verarbeitet)

# Kontrolle, ob durch das Recipe fehlende Werte entstanden sind

fehlende_werte_train_verarbeitet <- train_data_verarbeitet %>%
  summarise(
    across(
      everything(),
      ~ sum(is.na(.x))
    )
  ) %>%
  pivot_longer(
    cols = everything(),
    names_to = "variable",
    values_to = "anzahl_fehlend"
  ) %>%
  filter(anzahl_fehlend > 0)

fehlende_werte_train_verarbeitet

# Ergebnis:
# Das Recipe wurde erfolgreich auf die Trainingsdaten angewendet.
# Die Anzahl der Beobachtungen bleibt mit 80.000 unverändert.
#
# Durch die Dummy-Codierung der kategorialen Prädiktoren steigt
# die Anzahl der Variablen gegenüber dem ursprünglichen Modelldatensatz.
# Die Zielvariable is_fraud bleibt erhalten.
#
# Die leere Ausgabetabelle der Fehlwertprüfung zeigt, dass durch
# die Verarbeitung keine neuen fehlenden Werte entstanden sind.

# ------------------------------------------------------------
# 3.7 Cross Validation vorbereiten
# ------------------------------------------------------------

# Für Modellvergleich und Hyperparameter-Tuning wird eine zeitbasierte
# Cross Validation innerhalb der Trainingsdaten genutzt.
# Die Testdaten bleiben dabei unberührt.
#
# rolling_origin() bildet mehrere aufeinanderfolgende Validierungsfenster:
# Für jeden Fold wird auf früheren Transaktionen trainiert und auf späteren
# Transaktionen validiert. Das passt besser zu Fraud- und Transaktionsdaten
# als zufällig gemischte Folds, weil die spätere Anwendung ebenfalls auf
# zukünftigen Transaktionen erfolgt.

set.seed(123)

anzahl_cv_folds <- 5
anzahl_cv_assess <- floor(nrow(train_data) * 0.08)
anzahl_cv_initial <- nrow(train_data) -
  anzahl_cv_folds * anzahl_cv_assess

cv_folds <- rolling_origin(
  train_data,
  initial = anzahl_cv_initial,
  assess = anzahl_cv_assess,
  skip = anzahl_cv_assess - 1,
  cumulative = TRUE
)

cv_folds


# ------------------------------------------------------------
# 3.8 Bewertungskennzahlen festlegen
# ------------------------------------------------------------

# Die Modelle werden anhand mehrerer Kennzahlen bewertet.
#
# roc_auc:
# Bewertet, wie gut ein Modell Betrug und reguläre Transaktionen anhand
# der vorhergesagten Wahrscheinlichkeiten unterscheiden kann.
#
# sens:
# Sensitivität; Anteil der tatsächlichen Betrugsfälle, die korrekt erkannt werden.
#
# spec:
# Spezifität; Anteil der regulären Transaktionen, die korrekt als
# "Kein Betrug" erkannt werden.
#
# Da "yes" die erste Faktorstufe ist, wird Betrug als positives Ereignis bewertet.

model_metrics <- metric_set(
  roc_auc,
  sens,
  spec
)

model_metrics


# ============================================================
# MODELL 1: LOGISTISCHE REGRESSION
# ============================================================


# ------------------------------------------------------------
# 3.9 Logistische Regression definieren
# ------------------------------------------------------------

# Die logistische Regression dient als einfaches Basismodell.
# Sie ist gut nachvollziehbar und schätzt für jede Transaktion
# eine Betrugswahrscheinlichkeit.

log_reg_model <- logistic_reg() %>%
  set_engine("glm") %>%
  set_mode("classification")

log_reg_model


# ------------------------------------------------------------
# 3.10 Workflow für logistische Regression erstellen
# ------------------------------------------------------------

# Der Workflow verbindet das Recipe mit dem Modell.
# Dadurch werden die Daten vor dem Training automatisch vorbereitet.

log_reg_workflow <- workflow() %>%
  add_recipe(model_recipe) %>%
  add_model(log_reg_model)

log_reg_workflow


# ------------------------------------------------------------
# 3.11 Logistische Regression mittels Cross Validation prüfen
# ------------------------------------------------------------

# Die logistische Regression wird mit der 5-fachen Cross Validation geprüft.
# Die Testdaten werden dabei noch nicht verwendet.

set.seed(123)

resampling_log_reg <- fit_resamples(
  log_reg_workflow,
  resamples = cv_folds,
  metrics = model_metrics,
  control = control_resamples(
    save_pred = TRUE,
    save_workflow = TRUE
  )
)

log_reg_cv_metrics <- collect_metrics(
  resampling_log_reg
)

log_reg_cv_metrics

# ------------------------------------------------------------
# 3.12 Logistische Regression final trainieren
# ------------------------------------------------------------

# Das Modell wird nun auf den gesamten Trainingsdaten trainiert.

log_reg_fit <- log_reg_workflow %>%
  fit(data = train_data)

log_reg_fit

# ============================================================
# MODELL 2: ENTSCHEIDUNGSBAUM
# ============================================================


# ------------------------------------------------------------
# 3.13 Entscheidungsbaum definieren
# ------------------------------------------------------------

# Der Entscheidungsbaum kann nichtlineare Zusammenhänge und einfache
# Entscheidungsregeln abbilden.
#
# Die Hyperparameter werden später per Cross Validation getunt:
# cost_complexity: steuert das Zurückschneiden des Baumes.
# tree_depth: maximale Tiefe des Baumes.
# min_n: Mindestanzahl an Beobachtungen in einem Knoten.

entscheidungsbaum <- decision_tree(
  cost_complexity = tune(),
  tree_depth = tune(),
  min_n = tune()
) %>%
  set_engine("rpart") %>%
  set_mode("classification")

entscheidungsbaum


# ------------------------------------------------------------
# 3.14 Workflow für Entscheidungsbaum erstellen
# ------------------------------------------------------------

entscheidungsbaum_workflow <- workflow() %>%
  add_recipe(model_recipe) %>%
  add_model(entscheidungsbaum)

entscheidungsbaum_workflow


# ------------------------------------------------------------
# 3.15 Tuning-Grid für Entscheidungsbaum erstellen
# ------------------------------------------------------------

# Für den Entscheidungsbaum werden verschiedene Kombinationen
# der drei Hyperparameter geprüft.
#
# cost_complexity:
# Steuert das Zurückschneiden des Baumes.
#
# tree_depth:
# Begrenzt die maximale Tiefe des Baumes.
#
# min_n:
# Bestimmt die Mindestanzahl an Beobachtungen, die für
# weitere Aufteilungen erforderlich ist.
#
# Mit drei Stufen je Hyperparameter entstehen insgesamt
# 3 * 3 * 3 = 27 Kombinationen.
# Dadurch werden unterschiedliche Baumkomplexitäten geprüft,
# ohne den Rechenaufwand unnötig stark zu erhöhen.

entscheidungsbaum_grid <- grid_regular(
  cost_complexity(range = c(-6, -1)),
  tree_depth(range = c(2L, 15L)),
  min_n(range = c(2L, 40L)),
  levels = c(3, 3, 3)
)

entscheidungsbaum_grid
nrow(entscheidungsbaum_grid)

# ------------------------------------------------------------
# 3.16 Entscheidungsbaum tunen
# ------------------------------------------------------------

# Für jede Parameterkombination wird die Modellgüte anhand der
# 5-fachen Cross Validation geprüft.
#
# Die Auswahl der besten Kombination erfolgt anhand der ROC-AUC.
# Die Vorhersagen der einzelnen Tuning-Durchläufe werden gespeichert,
# da sie später für die Out-of-Fold-Auswertung und das Stacking
# benötigt werden.

set.seed(123)

entscheidungsbaum_tuning <- tune_grid(
  entscheidungsbaum_workflow,
  resamples = cv_folds,
  grid = entscheidungsbaum_grid,
  metrics = model_metrics,
  control = control_grid(
    save_pred = TRUE,
    save_workflow = TRUE
  )
)

entscheidungsbaum_tuning

# ------------------------------------------------------------
# 3.17 Optimale Hyperparameter des Entscheidungsbaums bestimmen
# ------------------------------------------------------------

# Die zehn besten Parameterkombinationen werden anhand der
# durchschnittlichen ROC-AUC innerhalb der Cross Validation angezeigt.
# Die Testdaten werden dabei weiterhin nicht verwendet.

beste_ergebnisse_entscheidungsbaum <- show_best(
  entscheidungsbaum_tuning,
  metric = "roc_auc",
  n = 10
)

beste_ergebnisse_entscheidungsbaum

beste_parameter_entscheidungsbaum <- select_best(
  entscheidungsbaum_tuning,
  metric = "roc_auc"
)

beste_parameter_entscheidungsbaum

# Kennzahlen der ausgewählten Entscheidungsbaum-Konfiguration anzeigen

kennzahlen_bester_entscheidungsbaum <- collect_metrics(
  entscheidungsbaum_tuning
) %>%
  filter(
    cost_complexity == beste_parameter_entscheidungsbaum$cost_complexity[[1]],
    tree_depth == beste_parameter_entscheidungsbaum$tree_depth[[1]],
    min_n == beste_parameter_entscheidungsbaum$min_n[[1]]
  ) %>%
  select(
    cost_complexity,
    tree_depth,
    min_n,
    .metric,
    mean,
    n,
    std_err
  )

kennzahlen_bester_entscheidungsbaum

# Ergebnis: # Als optimale Hyperparameterkombination des Entscheidungsbaums wurde 
# cost_complexity = 0,000001, tree_depth = 15 und min_n = 21 ausgewählt. 
# 
# Diese Konfiguration erreicht innerhalb der 5-fachen Cross Validation 
# auf den Trainingsdaten eine durchschnittliche ROC-AUC von gerundet 
# 0,964. Der Entscheidungsbaum besitzt damit eine sehr gute Fähigkeit, 
# Betrugsfälle von regulären Transaktionen zu unterscheiden. 
# 
# Die durchschnittliche Sensitivität beträgt gerundet 0,681. 
# Beim standardmäßigen Klassifikationsschwellenwert werden somit 
# im Mittel etwa 68,1 % der tatsächlichen Betrugsfälle erkannt. 
# 
# Die durchschnittliche Spezifität beträgt gerundet 0,999. 
# Reguläre Transaktionen werden damit nahezu vollständig korrekt 
# als "Kein Betrug" klassifiziert. 
# 
# Die Auswahl betrifft ausschließlich die optimale Konfiguration 
# des Entscheidungsbaums innerhalb der Trainingsdaten. 
# Die finale Auswahl zwischen den Modellarten erfolgt erst in 
# der Modellauswahl anhand von OOF-Predictions aus train_data sowie der
# Kosten-/Ertragsfunktion.

# ------------------------------------------------------------
# 3.18 Finalen Entscheidungsbaum trainieren
# ------------------------------------------------------------

finaler_workflow_entscheidungsbaum <- finalize_workflow(
  entscheidungsbaum_workflow,
  beste_parameter_entscheidungsbaum
)

set.seed(123)

entscheidungsbaum_fit <- finaler_workflow_entscheidungsbaum %>%
  fit(data = train_data)

entscheidungsbaum_fit


# ============================================================
# MODELL 3: RANDOM FOREST
# ============================================================


# ------------------------------------------------------------
# 3.19 Random-Forest-Modell definieren
# ------------------------------------------------------------

# Der Random Forest ist ein Ensemble-Verfahren.
# Er kombiniert viele Entscheidungsbäume und kann komplexe Muster erkennen.

# Um den Rechenaufwand zu begrenzen, wird der Random Forest hier als
# schlanker Challenger trainiert:
# - trees wird von 1000 auf 500 reduziert.
# - mtry und min_n werden weiterhin getunt.
# - das Tuning-Grid wird deutlich kleiner gehalten.

# Dadurch bleibt der Random Forest im Modellvergleich enthalten, ohne das
# Tuning unnötig stark zu dominieren.

# num.threads = 1 verhindert, dass ranger intern zusätzlich mehrere
# Kerne nutzt. Die Parallelisierung erfolgt später kontrolliert über
# tune_grid() und future.

rf_tune_model <- rand_forest(
  trees = 500,
  mtry = tune(),
  min_n = tune()
) %>%
  set_engine(
    "ranger",
    importance = "impurity",
    num.threads = 1
  ) %>%
  set_mode("classification")

rf_tune_model


# ------------------------------------------------------------
# 3.20 Workflow für Random Forest erstellen
# ------------------------------------------------------------

rf_tune_workflow <- workflow() %>%
  add_recipe(model_recipe) %>%
  add_model(rf_tune_model)

rf_tune_workflow


# ------------------------------------------------------------
# 3.21 Tuning-Grid für Random Forest festlegen
# ------------------------------------------------------------

# Da der Random Forest rechenintensiver als ein einzelner
# Entscheidungsbaum ist, wird ein kompaktes Tuning-Grid verwendet.
#
# mtry wird mit wenigen sinnvollen Stufen geprüft. min_n wird ebenfalls
# kompakt getunt.
#
# Bei der 5-fachen Cross Validation werden damit insgesamt
# 3 * 4 * 5 = 60 Random-Forest-Modelle geschätzt.
# Jedes Modell enthält 500 Bäume.

rf_grid <- grid_regular(
  mtry(range = c(5L, 30L)),
  min_n(range = c(10L, 80L)),
  levels = c(3, 4)
)

rf_grid
nrow(rf_grid)

# ------------------------------------------------------------
# 3.22 Parallelisierung für das Random-Forest-Tuning vorbereiten
# ------------------------------------------------------------

# Für das Random-Forest-Tuning werden 6 Kerne genutzt,
# damit der Rechner während des Trainings stabil bleibt.
#
# Die Parallelisierung erfolgt im Stil des Vorlesungscodes über
# future und doFuture. ranger selbst wurde mit num.threads = 1
# eingestellt, damit keine doppelte Parallelisierung entsteht.

anzahl_kerne <- 6

cl <- makeCluster(
  anzahl_kerne,
  type = "PSOCK"
)

clusterEvalQ(cl, {
  library(tidymodels)
  library(ranger)
  NULL
})

plan(
  cluster,
  workers = cl
)

registerDoFuture()


# ------------------------------------------------------------
# 3.23 Random-Forest-Tuning durchführen
# ------------------------------------------------------------

# Alle Kombinationen aus dem Grid werden mittels Cross Validation
# innerhalb der Trainingsdaten geprüft.
#
# Die Auswahl der optimalen Hyperparameter erfolgt anhand der ROC-AUC.
# Die reservierten Testdaten werden weiterhin nicht verwendet.
#
# Für das spätere Stacking werden die Vorhersagen der einzelnen
# Tuning-Durchläufe sowie der Workflow gespeichert.
#
# Durch parallel_over = "everything" wird das Tuning über mehrere
# Folds und Parameterkombinationen parallelisiert.

ctrl_rf <- control_grid(
  save_pred = TRUE,
  save_workflow = TRUE,
  verbose = TRUE,
  parallel_over = "everything",
  allow_par = TRUE,
  pkgs = c("tidymodels", "ranger")
)

set.seed(123)

rf_tune_result <- tune_grid(
  rf_tune_workflow,
  resamples = cv_folds,
  grid = rf_grid,
  metrics = model_metrics,
  control = ctrl_rf
)

rf_tune_result

show_notes(rf_tune_result)

# Parallelisierung nach dem Tuning wieder beenden

stopCluster(cl)

plan(sequential)

# ------------------------------------------------------------
# 3.24 Tuning-Ergebnisse des Random Forest anzeigen
# ------------------------------------------------------------

rf_tuning_ergebnisse <- collect_metrics(rf_tune_result) %>%
  select(mtry, min_n, .metric, mean, n, std_err)

rf_tuning_ergebnisse

# mtry:
# Gibt an, wie viele Variablen bei jeder Aufteilung eines Baumes geprüft werden.
#
# min_n:
# Gibt an, wie viele Beobachtungen mindestens in einem Knoten
# vorhanden sein müssen, damit dieser weiter aufgeteilt werden kann.
#
# .metric:
# Bewertungskennzahl, z. B. roc_auc, sens oder spec.
#
# mean:
# Durchschnittlicher Wert der jeweiligen Kennzahl über die Cross-Validation-Folds.
#
# std_err:
# Standardfehler der Kennzahl über die Folds.


# ------------------------------------------------------------
# 3.25 Beste Hyperparameter-Kombination auswählen
# ------------------------------------------------------------

best_rf <- select_best(
  rf_tune_result,
  metric = "roc_auc"
)

best_rf

# Das Ergebnis zeigt die Kombination aus mtry und min_n, die in der
# Cross Validation die höchste ROC-AUC erreicht hat.

# Kennzahlen der ausgewählten Random-Forest-Konfiguration anzeigen

kennzahlen_best_rf <- rf_tuning_ergebnisse %>%
  filter(
    mtry == best_rf$mtry,
    min_n == best_rf$min_n
  )

kennzahlen_best_rf

# Ergebnis:
# Die beste Random-Forest-Konfiguration verwendet mtry = 17 und min_n = 33.
# In der zeitbasierten Cross Validation erreicht diese Konfiguration eine
# ROC-AUC von 0.988. Damit ist der Random Forest ein sehr starker
# Vergleichskandidat.
#
# Die Sensitivität liegt im Mittel bei 0.609, die Spezifität nahezu bei
# 1.000. Das Modell erkennt also viele reguläre Transaktionen sehr sicher,
# lässt bei Betrugsfällen aber noch mehr Fälle unentdeckt als im späteren
# schwellenwertoptimierten Vergleich.

# ------------------------------------------------------------
# 3.26 Finalen getunten Random Forest trainieren
# ------------------------------------------------------------

final_rf_workflow <- finalize_workflow(
  rf_tune_workflow,
  best_rf
)

final_rf_workflow

set.seed(123)

final_rf_fit <- final_rf_workflow %>%
  fit(data = train_data)

final_rf_fit


# ============================================================
# MODELL 4: XGBOOST
# ============================================================


# ------------------------------------------------------------
# 3.27 XGBoost-Recipe erstellen
# ------------------------------------------------------------

# XGBoost ist ein Boosting-Verfahren und benötigt numerische Prädiktoren.
# Deshalb werden kategoriale Variablen in Dummy-Variablen umgewandelt.
#
# one_hot = TRUE wird verwendet, damit alle Faktorstufen explizit als
# eigene Dummy-Variablen dargestellt werden. 
# Dies ist angelehnt an das Kursmaterial.

xgb_recipe <- recipe(
  is_fraud ~ .,
  data = train_data
) %>%
  step_dummy(
    all_nominal_predictors(),
    one_hot = TRUE
  ) %>%
  step_zv(all_predictors())

xgb_recipe


# ------------------------------------------------------------
# 3.28 XGBoost-Modell definieren
# ------------------------------------------------------------

# XGBoost ist ein Boosting-Ensemble.
# Anders als beim Random Forest werden die Bäume sequenziell aufgebaut:
# spätere Bäume versuchen, Fehler vorheriger Bäume zu korrigieren.
#
# trees, tree_depth und learn_rate werden getunt.
# sample_size und min_n werden bewusst fest gesetzt, um das Tuning-Grid
# kompakt zu halten und den Rechenaufwand zu begrenzen.

xgb_model <- boost_tree(
  trees = tune(),
  tree_depth = tune(),
  learn_rate = tune(),
  min_n = 10,
  loss_reduction = 0,
  sample_size = 0.8
) %>%
  set_engine("xgboost") %>%
  set_mode("classification")

xgb_model

# ------------------------------------------------------------
# 3.29 Workflow für XGBoost erstellen
# ------------------------------------------------------------

xgb_workflow <- workflow() %>%
  add_recipe(xgb_recipe) %>%
  add_model(xgb_model)

xgb_workflow


# ------------------------------------------------------------
# 3.30 Tuning-Grid für XGBoost festlegen
# ------------------------------------------------------------

# Das Grid wird bewusst kompakt gehalten.
# Bei 2 Werten für trees, 2 Werten für tree_depth und 3 Werten für
# learn_rate entstehen 2 * 2 * 3 = 12 Parameterkombinationen.
#
# Bei 5-facher Cross Validation werden somit 12 * 5 = 60 XGBoost-Modelle
# geschätzt. Das ist deutlich weniger als beim Random-Forest-Tuning.

xgb_grid <- grid_regular(
  trees(range = c(300L, 700L)),
  tree_depth(range = c(3L, 6L)),
  learn_rate(range = c(-3, -1)),
  levels = c(2, 2, 3)
)

xgb_grid
nrow(xgb_grid)


# ------------------------------------------------------------
# 3.31 Parallelisierung für XGBoost vorbereiten
# ------------------------------------------------------------

# Für das XGBoost-Tuning werden erneut 6 Kerne genutzt.
# Dadurch wird das Tuning beschleunigt, ohne alle Kerne des Endgerätes
# vollständig zu belegen.

anzahl_kerne <- 6

cl_xgb <- makeCluster(
  anzahl_kerne,
  type = "PSOCK"
)

clusterEvalQ(cl_xgb, {
  library(tidymodels)
  library(xgboost)
  NULL
})

plan(
  cluster,
  workers = cl_xgb
)

registerDoFuture()


# ------------------------------------------------------------
# 3.32 XGBoost-Tuning durchführen
# ------------------------------------------------------------

ctrl_xgb <- control_grid(
  save_pred = TRUE,
  save_workflow = TRUE,
  verbose = TRUE,
  parallel_over = "everything",
  allow_par = TRUE,
  pkgs = c("tidymodels", "xgboost")
)

set.seed(123)

xgb_tune_result <- tune_grid(
  xgb_workflow,
  resamples = cv_folds,
  grid = xgb_grid,
  metrics = model_metrics,
  control = ctrl_xgb
)

xgb_tune_result

# Parallelisierung nach dem Tuning wieder beenden

stopCluster(cl_xgb)

plan(sequential)


# ------------------------------------------------------------
# 3.33 Beste XGBoost-Hyperparameter auswählen
# ------------------------------------------------------------

xgb_tuning_ergebnisse <- collect_metrics(xgb_tune_result) %>%
  select(trees, tree_depth, learn_rate, .metric, mean, n, std_err)

xgb_tuning_ergebnisse

best_xgb <- select_best(
  xgb_tune_result,
  metric = "roc_auc"
)

best_xgb

kennzahlen_best_xgb <- xgb_tuning_ergebnisse %>%
  filter(
    trees == best_xgb$trees,
    tree_depth == best_xgb$tree_depth,
    learn_rate == best_xgb$learn_rate
  )

kennzahlen_best_xgb

# Ergebnis:
# Die beste XGBoost-Konfiguration verwendet 700 Bäume, eine Baumtiefe von 3
# und eine Lernrate von 0.01. In der Cross Validation erreicht sie eine
# ROC-AUC von 0.980.
#
# XGBoost liefert damit ein gutes Ergebnis, liegt aber unter dem Random Forest
# und später auch unter CatBoost. Die sehr hohe Spezifität zeigt, dass
# reguläre Transaktionen kaum fälschlich als Betrug markiert werden; die
# mittlere Sensitivität von 0.561 zeigt jedoch, dass noch relativ viele
# Betrugsfälle verpasst werden.

# ------------------------------------------------------------
# 3.34 Finales XGBoost-Modell trainieren
# ------------------------------------------------------------

final_xgb_workflow <- finalize_workflow(
  xgb_workflow,
  best_xgb
)

final_xgb_workflow

set.seed(123)

xgb_fit <- final_xgb_workflow %>%
  fit(data = train_data)

xgb_fit

saveRDS(xgb_fit, "output/backup_xgb_fit.rds")
saveRDS(final_xgb_workflow, "output/backup_final_xgb_workflow.rds")
saveRDS(best_xgb, "output/backup_best_xgb.rds")
saveRDS(xgb_tune_result, "output/backup_xgb_tune_result.rds")


# ============================================================
# MODELL 5: CATBOOST
# ============================================================


# ------------------------------------------------------------
# 3.35 CatBoost optional als starken Challenger aufnehmen
# ------------------------------------------------------------

# CatBoost ist ein Gradient-Boosting-Verfahren, das besonders gut mit
# kategorialen Merkmalen umgehen kann. Es wird hier direkt mit dem Paket
# catboost trainiert, also ohne zusätzliche tidymodels-Engine.
#
# Da catboost nicht in jeder R-Installation standardmäßig vorhanden ist,
# wird CatBoost nur trainiert, wenn das Paket verfügbar ist.
#
# Wichtig: Auch CatBoost wird ausschließlich innerhalb der zeitbasierten
# Cross Validation auf train_data getunt. Die Testdaten bleiben unberührt.

catboost_tune_result <- NULL
best_catboost <- NULL
catboost_fit <- NULL
catboost_cv_metrics <- tibble()
catboost_oof_predictions <- tibble()

catboost_prepare_data <- function(daten) {
  daten %>%
    mutate(
      across(
        where(is.character),
        as.factor
      )
    ) %>%
    as.data.frame()
}

catboost_pool <- function(daten, label = NULL) {
  daten_vorbereitet <- catboost_prepare_data(daten)
  
  catboost.load_pool(
    data = daten_vorbereitet,
    label = label
  )
}

catboost_fit_native <- function(
    daten,
    trees,
    tree_depth,
    learn_rate
) {
  x_train <- daten %>%
    select(-is_fraud)
  
  y_train <- as.integer(daten$is_fraud == "yes")
  
  train_pool <- catboost_pool(
    daten = x_train,
    label = y_train
  )
  
  catboost_parameter <- list(
    loss_function = "Logloss",
    eval_metric = "AUC",
    iterations = as.integer(trees),
    depth = as.integer(tree_depth),
    learning_rate = learn_rate,
    random_seed = 123,
    logging_level = "Silent",
    allow_writing_files = FALSE
  )
  
  catboost.train(
    learn_pool = train_pool,
    test_pool = NULL,
    params = catboost_parameter
  )
}

catboost_predict_native <- function(modell, daten) {
  x_neu <- daten %>%
    select(-any_of("is_fraud"))
  
  pred_pool <- catboost_pool(
    daten = x_neu
  )
  
  pred_roh <- catboost.predict(
    model = modell,
    pool = pred_pool,
    prediction_type = "Probability"
  )
  
  pred_yes <- if (is.matrix(pred_roh) || is.data.frame(pred_roh)) {
    as.numeric(pred_roh[, ncol(pred_roh)])
  } else {
    as.numeric(pred_roh)
  }
  
  tibble(
    .pred_no = 1 - pred_yes,
    .pred_yes = pred_yes
  )
}

if (catboost_verfuegbar) {
  
  catboost_grid <- tidyr::expand_grid(
    trees = c(300L, 700L),
    tree_depth = c(4L, 8L),
    learn_rate = c(0.001, 0.01, 0.1)
  )
  
  set.seed(123)
  
  catboost_oof_predictions <- map_dfr(
    seq_len(nrow(catboost_grid)),
    function(parameter_zeile) {
      parameter <- catboost_grid[parameter_zeile, ]
      
      map_dfr(
        seq_along(cv_folds$splits),
        function(fold_nr) {
          split <- cv_folds$splits[[fold_nr]]
          
          daten_train_fold <- analysis(split)
          daten_valid_fold <- assessment(split)
          
          modell_fold <- catboost_fit_native(
            daten = daten_train_fold,
            trees = parameter$trees[[1]],
            tree_depth = parameter$tree_depth[[1]],
            learn_rate = parameter$learn_rate[[1]]
          )
          
          catboost_predict_native(
            modell = modell_fold,
            daten = daten_valid_fold
          ) %>%
            bind_cols(
              daten_valid_fold %>%
                select(is_fraud)
            ) %>%
            mutate(
              .row = row_number(),
              id = cv_folds$id[[fold_nr]],
              trees = parameter$trees[[1]],
              tree_depth = parameter$tree_depth[[1]],
              learn_rate = parameter$learn_rate[[1]]
            )
        }
      )
    }
  )
  
  catboost_cv_metrics <- catboost_oof_predictions %>%
    group_by(
      trees,
      tree_depth,
      learn_rate
    ) %>%
    roc_auc(
      truth = is_fraud,
      .pred_yes,
      event_level = "first"
    ) %>%
    ungroup() %>%
    arrange(desc(.estimate))
  
  best_catboost <- catboost_cv_metrics %>%
    slice(1) %>%
    select(
      trees,
      tree_depth,
      learn_rate
    )
  
  # Ergebnis:
  # Die beste CatBoost-Konfiguration verwendet 300 Bäume, eine Baumtiefe von
  # 8 und eine Lernrate von 0.1. Sie erreicht auf den OOF-Predictions eine
  # ROC-AUC von 0.990 und ist damit die stärkste CatBoost-Variante.
  #
  # Auffällig ist, dass mehrere CatBoost-Konfigurationen sehr nah beieinander
  # liegen. Besonders Varianten mit höherer Lernrate schneiden stark ab,
  # während sehr kleine Lernraten von 0.001 deutlich schlechtere AUC-Werte
  # liefern. Das spricht dafür, dass CatBoost in diesem kompakten Grid von
  # schnelleren Lernschritten profitiert.
  
  catboost_tune_result <- list(
    grid = catboost_grid,
    oof_predictions = catboost_oof_predictions,
    metrics = catboost_cv_metrics,
    best_parameters = best_catboost
  )
  
  set.seed(123)
  
  catboost_fit <- catboost_fit_native(
    daten = train_data,
    trees = best_catboost$trees[[1]],
    tree_depth = best_catboost$tree_depth[[1]],
    learn_rate = best_catboost$learn_rate[[1]]
  )
  
  saveRDS(catboost_fit, "output/backup_catboost_fit.rds")
  saveRDS(best_catboost, "output/backup_best_catboost.rds")
  saveRDS(catboost_tune_result, "output/backup_catboost_tune_result.rds")
  
} else {
  message(
    "CatBoost wurde übersprungen: Paket 'catboost' fehlt."
  )
}


# ============================================================
# MODELL 6: STACKING ENSEMBLE
# ============================================================


# ------------------------------------------------------------
# 3.36 Stacking-Kandidaten zusammenführen
# ------------------------------------------------------------

# Für das Stacking werden die Vorhersagen der Modelle aus der
# Cross Validation genutzt. Dafür mussten die Resampling-Vorhersagen
# und Workflows bei den einzelnen Modellen gespeichert werden.
#
# Das Stacking-Ensemble kombiniert mehrere Modelltypen und lernt,
# welche Modelle bzw. Modellkonfigurationen gemeinsam die besten
# Vorhersagen liefern.

stack_kandidaten <- stacks() %>%
  add_candidates(resampling_log_reg) %>%
  add_candidates(entscheidungsbaum_tuning) %>%
  add_candidates(rf_tune_result) %>%
  add_candidates(xgb_tune_result)

# CatBoost wird direkt mit dem Paket catboost trainiert und liegt daher
# nicht als tidymodels-Resamplingobjekt vor. Deshalb wird CatBoost nicht
# an stacks übergeben, sondern separat über OOF-Predictions verglichen.

stack_kandidaten


# ------------------------------------------------------------
# 3.37 Stacking-Gewichte lernen
# ------------------------------------------------------------

# Beim Blending wird gelernt, welche Modellkandidaten tatsächlich
# zum finalen Ensemble beitragen sollen.
#
# Da beim Standard-Penalty-Grid Konvergenzprobleme mit glmnet auftreten
# können, wird hier ein kleineres und stabileres Penalty-Grid verwendet.

stack_blend <- stack_kandidaten %>%
  blend_predictions(
    penalty = 0.01,
    metric = metric_set(roc_auc)
  )

stack_blend

autoplot(stack_blend)


# ------------------------------------------------------------
# 3.38 Finale Mitglieder des Stacking-Ensembles trainieren
# ------------------------------------------------------------

# Die im Blending ausgewählten Modellmitglieder werden nun final
# trainiert und können anschließend für Vorhersagen genutzt werden.

stack_fit <- stack_blend %>%
  fit_members()

stack_fit


# Stacking-Ergebnisse sichern

saveRDS(stack_fit, "output/backup_stack_fit.rds")
saveRDS(stack_blend, "output/backup_stack_blend.rds")
saveRDS(stack_kandidaten, "output/backup_stack_kandidaten.rds")


# ------------------------------------------------------------
# Abschluss Modellierung
# ------------------------------------------------------------

# In diesem Abschnitt wurden mehrere geeignete Klassifikationsverfahren
# für die Erkennung von Kreditkartenbetrug vorbereitet und trainiert:
# - logistische Regression als nachvollziehbares Basismodell,
# - Entscheidungsbaum als nichtlineares Modell,
# - Random Forest als Ensemble-Verfahren,
# - XGBoost als Boosting-Verfahren,
# - optional CatBoost als starker Challenger für kategoriale Merkmale,
# - Stacking als Meta-Ensemble auf Basis sauberer OOF-Predictions.

# Der Entscheidungsbaum und der Random Forest wurden innerhalb
# der Trainingsdaten mittels Cross Validation und ROC-AUC als
# zentraler Auswahlkennzahl hinsichtlich ihrer Hyperparameter optimiert.
#
# Anschließend wurden die finalisierten Modelle auf dem gesamten
# Trainingsdatensatz trainiert.
#
# Die reservierten Testdaten wurden bislang nicht zur Bewertung oder
# Auswahl der Modelle verwendet. Die unabhängige Evaluation anhand
# von AUC sowie der Kosten-/Ertragsfunktion erfolgt erst im nächsten Abschnitt.


# ------------------------------------------------------------
# 4: MODELLAUSWAHL UND BETRIEBSWIRTSCHAFTLICHE BEWERTUNG
# ------------------------------------------------------------

# ------------------------------------------------------------
# 4.1 Out-of-Fold-Vorhersagen aus train_data sammeln
# ------------------------------------------------------------

# Für Modellwahl, Ensemble-Gewichtung und Schwellenwertsuche werden
# ausschließlich Out-of-Fold-Vorhersagen aus der zeitbasierten
# Cross Validation genutzt. Jede Vorhersage stammt damit aus einem
# Modell, das die jeweilige Validierungsbeobachtung nicht im Training
# gesehen hat.

ensemble_modellname <- function(gewicht_xgb) {
  paste0(
    "Ensemble XGB ",
    format(round(gewicht_xgb, 2), trim = TRUE),
    " RF ",
    format(round(1 - gewicht_xgb, 2), trim = TRUE)
  )
}

oof_vorhersagen_log_reg <- collect_predictions(
  resampling_log_reg
) %>%
  select(
    .row,
    is_fraud,
    .pred_no,
    .pred_yes
  ) %>%
  mutate(
    modell = "Logistische Regression"
  )

oof_vorhersagen_entscheidungsbaum <- collect_predictions(
  entscheidungsbaum_tuning,
  parameters = beste_parameter_entscheidungsbaum
) %>%
  select(
    .row,
    is_fraud,
    .pred_no,
    .pred_yes
  ) %>%
  mutate(
    modell = "Entscheidungsbaum"
  )

oof_vorhersagen_random_forest <- collect_predictions(
  rf_tune_result,
  parameters = best_rf
) %>%
  select(
    .row,
    is_fraud,
    .pred_no,
    .pred_yes
  ) %>%
  mutate(
    modell = "Random Forest"
  )

oof_vorhersagen_xgboost <- collect_predictions(
  xgb_tune_result,
  parameters = best_xgb
) %>%
  select(
    .row,
    is_fraud,
    .pred_no,
    .pred_yes
  ) %>%
  mutate(
    modell = "XGBoost"
  )

oof_vorhersagen_catboost <- tibble()

if (catboost_verfuegbar && !is.null(catboost_tune_result)) {
  oof_vorhersagen_catboost <- catboost_oof_predictions %>%
    semi_join(
      best_catboost,
      by = c("trees", "tree_depth", "learn_rate")
    ) %>%
    select(
      .row,
      is_fraud,
      .pred_no,
      .pred_yes
    ) %>%
    mutate(
      modell = "CatBoost"
    )
}


# ------------------------------------------------------------
# 4.2 Ensemble-Gewichte auf OOF-Predictions bestimmen
# ------------------------------------------------------------

# Die Gewichte des manuellen Soft-Voting-Ensembles werden nicht auf den
# Testdaten ausprobiert. Stattdessen werden Random-Forest- und XGBoost-
# OOF-Vorhersagen aus train_data kombiniert.

oof_vorhersagen_ensemble_basis <- oof_vorhersagen_random_forest %>%
  select(
    .row,
    is_fraud,
    .pred_yes_rf = .pred_yes
  ) %>%
  inner_join(
    oof_vorhersagen_xgboost %>%
      select(
        .row,
        is_fraud,
        .pred_yes_xgb = .pred_yes
      ),
    by = c(".row", "is_fraud")
  )

oof_vorhersagen_ensemble <- oof_vorhersagen_ensemble_basis %>%
  tidyr::expand_grid(
    gewicht_xgb = c(0.45, 0.5, 0.55, 0.6, 0.65, 0.7)
  ) %>%
  mutate(
    .pred_yes = gewicht_xgb * .pred_yes_xgb +
      (1 - gewicht_xgb) * .pred_yes_rf,
    .pred_no = 1 - .pred_yes,
    modell = ensemble_modellname(gewicht_xgb)
  ) %>%
  select(
    .row,
    .pred_no,
    .pred_yes,
    is_fraud,
    modell,
    gewicht_xgb
  )


# ------------------------------------------------------------
# 4.3 OOF-Vorhersagen der Modellkandidaten zusammenführen
# ------------------------------------------------------------

oof_vorhersagen_alle_modelle <- bind_rows(
  oof_vorhersagen_log_reg,
  oof_vorhersagen_entscheidungsbaum,
  oof_vorhersagen_random_forest,
  oof_vorhersagen_xgboost,
  oof_vorhersagen_catboost,
  oof_vorhersagen_ensemble
)

glimpse(oof_vorhersagen_alle_modelle)

oof_vorhersagen_alle_modelle %>%
  count(modell)

head(oof_vorhersagen_alle_modelle)


# ------------------------------------------------------------
# 4.4 ROC-AUC der Modelle auf OOF-Predictions berechnen
# ------------------------------------------------------------

# Diese AUC-Werte stammen aus der Cross Validation auf train_data.
# Sie dürfen deshalb für die Modellwahl verwendet werden.

auc_cv_modelle <- oof_vorhersagen_alle_modelle %>%
  group_by(modell) %>%
  roc_auc(
    truth = is_fraud,
    .pred_yes,
    event_level = "first"
  ) %>%
  arrange(desc(.estimate))

auc_cv_modelle

# Ergebnis:
# Auf Basis der Out-of-Fold-Vorhersagen erreicht CatBoost mit einer
# ROC-AUC von 0.990 den höchsten Wert. Der Random Forest folgt mit
# 0.988 knapp dahinter. Die manuellen XGBoost/Random-Forest-Ensembles
# liegen mit etwa 0.986 bis 0.987 ebenfalls auf hohem Niveau, erreichen
# CatBoost jedoch nicht. XGBoost, Entscheidungsbaum und logistische
# Regression schneiden schwächer ab.
#
# Diese Werte stammen ausschließlich aus der zeitbasierten Cross
# Validation innerhalb von train_data und dürfen deshalb für die
# Modellwahl genutzt werden.


# ------------------------------------------------------------
# 4.5 ROC-Kurven auf OOF-Predictions darstellen
# ------------------------------------------------------------

roc_kurven_cv_modelle <- oof_vorhersagen_alle_modelle %>%
  group_by(modell) %>%
  roc_curve(
    truth = is_fraud,
    .pred_yes,
    event_level = "first"
  )

roc_kurven_cv_modelle

plot_roc_oof <- ggplot(
  roc_kurven_cv_modelle,
  aes(
    x = 1 - specificity,
    y = sensitivity,
    color = modell
  )
) +
  geom_path(linewidth = 1) +
  geom_abline(
    intercept = 0,
    slope = 1,
    linetype = "dashed"
  ) +
  coord_equal() +
  labs(
    title = "ROC-Kurven der Modelle auf OOF-Predictions",
    subtitle = "Zeitbasierte Cross Validation auf train_data",
    x = "False-Positive-Rate (1 - Spezifität)",
    y = "Sensitivität",
    color = "Modell"
  ) +
  theme_minimal()

plot_roc_oof

# ------------------------------------------------------------
# 4.6 Kosten-/Ertragsmatrix für die Modellbewertung definieren
# ------------------------------------------------------------

# Die finanziellen Auswirkungen pro Vorhersagefall werden gemäß den
# Annahmen der Fallstudie festgelegt.

ertrag_true_negative <- 0      # Kein Betrug korrekt als kein Betrug erkannt
ertrag_false_negative <- -100  # Betrug nicht erkannt
ertrag_false_positive <- -25   # Kein Betrug fälschlich als Betrug markiert
ertrag_true_positive <- 65     # Betrug korrekt als Betrug erkannt

kosten_ertragsmatrix <- tibble(
  vorhergesagte_klasse = c("Kein Betrug", "Kein Betrug", "Betrug", "Betrug"),
  tatsächliche_klasse  = c("Kein Betrug", "Betrug", "Kein Betrug", "Betrug"),
  klassifikation        = c("True Negative", "False Negative",
                            "False Positive", "True Positive"),
  ertrag_euro           = c(
    ertrag_true_negative,
    ertrag_false_negative,
    ertrag_false_positive,
    ertrag_true_positive
  )
)

kosten_ertragsmatrix


# ------------------------------------------------------------
# 4.7 Wirtschaftliche Bewertung beim Schwellenwert von 0,5
# ------------------------------------------------------------

# Der Standardschwellenwert wird ebenfalls nur auf OOF-Predictions
# bewertet, damit die Testdaten unberührt bleiben.

schwellenwert_standard <- 0.5

cv_bewertung_schwellenwert_050 <- oof_vorhersagen_alle_modelle %>%
  mutate(
    schwellenwert = schwellenwert_standard,
    
    vorhergesagte_klasse = if_else(
      .pred_yes >= schwellenwert,
      "yes",
      "no"
    ),
    
    klassifikation = case_when(
      vorhergesagte_klasse == "no"  & is_fraud == "no"  ~ "True Negative",
      vorhergesagte_klasse == "no"  & is_fraud == "yes" ~ "False Negative",
      vorhergesagte_klasse == "yes" & is_fraud == "no"  ~ "False Positive",
      vorhergesagte_klasse == "yes" & is_fraud == "yes" ~ "True Positive"
    ),
    
    ertrag_euro = case_when(
      klassifikation == "True Negative"  ~ ertrag_true_negative,
      klassifikation == "False Negative" ~ ertrag_false_negative,
      klassifikation == "False Positive" ~ ertrag_false_positive,
      klassifikation == "True Positive"  ~ ertrag_true_positive
    )
  )

wirtschaftliche_ergebnisse_050 <- cv_bewertung_schwellenwert_050 %>%
  group_by(modell, schwellenwert) %>%
  summarise(
    true_negative = sum(klassifikation == "True Negative"),
    false_negative = sum(klassifikation == "False Negative"),
    false_positive = sum(klassifikation == "False Positive"),
    true_positive = sum(klassifikation == "True Positive"),
    gesamtertrag_euro = sum(ertrag_euro),
    .groups = "drop"
  ) %>%
  arrange(desc(gesamtertrag_euro))

wirtschaftliche_ergebnisse_050


# ------------------------------------------------------------
# 4.8 Wirtschaftlich optimalen Schwellenwert je Modell bestimmen
# ------------------------------------------------------------

# Die Schwellenwerte werden aus den OOF-ROC-Kurven abgeleitet.
# Damit wird der Threshold auf train_data bestimmt und nicht auf den
# späteren Testdaten optimiert.

oof_klassenumfang <- oof_vorhersagen_alle_modelle %>%
  group_by(modell) %>%
  summarise(
    anzahl_betrug = sum(is_fraud == "yes"),
    anzahl_kein_betrug = sum(is_fraud == "no"),
    .groups = "drop"
  )

wirtschaftliche_ergebnisse_alle_schwellenwerte <- roc_kurven_cv_modelle %>%
  left_join(
    oof_klassenumfang,
    by = "modell"
  ) %>%
  mutate(
    schwellenwert = .threshold,
    
    true_positive = round(sensitivity * anzahl_betrug),
    false_negative = anzahl_betrug - true_positive,
    
    true_negative = round(specificity * anzahl_kein_betrug),
    false_positive = anzahl_kein_betrug - true_negative,
    
    gesamtertrag_euro =
      true_negative  * ertrag_true_negative
    + false_negative * ertrag_false_negative
    + false_positive * ertrag_false_positive
    + true_positive  * ertrag_true_positive
  ) %>%
  select(
    modell,
    schwellenwert,
    true_negative,
    false_negative,
    false_positive,
    true_positive,
    gesamtertrag_euro
  )

beste_schwellenwerte_modelle <- wirtschaftliche_ergebnisse_alle_schwellenwerte %>%
  group_by(modell) %>%
  slice_max(
    order_by = gesamtertrag_euro,
    n = 1,
    with_ties = FALSE
  ) %>%
  ungroup() %>%
  arrange(desc(gesamtertrag_euro))

beste_schwellenwerte_modelle

# Ergebnis:
# Die wirtschaftliche Bewertung bestätigt CatBoost als stärksten
# Kandidaten. Bei einem OOF-optimierten Schwellenwert von rund 0.1138
# erzielt CatBoost einen Gesamtertrag von 4.870 EUR.
#
# Dabei werden 143 Betrugsfälle korrekt erkannt, 34 Betrugsfälle werden
# nicht erkannt und 41 reguläre Transaktionen werden fälschlicherweise
# als Betrug markiert. Der Random Forest erreicht mit 4.565 EUR den
# zweithöchsten CV-Ertrag. Die manuellen Ensembles bleiben darunter.
#
# Der Schwellenwert wird bewusst auf OOF-Predictions aus train_data
# bestimmt. Der Testdatensatz wird hierfür nicht verwendet.


# ------------------------------------------------------------
# 4.9 Ensemble-Gewicht anhand der OOF-Ergebnisse festlegen
# ------------------------------------------------------------

ensemble_ergebnisse_cv <- beste_schwellenwerte_modelle %>%
  filter(
    str_detect(modell, "^Ensemble XGB")
  ) %>%
  mutate(
    gewicht_xgb = as.numeric(
      str_match(modell, "^Ensemble XGB ([0-9.]+) RF")[, 2]
    ),
    gewicht_rf = 1 - gewicht_xgb
  ) %>%
  left_join(
    auc_cv_modelle %>%
      select(
        modell,
        auc_cv = .estimate
      ),
    by = "modell"
  ) %>%
  arrange(desc(gesamtertrag_euro), desc(auc_cv))

ensemble_ergebnisse_cv

bestes_ensemble_gewicht_xgb <- ensemble_ergebnisse_cv %>%
  slice(1) %>%
  pull(gewicht_xgb)

bestes_ensemble_gewicht_xgb

# Ergebnis:
# Innerhalb der manuellen XGBoost/Random-Forest-Ensembles erzielt die
# Gewichtung 0.45 XGBoost und 0.55 Random Forest den höchsten
# OOF-Ertrag. Dieses Ensemble bleibt jedoch unter CatBoost.
#
# Das Ensemble-Gewicht ist deshalb nur relevant, falls ein Ensemble in
# der OOF-Auswahl tatsächlich das finale Modell wäre.


# ------------------------------------------------------------
# 4.10 Gesamtertrag in Abhängigkeit vom Schwellenwert darstellen
# ------------------------------------------------------------

wirtschaftliche_ergebnisse_plot <- wirtschaftliche_ergebnisse_alle_schwellenwerte %>%
  filter(
    is.finite(schwellenwert)
  )

plot_ertrag_schwellenwert <- ggplot(
  wirtschaftliche_ergebnisse_plot,
  aes(
    x = schwellenwert,
    y = gesamtertrag_euro,
    color = modell
  )
) +
  geom_line(linewidth = 1) +
  geom_hline(
    yintercept = 0,
    linetype = "dashed"
  ) +
  geom_point(
    data = beste_schwellenwerte_modelle,
    aes(
      x = schwellenwert,
      y = gesamtertrag_euro,
      color = modell
    ),
    size = 3
  ) +
  coord_cartesian(
    xlim = c(0, 0.5)
  ) +
  labs(
    title = "CV-Gesamtertrag der Modelle in Abhängigkeit vom Schwellenwert",
    subtitle = "Schwellenwerte aus OOF-Predictions der zeitbasierten Cross Validation",
    x = "Schwellenwert für die Klassifikation als Betrug",
    y = "Gesamtertrag in EUR",
    color = "Modell"
  ) +
  theme_minimal()

plot_ertrag_schwellenwert

# ------------------------------------------------------------
# 4.11 Abschließende CV-Vergleichstabelle der Modelle erstellen
# ------------------------------------------------------------

# Die finale Auswahl basiert auf CV-Ertrag und CV-AUC.
# Testdaten werden in dieser Tabelle bewusst nicht verwendet.

abschlussvergleich_modelle <- beste_schwellenwerte_modelle %>%
  left_join(
    auc_cv_modelle %>%
      select(
        modell,
        auc_cv = .estimate
      ),
    by = "modell"
  ) %>%
  mutate(
    sensitivität_optimal = true_positive /
      (true_positive + false_negative),
    
    spezifität_optimal = true_negative /
      (true_negative + false_positive),
    
    schwellenwert = round(schwellenwert, 4),
    auc_cv = round(auc_cv, 3),
    sensitivität_optimal = round(sensitivität_optimal, 3),
    spezifität_optimal = round(spezifität_optimal, 3),
    gesamtertrag_cv_euro = gesamtertrag_euro
  ) %>%
  select(
    modell,
    auc_cv,
    schwellenwert,
    true_positive,
    false_negative,
    false_positive,
    true_negative,
    sensitivität_optimal,
    spezifität_optimal,
    gesamtertrag_cv_euro
  ) %>%
  arrange(desc(gesamtertrag_cv_euro), desc(auc_cv))

abschlussvergleich_modelle

# Ergebnis:
# Die abschließende CV-Vergleichstabelle fasst statistische und
# wirtschaftliche Kriterien zusammen. CatBoost steht an erster Stelle:
# ROC-AUC 0.990, Schwellenwert 0.1138, Sensitivität 0.808,
# Spezifität 0.999 und CV-Gesamtertrag 4.870 EUR.
#
# Die finale Auswahl basiert damit auf der Kombination aus hoher
# Trennschärfe und bestem wirtschaftlichem Ergebnis innerhalb der
# Cross-Validation. Testdaten fließen in diese Tabelle nicht ein.


# ------------------------------------------------------------
# 4.12 Finales Modell und finalen Schwellenwert festlegen
# ------------------------------------------------------------

# Das finale Modell wird ausschließlich anhand der Cross-Validation-
# Ergebnisse aus train_data gewählt. Der Testdatensatz bleibt bis zur
# folgenden Abschlussbewertung unangetastet.

finales_modell <- abschlussvergleich_modelle %>%
  slice(1) %>%
  pull(modell)

finaler_schwellenwert <- beste_schwellenwerte_modelle %>%
  filter(modell == finales_modell) %>%
  pull(schwellenwert)

finales_ensemble_gewicht_xgb <- if (str_detect(finales_modell, "^Ensemble XGB")) {
  ensemble_ergebnisse_cv %>%
    filter(modell == finales_modell) %>%
    pull(gewicht_xgb)
} else {
  NA_real_
}

# Wenn CatBoost oder ein anderes Einzelmodell gewinnt, gibt es kein
# relevantes Ensemble-Gewicht.

finales_modell
finaler_schwellenwert
finales_ensemble_gewicht_xgb

# Ergebnis:
# Als finales Modell wird CatBoost ausgewählt. Der finale Schwellenwert
# beträgt 0.1138206. Da CatBoost ein Einzelmodell ist, gibt es kein
# relevantes Ensemble-Gewicht; finales_ensemble_gewicht_xgb ist daher NA.
#
# Diese Entscheidung ist vollständig durch die OOF-/CV-Ergebnisse aus
# train_data begründet. Die Testdaten bleiben bis zur folgenden
# Holdout-Evaluation unberührt.


# ------------------------------------------------------------
# 4.13 Finale Holdout-Evaluation auf test_data berichten
# ------------------------------------------------------------

# Erst nach abgeschlossener Modell-, Gewichts- und Schwellenwertwahl
# werden die Testdaten einmalig zur unabhängigen Bewertung genutzt.
# Die Testmetriken dienen nur der Berichterstattung und fließen nicht
# mehr in die Auswahl zurück.

test_vorhersagen_log_reg <- predict(
  log_reg_fit,
  new_data = test_data,
  type = "prob"
) %>%
  bind_cols(
    test_data %>%
      select(is_fraud)
  ) %>%
  mutate(
    modell = "Logistische Regression"
  )

test_vorhersagen_entscheidungsbaum <- predict(
  entscheidungsbaum_fit,
  new_data = test_data,
  type = "prob"
) %>%
  bind_cols(
    test_data %>%
      select(is_fraud)
  ) %>%
  mutate(
    modell = "Entscheidungsbaum"
  )

test_vorhersagen_random_forest <- predict(
  final_rf_fit,
  new_data = test_data,
  type = "prob"
) %>%
  bind_cols(
    test_data %>%
      select(is_fraud)
  ) %>%
  mutate(
    modell = "Random Forest"
  )

test_vorhersagen_xgboost <- predict(
  xgb_fit,
  new_data = test_data,
  type = "prob"
) %>%
  bind_cols(
    test_data %>%
      select(is_fraud)
  ) %>%
  mutate(
    modell = "XGBoost"
  )

test_vorhersagen_catboost <- tibble()

if (catboost_verfuegbar && !is.null(catboost_fit)) {
  test_vorhersagen_catboost <- catboost_predict_native(
    modell = catboost_fit,
    daten = test_data
  ) %>%
    bind_cols(
      test_data %>%
        select(is_fraud)
    ) %>%
    mutate(
      modell = "CatBoost"
    )
}

test_vorhersagen_ensemble <- tibble()

if (str_detect(finales_modell, "^Ensemble XGB")) {
  
  test_vorhersagen_ensemble_basis <- test_vorhersagen_random_forest %>%
    mutate(
      zeile = row_number()
    ) %>%
    select(
      zeile,
      is_fraud,
      .pred_yes_rf = .pred_yes
    ) %>%
    bind_cols(
      test_vorhersagen_xgboost %>%
        select(
          .pred_yes_xgb = .pred_yes
        )
    )
  
  test_vorhersagen_ensemble <- test_vorhersagen_ensemble_basis %>%
    mutate(
      gewicht_xgb = finales_ensemble_gewicht_xgb,
      .pred_yes = gewicht_xgb * .pred_yes_xgb +
        (1 - gewicht_xgb) * .pred_yes_rf,
      .pred_no = 1 - .pred_yes,
      modell = ensemble_modellname(gewicht_xgb)
    ) %>%
    select(
      .pred_no,
      .pred_yes,
      is_fraud,
      modell
    )
}

test_vorhersagen_alle_modelle <- bind_rows(
  test_vorhersagen_log_reg,
  test_vorhersagen_entscheidungsbaum,
  test_vorhersagen_random_forest,
  test_vorhersagen_xgboost,
  test_vorhersagen_catboost,
  test_vorhersagen_ensemble
)

auc_test_modelle <- test_vorhersagen_alle_modelle %>%
  group_by(modell) %>%
  roc_auc(
    truth = is_fraud,
    .pred_yes,
    event_level = "first"
  ) %>%
  arrange(desc(.estimate))

auc_test_modelle

roc_kurven_test_modelle <- test_vorhersagen_alle_modelle %>%
  group_by(modell) %>%
  roc_curve(
    truth = is_fraud,
    .pred_yes,
    event_level = "first"
  )

ggplot(
  roc_kurven_test_modelle,
  aes(
    x = 1 - specificity,
    y = sensitivity,
    color = modell
  )
) +
  geom_path(linewidth = 1) +
  geom_abline(
    intercept = 0,
    slope = 1,
    linetype = "dashed"
  ) +
  coord_equal() +
  labs(
    title = "Holdout-ROC-Kurven auf test_data",
    subtitle = "Nur finale Berichterstattung, keine Modellwahl",
    x = "False-Positive-Rate (1 - Spezifität)",
    y = "Sensitivität",
    color = "Modell"
  ) +
  theme_minimal()

test_bewertung_finales_modell <- test_vorhersagen_alle_modelle %>%
  filter(modell == finales_modell) %>%
  mutate(
    schwellenwert = finaler_schwellenwert,
    
    vorhergesagte_klasse = if_else(
      .pred_yes >= schwellenwert,
      "yes",
      "no"
    ),
    
    klassifikation = case_when(
      vorhergesagte_klasse == "no"  & is_fraud == "no"  ~ "True Negative",
      vorhergesagte_klasse == "no"  & is_fraud == "yes" ~ "False Negative",
      vorhergesagte_klasse == "yes" & is_fraud == "no"  ~ "False Positive",
      vorhergesagte_klasse == "yes" & is_fraud == "yes" ~ "True Positive"
    ),
    
    ertrag_euro = case_when(
      klassifikation == "True Negative"  ~ ertrag_true_negative,
      klassifikation == "False Negative" ~ ertrag_false_negative,
      klassifikation == "False Positive" ~ ertrag_false_positive,
      klassifikation == "True Positive"  ~ ertrag_true_positive
    )
  )

testvergleich_finales_modell <- test_bewertung_finales_modell %>%
  group_by(modell, schwellenwert) %>%
  summarise(
    true_negative_test = sum(klassifikation == "True Negative"),
    false_negative_test = sum(klassifikation == "False Negative"),
    false_positive_test = sum(klassifikation == "False Positive"),
    true_positive_test = sum(klassifikation == "True Positive"),
    gesamtertrag_test_euro = sum(ertrag_euro),
    .groups = "drop"
  ) %>%
  left_join(
    auc_test_modelle %>%
      select(
        modell,
        auc_test = .estimate
      ),
    by = "modell"
  ) %>%
  mutate(
    auc_test = round(auc_test, 3),
    schwellenwert = round(schwellenwert, 4),
    sensitivität_test = round(
      true_positive_test /
        (true_positive_test + false_negative_test),
      3
    ),
    spezifität_test = round(
      true_negative_test /
        (true_negative_test + false_positive_test),
      3
    )
  )

testvergleich_finales_modell

# Ergebnis:
# Die finale Holdout-Evaluation berichtet CatBoost auf dem zurückgehaltenen
# Testdatensatz mit dem zuvor festgelegten Schwellenwert von 0.1138.
# CatBoost erreicht auf test_data eine ROC-AUC von 0.993 und einen
# Gesamtertrag von 4.320 EUR.
#
# Auf dem Testdatensatz werden 98 Betrugsfälle korrekt erkannt, 16
# Betrugsfälle werden nicht erkannt und 18 reguläre Transaktionen werden
# fälschlicherweise als Betrug markiert. Daraus ergeben sich eine
# Sensitivität von 0.860 und eine Spezifität von 0.999.
#
# Diese Kennzahlen dienen ausschließlich der finalen Berichterstattung.
# Sie werden nicht mehr zur Modellwahl, Schwellenwertoptimierung oder
# Ensemble-Gewichtung verwendet.

saveRDS(final_rf_fit, "output/backup_final_rf_fit.rds")
saveRDS(final_rf_workflow, "output/backup_final_rf_workflow.rds")
saveRDS(best_rf, "output/backup_best_rf.rds")
saveRDS(rf_tune_result, "output/backup_rf_tune_result.rds")
saveRDS(
  list(
    finales_modell = finales_modell,
    finaler_schwellenwert = finaler_schwellenwert,
    finales_ensemble_gewicht_xgb = finales_ensemble_gewicht_xgb,
    abschlussvergleich_modelle = abschlussvergleich_modelle,
    testvergleich_finales_modell = testvergleich_finales_modell
  ),
  "output/backup_finale_auswahl_cv.rds"
)

# ============================================================
# 5: INTERPRETATION WICHTIGER TREIBER
# Feature Importance und Partial Dependence Plots
# ============================================================


# ------------------------------------------------------------
# 5.1 Feature Importance des finalen Modells berechnen
# ------------------------------------------------------------

# Die Interpretation soll sich auf das finale Modell beziehen.
# Im aktuellen Lauf ist das CatBoost. Deshalb wird die Feature Importance
# aus CatBoost berechnet und nicht mehr aus dem Random Forest.
#
# Falls CatBoost in einer anderen Umgebung nicht verfügbar wäre, fällt der
# Code auf den Random Forest zurück. Für den Bericht wird aber die
# Interpretation des tatsächlich final ausgewählten Modells verwendet.

modell_interpretation <- if (
  finales_modell == "CatBoost" &&
  catboost_verfuegbar &&
  !is.null(catboost_fit)
) {
  "CatBoost"
} else {
  "Random Forest"
}

feature_importance_catboost <- tibble()
feature_importance_rf <- tibble()

if (modell_interpretation == "CatBoost") {
  
  catboost_importance_daten <- train_data %>%
    select(-is_fraud)
  
  catboost_importance_pool <- catboost_pool(
    daten = catboost_importance_daten,
    label = as.integer(train_data$is_fraud == "yes")
  )
  
  catboost_importance_werte <- catboost.get_feature_importance(
    model = catboost_fit,
    pool = catboost_importance_pool,
    type = "FeatureImportance"
  )
  
  feature_importance_catboost <- tibble(
    variable = names(catboost_importance_daten)[
      seq_along(catboost_importance_werte)
    ],
    importance = as.numeric(catboost_importance_werte)
  ) %>%
    arrange(desc(importance))
  
  feature_importance_finales_modell <- feature_importance_catboost
  
} else {
  
  rf_engine_fit <- extract_fit_parsnip(final_rf_fit)$fit
  
  feature_importance_rf <- tibble(
    variable = names(rf_engine_fit$variable.importance),
    importance = as.numeric(rf_engine_fit$variable.importance)
  ) %>%
    arrange(desc(importance))
  
  feature_importance_finales_modell <- feature_importance_rf
}

feature_importance_finales_modell


# Die wichtigsten Variablen für eine übersichtliche Darstellung auswählen.
#
# Bei CatBoost werden die ursprünglichen Prädiktoren verwendet. Kategoriale
# Merkmale wie category, state und wochentag werden intern von CatBoost
# verarbeitet und nicht vorher in viele Dummy-Variablen aufgeteilt.
#
# Deshalb enthält die Feature Importance bei CatBoost hier 13 Variablen.
# Das bedeutet nicht, dass weniger Information genutzt wird. Die Information
# aus allen Kategorien steckt weiterhin in den ursprünglichen Variablen,
# wird aber gebündelt auf Variablenebene ausgewiesen.
#
# slice_head(n = 20) ist bewusst als Obergrenze formuliert:
# Wenn ein Modell mehr als 20 Feature-Spalten hat, werden nur die 20
# wichtigsten angezeigt. Wenn CatBoost nur 13 ursprüngliche Prädiktoren
# ausweist, werden entsprechend alle 13 angezeigt.

wichtigste_feature_importance <- feature_importance_finales_modell %>%
  slice_head(n = 20)

wichtigste_feature_importance


# ------------------------------------------------------------
# 5.2 Feature Importance visualisieren
# ------------------------------------------------------------

# Die wichtigsten Variablen werden als Balkendiagramm dargestellt.
# Dadurch wird sichtbar, welche Prädiktoren das finale Modell
# besonders stark für die Betrugserkennung nutzt.

plot_feature_importance_finales_modell <- ggplot(
  wichtigste_feature_importance,
  aes(
    x = importance,
    y = reorder(variable, importance)
  )
) +
  geom_col() +
  labs(
    title = paste0(
      "Feature Importance des finalen Modells (",
      modell_interpretation,
      ")"
    ),
    subtitle = "Die wichtigsten Prädiktoren des finalen Modells",
    x = "Wichtigkeit",
    y = "Variable"
  ) +
  theme_minimal()

plot_feature_importance_finales_modell

# Ergebnis:
# Die Feature Importance bezieht sich auf das finale Modell CatBoost.
# Damit wird nicht mehr ein nicht ausgewählter Vergleichskandidat
# interpretiert, sondern genau das Modell, das später auch für die
# Vorhersage genutzt wird.
#
# Die wichtigsten Treiber sind alter (15.0), stunde (13.9), category
# (13.3), amt (10.5), is_night (9.82) und log_amt (9.29).
# CatBoost nutzt damit vor allem Alter, Tageszeit, Transaktionskategorie
# und Betrag. Weitere relevante Informationen kommen aus Ortsgröße,
# Monat, Wochentag, Bundesstaat, Distanz und Wochenendkennzeichen.

# ------------------------------------------------------------
# 5.3 Wichtigste Variablen fachlich einordnen
# ------------------------------------------------------------

# Die Feature Importance zeigt, welche Variablen für das finale Modell
# besonders wichtig sind. Um die Ergebnisse fachlich besser interpretieren
# zu können, werden die wichtigsten Variablen zusätzlich kurz eingeordnet.
#
# Diese Einordnung ersetzt nicht die PDPs. Sie dient nur dazu, die
# wichtigsten Modelltreiber inhaltlich verständlicher zu machen.

feature_interpretation <- wichtigste_feature_importance %>%
  mutate(
    bedeutung = case_when(
      variable == "log_amt" ~
        "Logarithmierter Transaktionsbetrag. Die Betragshöhe ist ein wichtiger Hinweis zur Unterscheidung zwischen Betrug und Kein-Betrug.",
      
      variable == "amt" ~
        "Ursprünglicher Transaktionsbetrag. Die Betragshöhe kann stark mit auffälligen oder untypischen Transaktionsmustern zusammenhängen.",
      
      variable == "category" ~
        "Transaktionskategorie. Bestimmte Händler- bzw. Ausgabenkategorien können mit unterschiedlichen Betrugsrisiken verbunden sein.",
      
      variable == "category_grocery_pos" ~
        "Transaktionen in der Kategorie grocery_pos. Diese Kategorie hilft dem Modell stark bei der Unterscheidung zwischen Betrug und Nicht-Betrug.",
      
      variable == "stunde" ~
        "Stunde der Transaktion. Der Zeitpunkt innerhalb des Tages kann für unterschiedliche Betrugsrisiken relevant sein.",
      
      variable == "is_night" ~
        "Kennzeichen für Nachttransaktionen. Nachttransaktionen weisen ein anderes Risikoprofil auf als Transaktionen am Tag.",
      
      variable == "is_night_yes" ~
        "Transaktion fand in den Nachtstunden statt. Nachttransaktionen weisen ein anderes Risikoprofil auf als Transaktionen am Tag.",
      
      variable == "category_gas_transport" ~
        "Transaktionen in der Kategorie gas_transport. Diese Kategorie liefert dem Modell zusätzliche Hinweise für die Betrugserkennung.",
      
      variable == "dist_km" ~
        "Distanz zwischen Karteninhaber und Händler. Größere Entfernungen können auf ungewöhnliche Transaktionsmuster hinweisen.",
      
      variable == "log_dist_km" ~
        "Logarithmierte Distanz zwischen Karteninhaber und Händler. Größere Entfernungen können auf ungewöhnliche Transaktionsmuster hinweisen.",
      
      variable == "city_pop" ~
        "Einwohnerzahl des Wohnortes. Die Ortsgröße kann mit unterschiedlichen Transaktionsmustern zusammenhängen.",
      
      variable == "log_city_pop" ~
        "Logarithmierte Einwohnerzahl des Wohnortes. Die Ortsgröße kann mit unterschiedlichen Transaktionsmustern zusammenhängen.",
      
      variable == "alter" ~
        "Alter der Karteninhaberin bzw. des Karteninhabers. Das Modell nutzt Altersunterschiede als zusätzlichen Hinweis zur Risikoeinschätzung.",
      
      variable == "monat" ~
        "Monat der Transaktion. Saisonale Muster können zusätzliche Hinweise für das Betrugsrisiko liefern.",
      
      variable == "wochentag" ~
        "Wochentag der Transaktion. Unterschiedliche Wochentage können mit unterschiedlichen Einkaufs- und Betrugsmustern verbunden sein.",
      
      variable == "is_weekend" ~
        "Kennzeichen für Wochenendtransaktionen. Das Modell nutzt diese Information ergänzend zu feineren Zeitmerkmalen wie Stunde und Wochentag.",
      
      variable == "state" ~
        "Bundesstaat. Regionale Muster können dem Modell zusätzliche Informationen liefern.",
      
      str_detect(variable, "^category_") ~
        "Dummy-Variable einer Transaktionskategorie. Bestimmte Kategorien können mit unterschiedlichen Betrugsrisiken verbunden sein.",
      
      str_detect(variable, "^state_") ~
        "Dummy-Variable eines Bundesstaates. Regionale Muster können dem Modell zusätzliche Informationen liefern.",
      
      TRUE ~
        "Weitere vom Modell genutzte Variable."
    )
  )

feature_interpretation

# ------------------------------------------------------------
# 5.4 Funktion zur Berechnung von Partial Dependence vorbereiten
# ------------------------------------------------------------

# Partial Dependence Plots zeigen, wie sich die durchschnittlich
# vorhergesagte Betrugswahrscheinlichkeit verändert, wenn eine Variable
# systematisch variiert wird und alle anderen Variablen unverändert bleiben.
#
# Als Referenzdaten werden die Trainingsdaten verwendet. Die Testdaten
# bleiben dadurch weiterhin ausschließlich der finalen Modellbewertung vorbehalten.

modell_pdp <- if (modell_interpretation == "CatBoost") {
  catboost_fit
} else {
  final_rf_fit
}

modelltyp_pdp <- if (modell_interpretation == "CatBoost") {
  "catboost"
} else {
  "tidymodels"
}

berechne_pdp <- function(
    modell,
    daten,
    variable,
    werte,
    modelltyp = "tidymodels"
) {
  
  map_dfr(
    werte,
    function(wert) {
      
      daten_neu <- daten
      
      daten_neu[[variable]] <- wert
      
      vorhersagen <- if (modelltyp == "catboost") {
        catboost_predict_native(
          modell = modell,
          daten = daten_neu
        )
      } else {
        predict(
          modell,
          new_data = daten_neu,
          type = "prob"
        )
      }
      
      tibble(
        variable = variable,
        wert = wert,
        durchschnittliche_betrugswahrscheinlichkeit = mean(
          vorhersagen$.pred_yes
        )
      )
    }
  )
}

# ------------------------------------------------------------
# 5.5 Partial Dependence Plot für den Transaktionsbetrag erstellen
# ------------------------------------------------------------

# amt und log_amt gehören in der Feature Importance zu den wichtigsten
# Variablen. Deshalb wird untersucht, wie sich der Transaktionsbetrag auf
# die durchschnittlich vorhergesagte Betrugswahrscheinlichkeit auswirkt.
#
# Da log_amt eine logarithmierte Variable ist, wird sie für die Grafik
# zusätzlich wieder in den ursprünglichen Euro-Betrag zurückgerechnet.

werte_log_amt <- seq(
  from = quantile(train_data$log_amt, 0.01, na.rm = TRUE),
  to = quantile(train_data$log_amt, 0.99, na.rm = TRUE),
  length.out = 50
)


pdp_log_amt <- berechne_pdp(
  modell = modell_pdp,
  daten = train_data,
  variable = "log_amt",
  werte = werte_log_amt,
  modelltyp = modelltyp_pdp
) %>%
  mutate(
    transaktionsbetrag_euro = expm1(wert)
  )

pdp_log_amt


plot_pdp_log_amt <- ggplot(
  pdp_log_amt,
  aes(
    x = transaktionsbetrag_euro,
    y = durchschnittliche_betrugswahrscheinlichkeit
  )
) +
  geom_line(linewidth = 1) +
  scale_x_log10() +
  labs(
    title = "Partial Dependence Plot für den Transaktionsbetrag",
    subtitle = "Einfluss des Transaktionsbetrags auf die vorhergesagte Betrugswahrscheinlichkeit",
    x = "Transaktionsbetrag in EUR (logarithmische Skala)",
    y = "Durchschnittlich vorhergesagte Betrugswahrscheinlichkeit"
  ) +
  theme_minimal()

plot_pdp_log_amt

# Ergebnis:
# Der Partial Dependence Plot zeigt, dass der Einfluss des
# Transaktionsbetrags auf die vorhergesagte Betrugswahrscheinlichkeit
# nicht linear verläuft.
#
# Bei kleinen und mittleren Beträgen bleibt die durchschnittlich
# vorhergesagte Betrugswahrscheinlichkeit zunächst niedrig. Im mittleren
# Betragsbereich sinkt sie zwischenzeitlich weiter ab.
#
# Bei sehr hohen Transaktionsbeträgen steigt die vorhergesagte
# Betrugswahrscheinlichkeit dagegen stark an. Sehr hohe Beträge wirken
# damit im finalen Modell als deutliches Warnsignal für potenziellen Betrug.
# Der Plot zeigt zugleich, dass der Betrag nicht isoliert monoton wirkt,
# sondern dass das Modell komplexe und nichtlineare Zusammenhänge zwischen
# Betrag und Betrugsrisiko gelernt hat.

# ------------------------------------------------------------
# 5.6 Partial Dependence Plot für die Distanz erstellen
# ------------------------------------------------------------

# log_dist_km gehört ebenfalls zu den wichtigen numerischen Variablen des
# finalen Modells.
# Deshalb wird nun untersucht, wie sich die Distanz zwischen
# Karteninhaber und Händler auf die durchschnittlich vorhergesagte
# Betrugswahrscheinlichkeit auswirkt.
#
# Da log_dist_km logarithmiert wurde, wird die Distanz für die
# grafische Darstellung zusätzlich wieder in Kilometer zurückgerechnet.

werte_log_dist_km <- seq(
  from = quantile(train_data$log_dist_km, 0.01, na.rm = TRUE),
  to = quantile(train_data$log_dist_km, 0.99, na.rm = TRUE),
  length.out = 50
)

pdp_log_dist_km <- berechne_pdp(
  modell = modell_pdp,
  daten = train_data,
  variable = "log_dist_km",
  werte = werte_log_dist_km,
  modelltyp = modelltyp_pdp
) %>%
  mutate(
    distanz_km = expm1(wert)
  )

pdp_log_dist_km


plot_pdp_log_dist_km <- ggplot(
  pdp_log_dist_km,
  aes(
    x = distanz_km,
    y = durchschnittliche_betrugswahrscheinlichkeit
  )
) +
  geom_line(linewidth = 1) +
  scale_x_log10() +
  labs(
    title = "Partial Dependence Plot für die Distanz",
    subtitle = "Einfluss der Distanz zwischen Karteninhaber und Händler auf die vorhergesagte Betrugswahrscheinlichkeit",
    x = "Distanz in km (logarithmische Skala)",
    y = "Durchschnittlich vorhergesagte Betrugswahrscheinlichkeit"
  ) +
  theme_minimal()

plot_pdp_log_dist_km

# Ergebnis:
# Der Partial Dependence Plot für log_dist_km zeigt, dass die Distanz
# zwischen Karteninhaber und Händler im Durchschnitt nur einen eher
# geringen isolierten Einfluss auf die vorhergesagte
# Betrugswahrscheinlichkeit hat.
#
# Die vorhergesagte Betrugswahrscheinlichkeit bewegt sich über den
# dargestellten Distanzbereich nur in einem engen Bereich von ungefähr
# 0,51 % bis 0,55 %. Damit ist der isolierte Effekt deutlich schwächer
# als beim Transaktionsbetrag.
#
# Auffällig ist, dass die Betrugswahrscheinlichkeit mit zunehmender
# Distanz zunächst leicht ansteigt. Bei sehr großen Distanzen fällt sie
# am rechten Rand wieder ab. Dieser Randbereich sollte vorsichtig
# interpretiert werden, weil dort meist weniger Beobachtungen liegen.
#
# Insgesamt sollte die Distanz jedoch nicht isoliert überinterpretiert
# werden. Sie ist ein unterstützender Treiber, wirkt aber im Vergleich
# zum Transaktionsbetrag deutlich schwächer.

# ------------------------------------------------------------
# 5.7 Partial Dependence Plot für das Alter erstellen
# ------------------------------------------------------------

# alter gehört ebenfalls zu den wichtigsten numerischen Variablen
# des finalen Modells.
# Deshalb wird untersucht, wie sich das Alter der Karteninhaberin
# bzw. des Karteninhabers auf die durchschnittlich vorhergesagte
# Betrugswahrscheinlichkeit auswirkt.
#
# Um extreme Randbereiche zu vermeiden, wird der Wertebereich zwischen
# dem 1 %- und dem 99 %-Quantil der Trainingsdaten betrachtet.

werte_alter <- seq(
  from = quantile(train_data$alter, 0.01, na.rm = TRUE),
  to = quantile(train_data$alter, 0.99, na.rm = TRUE),
  length.out = 50
)

pdp_alter <- berechne_pdp(
  modell = modell_pdp,
  daten = train_data,
  variable = "alter",
  werte = werte_alter,
  modelltyp = modelltyp_pdp
)

pdp_alter


plot_pdp_alter <- ggplot(
  pdp_alter,
  aes(
    x = wert,
    y = durchschnittliche_betrugswahrscheinlichkeit
  )
) +
  geom_line(linewidth = 1) +
  labs(
    title = "Partial Dependence Plot für das Alter",
    subtitle = "Einfluss des Alters auf die vorhergesagte Betrugswahrscheinlichkeit",
    x = "Alter",
    y = "Durchschnittlich vorhergesagte Betrugswahrscheinlichkeit"
  ) +
  theme_minimal()

plot_pdp_alter

# Ergebnis:
# Der Partial Dependence Plot für alter zeigt einen deutlich nichtlinearen
# Zusammenhang zwischen dem Alter und der durchschnittlich vorhergesagten
# Betrugswahrscheinlichkeit.
#
# Bei jungen Karteninhaberinnen und Karteninhabern liegt die vorhergesagte
# Betrugswahrscheinlichkeit zunächst auf mittlerem Niveau. Im Bereich um
# etwa 30 Jahre ist sie am niedrigsten.
#
# Ab etwa 45 bis 50 Jahren steigt die vorhergesagte Betrugswahrscheinlichkeit
# deutlich an. Bei höheren Alterswerten bleibt sie auf erhöhtem Niveau und
# geht am rechten Rand leicht zurück.
#
# Das Modell interpretiert das Alter damit nicht linear. Der Effekt sollte
# jedoch nicht isoliert interpretiert werden, sondern im Zusammenspiel mit
# weiteren Merkmalen wie Betrag, Transaktionskategorie, Nachtstunden und
# Distanz.

# ------------------------------------------------------------
# 5.8 Zusammenfassung der wichtigsten Treiber
# ------------------------------------------------------------

# In diesem Abschnitt wurden die wichtigsten Einflussgrößen des finalen Modells
# mithilfe der Feature Importance und ausgewählter Partial Dependence Plots
# interpretiert.
#
# Die Feature Importance zeigt, dass CatBoost vor allem alter, stunde,
# category, amt, is_night und log_amt nutzt. Fachlich stehen damit Alter,
# Tageszeit, Transaktionskategorie und Betrag im Fokus. Ergänzend fließen
# Ortsgröße, Monat, Wochentag, Bundesstaat, Distanz und Wochenendkennzeichen
# in die Vorhersage ein.
#
# Die fachliche Einordnung der wichtigsten Variablen zeigt, dass das
# Modell vor allem Informationen zu Betragshöhe, Transaktionsart,
# Tageszeit, räumlicher Distanz und demografischem Kontext nutzt.
#
# Die Partial Dependence Plots zeigen ergänzend, wie ausgewählte wichtige
# numerische Variablen auf die durchschnittlich vorhergesagte
# Betrugswahrscheinlichkeit wirken:
#
# - Beim Transaktionsbetrag zeigt sich ein nichtlinearer Zusammenhang.
#   Besonders hohe Beträge erhöhen die vorhergesagte
#   Betrugswahrscheinlichkeit deutlich.
#
# - Bei der Distanz zwischen Karteninhaber und Händler zeigt sich nur ein
#   vergleichsweise kleiner isolierter Effekt. Sehr große Distanzen können
#   jedoch ein zusätzliches Risikosignal darstellen.
#
# - Beim Alter zeigt sich ein nichtlinearer Zusammenhang. Die vorhergesagte
#   Betrugswahrscheinlichkeit ist um etwa 30 Jahre am niedrigsten und steigt
#   ab etwa 45 bis 50 Jahren deutlich an.
#
# Insgesamt deuten die Ergebnisse darauf hin, dass das finale Modell
# Betrugsrisiken vor allem anhand von Betragshöhe, Transaktionsart,
# Zeitmustern sowie ergänzend anhand räumlicher und demografischer Merkmale
# erkennt. Da es sich um ein komplexes Machine-Learning-Modell handelt,
# sollten die einzelnen Treiber jedoch nicht als kausale Effekte
# interpretiert werden. Die Interpretation beschreibt vielmehr, welche Muster
# das Modell für seine Vorhersagen nutzt.

# ============================================================
# 6: DARSTELLUNG DER ERGEBNISSE
# Aussagekräftige Tabellen und Abbildungen mit präziser Interpretation
# ============================================================


# ------------------------------------------------------------
# 6.1 Zentrale Ergebnistabelle: Modellvergleich
# ------------------------------------------------------------

# Für den Bericht wird die finale Modellauswahl übersichtlich dargestellt.
# Die Tabelle enthält ausschließlich CV-basierte Kennzahlen aus train_data:
# CV-AUC, wirtschaftlich optimalen Schwellenwert, Confusion-Matrix-Werte
# und den maximalen CV-Gesamtertrag.

tabelle_modellvergleich_bericht <- abschlussvergleich_modelle %>%
  mutate(
    auc_cv = round(auc_cv, 3),
    schwellenwert = round(schwellenwert, 4),
    sensitivität_optimal = round(sensitivität_optimal, 3),
    spezifität_optimal = round(spezifität_optimal, 3)
  ) %>%
  select(
    modell,
    auc_cv,
    schwellenwert,
    true_positive,
    false_negative,
    false_positive,
    true_negative,
    sensitivität_optimal,
    spezifität_optimal,
    gesamtertrag_cv_euro
  )

tabelle_modellvergleich_bericht

# Diese Tabelle ist die Grundlage der finalen Modell- und
# Schwellenwertentscheidung. Testdaten werden hierfür bewusst nicht genutzt.


# ------------------------------------------------------------
# 6.2 Zentrale Ergebnistabelle: finale Testevaluation
# ------------------------------------------------------------

# Die Holdout-Testdaten werden erst nach abgeschlossener Auswahl bewertet.
# Diese Tabelle berichtet die unabhängige Endkontrolle des bereits
# festgelegten finalen Modells mit dem bereits festgelegten Schwellenwert.

tabelle_testevaluation_bericht <- testvergleich_finales_modell

tabelle_testevaluation_bericht

# ------------------------------------------------------------
# 6.3 Zentrale Ergebnistabelle: wichtigste Modelltreiber
# ------------------------------------------------------------

# Für die Interpretation des finalen Modells werden dessen wichtigste
# Variablen übersichtlich zusammengefasst.

tabelle_feature_importance_bericht <- wichtigste_feature_importance %>%
  mutate(
    importance = round(importance, 3)
  )

tabelle_feature_importance_bericht

# Ergebnis:
# Die Tabelle zeigt die wichtigsten Treiber des finalen Modells. Im aktuellen
# Lauf ist dies CatBoost. Die höchste Wichtigkeit haben alter, stunde,
# category, amt, is_night und log_amt.
#
# Damit nutzt das Modell fachlich nachvollziehbare Informationen zur
# Betrugserkennung: Alter, Tageszeit, Transaktionsart, Betragshöhe,
# Ortsgröße, räumliche Entfernung und regionale Kontextinformationen.


# ------------------------------------------------------------
# 6.4 Zentrale Ergebnistabelle: fachliche Einordnung der Treiber
# ------------------------------------------------------------

# Die fachliche Einordnung der wichtigsten Modelltreiber wird hier
# nochmals als zentrale Ergebnistabelle ausgegeben.

feature_interpretation

# Ergebnis:
# Die fachliche Einordnung verdeutlicht, warum die wichtigsten Variablen
# plausibel zur Betrugserkennung beitragen können. Besonders relevant sind
# Alter, Tageszeit, Transaktionskategorie, Transaktionsbetrag,
# Nachttransaktionen und Orts- bzw. Distanzinformationen.
#
# Die Tabelle dient als Brücke zwischen der rein technischen Feature
# Importance und der fachlichen Interpretation im Bericht.


# ------------------------------------------------------------
# 6.5 Zentrale Abbildungen zur Datenlage anzeigen
# ------------------------------------------------------------

# Die folgenden Abbildungen zeigen zentrale Erkenntnisse aus der
# explorativen Datenanalyse. Sie sind für den Bericht besonders relevant,
# weil sie die Ausgangslage des Modellierungsproblems verständlich machen.

plot_zielvariable
plot_betrag_nach_betrug
plot_fraud_category

# Ergebnis:
# Die Klassenverteilung zeigt, dass Betrugsfälle im Datensatz sehr selten
# sind. Nur 565 von 100.000 Transaktionen sind Betrugsfälle.
#
# Die Abbildungen zu Transaktionsbetrag und Kategorie zeigen erste
# fachliche Unterschiede zwischen regulären und betrügerischen
# Transaktionen. Diese Muster erklären, warum Betrag und Kategorie auch
# im finalen Modell wichtige Treiber sind.


# ------------------------------------------------------------
# 6.6 Zentrale Abbildungen zur Modellinterpretation anzeigen
# ------------------------------------------------------------

# Die folgenden Abbildungen zeigen, welche Variablen das finale Modell nutzt
# und wie ausgewählte numerische Treiber auf die durchschnittlich vorhergesagte
# Betrugswahrscheinlichkeit wirken.

plot_feature_importance_finales_modell
plot_pdp_log_amt
plot_pdp_log_dist_km
plot_pdp_alter

# Ergebnis:
# Die Feature Importance zeigt die wichtigsten Treiber des finalen Modells.
# Die Partial Dependence Plots ergänzen diese Information, indem sie die
# Wirkungsrichtung ausgewählter wichtiger numerischer Variablen darstellen.
#
# Der PDP für den Transaktionsbetrag zeigt einen nichtlinearen Zusammenhang:
# Besonders sehr hohe Beträge erhöhen die durchschnittlich vorhergesagte
# Betrugswahrscheinlichkeit deutlich, während mittlere Beträge niedriger
# bewertet werden.
#
# Der PDP für die Distanz zeigt einen schwächeren isolierten Effekt.
# Die durchschnittlich vorhergesagte Betrugswahrscheinlichkeit steigt über
# weite Teile des Distanzbereichs leicht an, bleibt aber insgesamt in einem
# engen Wertebereich.
#
# Der PDP für das Alter zeigt einen nichtlinearen Zusammenhang. Die
# vorhergesagte Betrugswahrscheinlichkeit ist um etwa 30 Jahre am niedrigsten
# und steigt ab etwa 45 bis 50 Jahren deutlich an.


# ------------------------------------------------------------
# 6.7 Übersicht der wichtigsten Tabellen und Abbildungen für den Bericht
# ------------------------------------------------------------

# Diese Übersicht dokumentiert, welche Tabellen und Abbildungen für den
# schriftlichen Bericht besonders geeignet sind.

berichtselemente <- tibble(
  typ = c(
    "Tabelle",
    "Tabelle",
    "Tabelle",
    "Tabelle",
    "Abbildung",
    "Abbildung",
    "Abbildung",
    "Abbildung",
    "Abbildung",
    "Abbildung",
    "Abbildung"
  ),
  objekt = c(
    "tabelle_modellvergleich_bericht",
    "tabelle_testevaluation_bericht",
    "tabelle_feature_importance_bericht",
    "feature_interpretation",
    "plot_zielvariable",
    "plot_betrag_nach_betrug",
    "plot_fraud_category",
    "plot_feature_importance_finales_modell",
    "plot_pdp_log_amt",
    "plot_pdp_log_dist_km",
    "plot_pdp_alter"
  ),
  inhalt = c(
    "CV-basierter Modellvergleich mit AUC, Schwellenwert, Confusion-Matrix-Werten und Gesamtertrag",
    "Unabhängige Holdout-Testevaluation des final festgelegten Modells",
    "Feature Importance der wichtigsten Modelltreiber",
    "Fachliche Einordnung der wichtigsten Modelltreiber",
    "Klassenverteilung der Zielvariable",
    "Transaktionsbeträge nach Betrugsstatus",
    "Betrugsanteil nach Transaktionskategorie",
    "Feature Importance des finalen Modells",
    "Partial Dependence Plot für den Transaktionsbetrag",
    "Partial Dependence Plot für die Distanz",
    "Partial Dependence Plot für das Alter"
  ),
  verwendung_im_bericht = c(
    "Modellauswahl und wirtschaftliche Bewertung auf train_data",
    "Finale Evaluation auf test_data ohne erneute Optimierung",
    "Interpretation der wichtigsten Modelltreiber",
    "Fachliche Erklärung der Modelltreiber",
    "Begründung des Klassenungleichgewichts",
    "Explorative Begründung der Relevanz des Betrags",
    "Explorative Begründung der Relevanz der Kategorie",
    "Zentrale Modellinterpretation",
    "Wirkungsrichtung des wichtigsten numerischen Treibers",
    "Wirkungsrichtung eines räumlichen Treibers",
    "Wirkungsrichtung eines demografischen Treibers"
  )
)

berichtselemente


# ------------------------------------------------------------
# 6.8 Abschlussinterpretation der Darstellung
# ------------------------------------------------------------

# Ergebnis:
# Die ausgewählten Tabellen und Abbildungen stellen die wichtigsten
# Ergebnisse der Fallstudie nachvollziehbar dar. Zunächst wird durch die
# Klassenverteilung deutlich, dass Kreditkartenbetrug im Datensatz sehr
# selten ist und Accuracy deshalb als alleinige Bewertungskennzahl
# ungeeignet wäre.

# Der Modellvergleich zeigt anschließend die finale Auswahl auf Basis
# zeitbasierter Cross-Validation-Ergebnisse. Die unabhängige
# Holdout-Testevaluation wird getrennt berichtet und dient nicht mehr
# zur Modell- oder Schwellenwertwahl.

# Die Feature Importance und die Partial Dependence Plots erklären,
# welche Merkmale das finale Modell besonders stark nutzt. Zentral sind
# Alter, Transaktionszeitpunkt, Transaktionskategorie und Betrag sowie
# ergänzend Ortsgröße, Distanz, Bundesstaat und Wochenendinformationen.

# Insgesamt erfüllen die Tabellen und Abbildungen damit die Anforderung,
# die Ergebnisse der Analyse nicht nur technisch auszugeben, sondern
# verständlich, fachlich interpretierbar und entscheidungsrelevant
# darzustellen.

# ============================================================
# ABGABE: VORHERSAGE-DATEI ERSTELLEN
# Eingabedatei: credit_card_transactions_prediction.rds
# Ausgabedatei: credit_card_transactions_prediction_..._abgabe.rds
# Gefordertes Format: trans_num, prediction_prob, prediction_class
# ============================================================

# Das finale Modell, der zugehörige Schwellenwert und gegebenenfalls das
# Ensemble-Gewicht wurden in der Modellauswahl ausschließlich auf Basis der
# Cross-Validation-Ergebnisse festgelegt. Hier werden diese Werte nur
# kontrolliert und anschließend für das Produktionsmodell übernommen.
#
# Wichtig:
# Die Testdaten wurden bereits in Abschnitt 4.13 (finale Holdout-Evaluation) 
# einmalig ausgewertet und werden hier nicht erneut zur Optimierung genutzt. 
# In diesem Abschnitt geht es nur noch darum, mit der festgelegten Modellentscheidung 
# Vorhersagen für den ungelabelten Prediction-Datensatz zu erzeugen.

finales_modell
finaler_schwellenwert
finales_ensemble_gewicht_xgb

# ------------------------------------------------------------
# A.1 Finales Produktionsmodell auf allen bekannten Daten trainieren
# ------------------------------------------------------------

# Die Modellauswahl wurde bereits in Abschnitt 4.12 abgeschlossen.
# Für die Vorhersage neuer, ungelabelter Daten wird das finale Modell
# nun auf dem gesamten bekannten Modelldatensatz df_model trainiert.
#
# Das ist methodisch von der Evaluation zu trennen:
# - Für die Bewertung wurde test_data zuvor nur einmalig als Holdout genutzt.
# - Für das Produktionsmodell dürfen nach abgeschlossener Auswahl alle
#   bekannten gelabelten Daten verwendet werden, damit das finale Modell
#   maximal viele Informationen für die spätere Vorhersage nutzt.

set.seed(123)

finales_produktionsmodell_log_reg <- log_reg_workflow %>%
  fit(data = df_model)

finales_produktionsmodell_entscheidungsbaum <- finaler_workflow_entscheidungsbaum %>%
  fit(data = df_model)

finales_produktionsmodell_rf <- final_rf_workflow %>%
  fit(data = df_model)

finales_produktionsmodell_xgb <- final_xgb_workflow %>%
  fit(data = df_model)

finales_produktionsmodell_catboost <- NULL

if (catboost_verfuegbar && !is.null(best_catboost)) {
  finales_produktionsmodell_catboost <- catboost_fit_native(
    daten = df_model,
    trees = best_catboost$trees[[1]],
    tree_depth = best_catboost$tree_depth[[1]],
    learn_rate = best_catboost$learn_rate[[1]]
  )
}


# ------------------------------------------------------------
# A.2 Vorhersagedatensatz einlesen
# ------------------------------------------------------------

# Hier die passende Eingabedatei im RDS-Format auswählen.
#
# Dieser Datensatz enthält keine Zielvariable. 
# Er dient ausschließlich der Vorhersage für neue Transaktionen und der Erstellung der abzugebenden Vorhersagedatei.

prediction_raw <- readRDS(file.choose())

glimpse(prediction_raw)
dim(prediction_raw)
names(prediction_raw)


# ------------------------------------------------------------
# A.3 Vorhersagedatensatz wie Trainingsdaten vorbereiten
# ------------------------------------------------------------

# Der neue Datensatz wird mit denselben Feature-Engineering-Schritten
# vorbereitet wie der ursprüngliche Modelldatensatz.
#
# Wichtig:
# trans_num wird für die Abgabedatei benötigt, aber nicht als
# Modellvariable verwendet.
#
# Die Prädiktoren müssen dieselbe Struktur haben wie df_model. Deshalb
# werden Faktoren wie category, state, is_night und is_weekend auf die
# bekannten Faktorstufen aus df_model gesetzt.

prediction_features <- prediction_raw %>%
  mutate(
    trans_date_trans_time = as.POSIXct(trans_date_trans_time),
    dob = as.Date(dob),
    trans_num = as.character(trans_num),
    
    category = factor(
      category,
      levels = levels(df_model$category)
    ),
    
    state = factor(
      state,
      levels = levels(df_model$state)
    ),
    
    trans_date = as.Date(trans_date_trans_time),
    
    alter = floor(
      as.numeric(
        difftime(trans_date, dob, units = "days")
      ) / 365.25
    ),
    
    stunde = as.numeric(format(trans_date_trans_time, "%H")),
    
    monat = as.numeric(format(trans_date_trans_time, "%m")),
    
    wochentag_num = as.POSIXlt(trans_date_trans_time)$wday + 1,
    
    wochentag = factor(
      wochentag_num,
      levels = c(2, 3, 4, 5, 6, 7, 1),
      labels = c("Mo", "Di", "Mi", "Do", "Fr", "Sa", "So")
    ),
    
    is_night = factor(
      if_else(
        stunde %in% c(22, 23, 0, 1, 2, 3),
        "yes",
        "no"
      ),
      levels = levels(df_model$is_night)
    ),
    
    is_weekend = factor(
      if_else(
        wochentag_num %in% c(1, 7),
        "yes",
        "no"
      ),
      levels = levels(df_model$is_weekend)
    ),
    
    dist_km = haversine_km(
      lat,
      long,
      merch_lat,
      merch_long
    ),
    
    log_amt = log1p(amt),
    log_city_pop = log1p(city_pop),
    log_dist_km = log1p(dist_km)
  )


# ------------------------------------------------------------
# A.4 Modelldatensatz für die Vorhersage erstellen
# ------------------------------------------------------------

# Für das Modell werden exakt dieselben Prädiktoren verwendet wie in df_model.
# trans_num wird zusätzlich behalten, damit die Vorhersagen eindeutig
# den Transaktionen zugeordnet werden können.

prediction_model_data <- prediction_features %>%
  select(
    trans_num,
    amt,
    log_amt,
    category,
    state,
    alter,
    log_city_pop,
    dist_km,
    log_dist_km,
    stunde,
    monat,
    wochentag,
    is_night,
    is_weekend
  )

glimpse(prediction_model_data)


# ------------------------------------------------------------
# A.5 Fehlende Werte im Vorhersagedatensatz kontrollieren
# ------------------------------------------------------------

fehlende_werte_prediction <- prediction_model_data %>%
  summarise(
    across(
      everything(),
      ~ sum(is.na(.x))
    )
  ) %>%
  pivot_longer(
    cols = everything(),
    names_to = "variable",
    values_to = "anzahl_fehlend"
  ) %>%
  filter(anzahl_fehlend > 0)

fehlende_werte_prediction

# Falls hier "No data available" erscheint, ist der Datensatz für die
# Vorhersage vollständig vorbereitet.


# ------------------------------------------------------------
# A.6 Betrugswahrscheinlichkeiten berechnen
# ------------------------------------------------------------

# Für alle Modelltypen werden Vorhersagen vorbereitet. Für die finale
# Abgabedatei wird anschließend aber ausschließlich das Modell verwendet,
# das in Abschnitt 4.12 auf Basis von CV-Ertrag und CV-AUC ausgewählt wurde.
# Im aktuellen Lauf ist das CatBoost.

prediction_model_data_ohne_id <- prediction_model_data %>%
  select(-trans_num)

prediction_probabilities_log_reg <- predict(
  finales_produktionsmodell_log_reg,
  new_data = prediction_model_data_ohne_id,
  type = "prob"
)

prediction_probabilities_entscheidungsbaum <- predict(
  finales_produktionsmodell_entscheidungsbaum,
  new_data = prediction_model_data_ohne_id,
  type = "prob"
)

prediction_probabilities_rf <- predict(
  finales_produktionsmodell_rf,
  new_data = prediction_model_data_ohne_id,
  type = "prob"
)

prediction_probabilities_xgb <- predict(
  finales_produktionsmodell_xgb,
  new_data = prediction_model_data_ohne_id,
  type = "prob"
)

prediction_probabilities_catboost <- NULL

if (catboost_verfuegbar && !is.null(finales_produktionsmodell_catboost)) {
  prediction_probabilities_catboost <- catboost_predict_native(
    modell = finales_produktionsmodell_catboost,
    daten = prediction_model_data_ohne_id
  )
}

prediction_probabilities_ensemble <- tibble()

# Das manuelle Ensemble wird nur berechnet, wenn es in Abschnitt 4.12 auch als
# finales Modell ausgewählt wurde. Wenn CatBoost oder ein anderes
# Einzelmodell gewinnt, ist finales_ensemble_gewicht_xgb = NA und für die
# finale Vorhersage nicht relevant.

if (str_detect(finales_modell, "^Ensemble XGB")) {
  prediction_probabilities_ensemble <- prediction_probabilities_rf %>%
    select(.pred_yes_rf = .pred_yes) %>%
    bind_cols(
      prediction_probabilities_xgb %>%
        select(.pred_yes_xgb = .pred_yes)
    ) %>%
    mutate(
      .pred_yes = finales_ensemble_gewicht_xgb * .pred_yes_xgb +
        (1 - finales_ensemble_gewicht_xgb) * .pred_yes_rf,
      .pred_no = 1 - .pred_yes
    ) %>%
    select(
      .pred_no,
      .pred_yes
    )
}

if (finales_modell == "Logistische Regression") {
  prediction_probabilities <- prediction_probabilities_log_reg
} else if (finales_modell == "Entscheidungsbaum") {
  prediction_probabilities <- prediction_probabilities_entscheidungsbaum
} else if (finales_modell == "Random Forest") {
  prediction_probabilities <- prediction_probabilities_rf
} else if (finales_modell == "XGBoost") {
  prediction_probabilities <- prediction_probabilities_xgb
} else if (
  finales_modell == "CatBoost" &&
  !is.null(prediction_probabilities_catboost)
) {
  prediction_probabilities <- prediction_probabilities_catboost
} else if (str_detect(finales_modell, "^Ensemble XGB")) {
  prediction_probabilities <- prediction_probabilities_ensemble
} else {
  stop("Für das finale Modell wurden keine Produktionsvorhersagen definiert.")
}

head(prediction_probabilities)

# Ergebnis:
# Die finale Vorhersage verwendet die Betrugswahrscheinlichkeiten des zuvor
# festgelegten finalen Modells. Wenn CatBoost gewinnt, wird
# prediction_probabilities_catboost genutzt. Ein Ensemble wird nur dann
# verwendet, wenn es auch wirklich finales Modell ist.


# ------------------------------------------------------------
# A.7 Vorhersagedatei im geforderten Format erstellen
# ------------------------------------------------------------

# prediction_prob:
# vorhergesagte Wahrscheinlichkeit für Betrug

# prediction_class:
# Klassifikation anhand des wirtschaftlich optimalen Schwellenwerts
# aus Abschnitt 4.12. Der konkrete Wert wird aus finaler_schwellenwert
# übernommen und kann sich je nach Modellversion ändern.

# Dadurch wird der Schwellenwert nicht auf dem Prediction-Datensatz
# angepasst. Die Klassifikation folgt exakt der zuvor festgelegten
# CV-basierten Entscheidungsregel.

vorhersage_datei <- prediction_model_data %>%
  select(trans_num) %>%
  bind_cols(prediction_probabilities) %>%
  transmute(
    trans_num = trans_num,
    prediction_prob = .pred_yes,
    prediction_class = factor(
      if_else(
        prediction_prob >= finaler_schwellenwert,
        "yes",
        "no"
      ),
      levels = c("no", "yes")
    )
  )

vorhersage_datei


# ------------------------------------------------------------
# A.8 Format der Vorhersagedatei kontrollieren
# ------------------------------------------------------------

glimpse(vorhersage_datei)

names(vorhersage_datei)

vorhersage_datei %>%
  count(prediction_class)

summary(vorhersage_datei$prediction_prob)

levels(vorhersage_datei$prediction_class)

# Automatische Formatprüfung:
# Die Datei muss genau drei Spalten enthalten:
# trans_num, prediction_prob, prediction_class.
# prediction_class muss ein Faktor mit den Stufen no und yes sein.
#
# Zusätzlich wird geprüft, dass alle Wahrscheinlichkeiten im gültigen Bereich
# zwischen 0 und 1 liegen.

stopifnot(
  ncol(vorhersage_datei) == 3,
  all(names(vorhersage_datei) == c(
    "trans_num",
    "prediction_prob",
    "prediction_class"
  )),
  is.factor(vorhersage_datei$prediction_class),
  all(levels(vorhersage_datei$prediction_class) == c("no", "yes")),
  all(vorhersage_datei$prediction_prob >= 0),
  all(vorhersage_datei$prediction_prob <= 1)
)


# ------------------------------------------------------------
# A.9 Vorhersagedatei speichern
# ------------------------------------------------------------

# Die Datei wird im aktuellen Arbeitsverzeichnis gespeichert.


# Inhalt der Datei:
# - trans_num: eindeutige Transaktions-ID
# - prediction_prob: vorhergesagte Betrugswahrscheinlichkeit
# - prediction_class: Klassifikation anhand des finalen Schwellenwerts

saveRDS(
  vorhersage_datei,
  file = "credit_card_transactions_prediction1_abgabe.rds"
)

dir.create("plots", showWarnings = FALSE)
ggsave("plots/klassenverteilung.png", plot_zielvariable, width = 7, height = 5, dpi = 150)
ggsave("plots/betrug_nach_kategorie.png", plot_fraud_category, width = 8, height = 5, dpi = 150)
ggsave("plots/roc_kurven_cv.png", plot_roc_oof, width = 8, height = 6, dpi = 150)
ggsave("plots/ertrag_nach_schwellenwert.png", plot_ertrag_schwellenwert, width = 9, height = 5, dpi = 150)
ggsave("plots/feature_importance.png", plot_feature_importance_finales_modell, width = 8, height = 5, dpi = 150)
ggsave("plots/pdp_betrag.png", plot_pdp_log_amt, width = 8, height = 5, dpi = 150)
