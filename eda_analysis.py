# =============================================================
# COLLEGE PROJECT: EXPLORATORY DATA ANALYSIS
# Dataset: Factory Machine Performance (Throughput / Energy / Downtime)
# Libraries used: Pandas, NumPy, Matplotlib, Seaborn ONLY
# =============================================================

# ------------------------------
# 1. IMPORT LIBRARIES
# ------------------------------
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (8, 5)
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.titleweight"] = "bold"
plt.rcParams["axes.labelsize"] = 12

OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

def savefig(name):
    """Helper to save every chart consistently."""
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, name), dpi=150, bbox_inches="tight")
    plt.close()

def add_bar_labels(ax, fmt="{:.1f}"):
    """Add value labels on top of bars."""
    for p in ax.patches:
        h = p.get_height()
        ax.annotate(fmt.format(h), (p.get_x() + p.get_width() / 2, h),
                    ha="center", va="bottom", fontsize=9, fontweight="bold")

# ------------------------------
# 2. LOAD DATASET
# ------------------------------
df = pd.read_csv("data.csv")

print("=" * 60)
print("FIRST 5 ROWS")
print("=" * 60)
print(df.head())

print("\n" + "=" * 60)
print("LAST 5 ROWS")
print("=" * 60)
print(df.tail())

print("\n" + "=" * 60)
print("SHAPE:", df.shape)
print("=" * 60)

print("\n" + "=" * 60)
print("COLUMN NAMES")
print("=" * 60)
print(list(df.columns))

print("\n" + "=" * 60)
print("DATA TYPES")
print("=" * 60)
print(df.dtypes)

print("\n" + "=" * 60)
print("MISSING VALUES")
print("=" * 60)
print(df.isnull().sum())

print("\n" + "=" * 60)
print("DUPLICATE ROWS:", df.duplicated().sum())
print("=" * 60)

print("\n" + "=" * 60)
print("SUMMARY STATISTICS")
print("=" * 60)
print(df.describe())

# ------------------------------
# 3. DATA CLEANING
# ------------------------------
# No missing values or duplicates found in this dataset (verified above),
# but we still run standard cleaning steps for a robust pipeline.
df = df.drop_duplicates()
df["machine_type"] = df["machine_type"].str.strip()
df["floor_zone"] = df["floor_zone"].str.strip()
df = df.dropna()

# ------------------------------
# 4. FEATURE ENGINEERING / ADDITIONAL METRICS
# ------------------------------
df["energy_efficiency"] = df["throughput_units"] / df["energy_consumed_kwh"]
df["downtime_rate"] = df["downtime_mins"] / (df["downtime_mins"] + (24 * 60 - df["downtime_mins"]))
# Simplified downtime rate = downtime minutes as a % of a standard 24-hr (1440 min) shift
df["downtime_rate_pct"] = (df["downtime_mins"] / 1440) * 100
df["production_rank"] = df["throughput_units"].rank(ascending=False).astype(int)
df["efficiency_rank"] = df["energy_efficiency"].rank(ascending=False).astype(int)

print("\n" + "=" * 60)
print("DATAFRAME WITH NEW METRICS")
print("=" * 60)
print(df[["station_id", "machine_type", "energy_efficiency",
          "downtime_rate_pct", "production_rank", "efficiency_rank"]])

# ------------------------------
# 5. EDA - GROUPED SUMMARIES
# ------------------------------
type_avg = df.groupby("machine_type")[["throughput_units", "energy_consumed_kwh", "downtime_mins"]].mean().reset_index()
zone_total = df.groupby("floor_zone")[["throughput_units", "energy_consumed_kwh", "downtime_mins"]].sum().reset_index()

print("\nAVERAGE METRICS BY MACHINE TYPE:\n", type_avg)
print("\nTOTAL METRICS BY ZONE:\n", zone_total)

# =============================================================
# VISUALIZATION 1: Count Plot of Machine Types
# Shows how many machines exist of each type in the dataset.
# Insight: Blizzard and Heatwave each have 3 units — the most represented
# models — so any fleet-wide decision affects them most.
# =============================================================
plt.figure()
ax = sns.countplot(data=df, x="machine_type", hue="machine_type",
                    palette="viridis", legend=False)
add_bar_labels(ax, "{:.0f}")
plt.title("Count of Machines by Type")
plt.xlabel("Machine Type")
plt.ylabel("Number of Machines")
savefig("01_count_machine_type.png")

# =============================================================
# VISUALIZATION 2: Count Plot of Floor Zones
# Shows machine distribution across the three factory zones.
# Insight: Distribution is fairly even (3-4 per zone), so zone comparisons
# are not biased by sample size.
# =============================================================
plt.figure()
ax = sns.countplot(data=df, x="floor_zone", hue="floor_zone",
                    palette="magma", legend=False)
add_bar_labels(ax, "{:.0f}")
plt.title("Count of Machines by Floor Zone")
plt.xlabel("Floor Zone")
plt.ylabel("Number of Machines")
savefig("02_count_floor_zone.png")

# =============================================================
# VISUALIZATION 3: Bar Chart - Machine Type vs Average Throughput
# Compares average production output per machine model.
# Insight: Heatwave machines produce ~2-6x more units than any other
# type — they are the top revenue-generating model.
# =============================================================
plt.figure()
ax = sns.barplot(data=type_avg, x="machine_type", y="throughput_units",
                  hue="machine_type", palette="crest", legend=False)
add_bar_labels(ax)
plt.title("Average Throughput by Machine Type")
plt.xlabel("Machine Type")
plt.ylabel("Avg Throughput (units)")
savefig("03_bar_type_avg_throughput.png")

# =============================================================
# VISUALIZATION 4: Bar Chart - Machine Type vs Average Energy Consumption
# Compares average electricity usage per machine model.
# Insight: Heatwave also consumes the most energy, but its throughput
# gain outweighs the extra cost (see efficiency chart later).
# =============================================================
plt.figure()
ax = sns.barplot(data=type_avg, x="machine_type", y="energy_consumed_kwh",
                  hue="machine_type", palette="flare", legend=False)
add_bar_labels(ax)
plt.title("Average Energy Consumption by Machine Type")
plt.xlabel("Machine Type")
plt.ylabel("Avg Energy Consumed (kWh)")
savefig("04_bar_type_avg_energy.png")

# =============================================================
# VISUALIZATION 5: Bar Chart - Machine Type vs Average Downtime
# Compares average non-operational minutes per machine model.
# Insight: Tornado machines have the highest downtime alongside low
# throughput — a strong candidate for maintenance review or replacement.
# =============================================================
plt.figure()
ax = sns.barplot(data=type_avg, x="machine_type", y="downtime_mins",
                  hue="machine_type", palette="rocket", legend=False)
add_bar_labels(ax)
plt.title("Average Downtime by Machine Type")
plt.xlabel("Machine Type")
plt.ylabel("Avg Downtime (mins)")
savefig("05_bar_type_avg_downtime.png")

# =============================================================
# VISUALIZATION 6: Bar Chart - Zone vs Total Throughput
# Compares total production output across factory zones.
# Insight: Zone A leads in total throughput mainly due to housing a
# high-performing Heatwave unit, not because the zone itself is superior.
# =============================================================
plt.figure()
ax = sns.barplot(data=zone_total, x="floor_zone", y="throughput_units",
                  hue="floor_zone", palette="crest", legend=False)
add_bar_labels(ax, "{:.0f}")
plt.title("Total Throughput by Floor Zone")
plt.xlabel("Floor Zone")
plt.ylabel("Total Throughput (units)")
savefig("06_bar_zone_total_throughput.png")

# =============================================================
# VISUALIZATION 7: Bar Chart - Zone vs Total Energy Consumption
# Compares total electricity used across zones.
# Insight: Energy use tracks closely with throughput across zones,
# suggesting no single zone is disproportionately wasteful.
# =============================================================
plt.figure()
ax = sns.barplot(data=zone_total, x="floor_zone", y="energy_consumed_kwh",
                  hue="floor_zone", palette="flare", legend=False)
add_bar_labels(ax, "{:.0f}")
plt.title("Total Energy Consumption by Floor Zone")
plt.xlabel("Floor Zone")
plt.ylabel("Total Energy Consumed (kWh)")
savefig("07_bar_zone_total_energy.png")

# =============================================================
# VISUALIZATION 8: Bar Chart - Zone vs Total Downtime
# Compares total downtime minutes accumulated per zone.
# Insight: Zone C accumulates the most downtime across its machines,
# making it a priority target for maintenance scheduling.
# =============================================================
plt.figure()
ax = sns.barplot(data=zone_total, x="floor_zone", y="downtime_mins",
                  hue="floor_zone", palette="rocket", legend=False)
add_bar_labels(ax, "{:.0f}")
plt.title("Total Downtime by Floor Zone")
plt.xlabel("Floor Zone")
plt.ylabel("Total Downtime (mins)")
savefig("08_bar_zone_total_downtime.png")

# =============================================================
# VISUALIZATION 9: Histogram of Throughput
# Shows the distribution/spread of unit output across all machines.
# Insight: Throughput is bimodal — a low-output cluster (~130-410) and
# a high-output cluster (~850-920) — reflecting two performance tiers.
# =============================================================
plt.figure()
sns.histplot(df["throughput_units"], bins=6, kde=True, color="teal")
plt.title("Distribution of Throughput (Units)")
plt.xlabel("Throughput (units)")
plt.ylabel("Frequency")
savefig("09_hist_throughput.png")

# =============================================================
# VISUALIZATION 10: Histogram of Energy Consumption
# Shows the spread of energy usage values.
# Insight: Most machines cluster between 260-430 kWh, with a smaller
# high-consumption group (500+ kWh) matching the Heatwave models.
# =============================================================
plt.figure()
sns.histplot(df["energy_consumed_kwh"], bins=6, kde=True, color="orange")
plt.title("Distribution of Energy Consumption")
plt.xlabel("Energy Consumed (kWh)")
plt.ylabel("Frequency")
savefig("10_hist_energy.png")

# =============================================================
# VISUALIZATION 11: Histogram of Downtime
# Shows the spread of downtime minutes.
# Insight: Downtime is right-skewed — most machines have under 100 mins,
# but a few (Tornado, Blizzard) drag the average up significantly.
# =============================================================
plt.figure()
sns.histplot(df["downtime_mins"], bins=6, kde=True, color="crimson")
plt.title("Distribution of Downtime")
plt.xlabel("Downtime (mins)")
plt.ylabel("Frequency")
savefig("11_hist_downtime.png")

# =============================================================
# VISUALIZATION 12: Box Plot - Throughput by Machine Type
# Compares throughput spread and outliers per machine type.
# Insight: Heatwave's box sits far above all others with no overlap,
# confirming it is a distinctly higher-performing category, not an outlier effect.
# =============================================================
plt.figure()
sns.boxplot(data=df, x="machine_type", y="throughput_units",
            hue="machine_type", palette="Set2", legend=False)
plt.title("Throughput Spread by Machine Type")
plt.xlabel("Machine Type")
plt.ylabel("Throughput (units)")
savefig("12_box_throughput_by_type.png")

# =============================================================
# VISUALIZATION 13: Box Plot - Energy by Machine Type
# Compares energy consumption spread per machine type.
# Insight: Energy use scales with machine type consistently (low variance
# within each type), meaning energy draw is a stable, predictable trait per model.
# =============================================================
plt.figure()
sns.boxplot(data=df, x="machine_type", y="energy_consumed_kwh",
            hue="machine_type", palette="Set3", legend=False)
plt.title("Energy Consumption Spread by Machine Type")
plt.xlabel("Machine Type")
plt.ylabel("Energy Consumed (kWh)")
savefig("13_box_energy_by_type.png")

# =============================================================
# VISUALIZATION 14: Box Plot - Downtime by Machine Type
# Compares downtime spread per machine type.
# Insight: Tornado and Blizzard show the widest/highest downtime ranges,
# both strong candidates for predictive-maintenance investment.
# =============================================================
plt.figure()
sns.boxplot(data=df, x="machine_type", y="downtime_mins",
            hue="machine_type", palette="Set1", legend=False)
plt.title("Downtime Spread by Machine Type")
plt.xlabel("Machine Type")
plt.ylabel("Downtime (mins)")
savefig("14_box_downtime_by_type.png")

# =============================================================
# VISUALIZATION 15: Scatter Plot - Throughput vs Energy Consumption
# Shows the relationship between output and power draw.
# Insight: Strong positive correlation — higher throughput machines
# understandably consume more energy, but the ratio (efficiency) varies.
# =============================================================
plt.figure()
sns.scatterplot(data=df, x="energy_consumed_kwh", y="throughput_units",
                 hue="machine_type", s=120, palette="viridis")
plt.title("Throughput vs Energy Consumption")
plt.xlabel("Energy Consumed (kWh)")
plt.ylabel("Throughput (units)")
plt.legend(title="Machine Type", bbox_to_anchor=(1.02, 1), loc="upper left")
savefig("15_scatter_throughput_vs_energy.png")

# =============================================================
# VISUALIZATION 16: Scatter Plot - Throughput vs Downtime
# Shows the relationship between output and machine downtime.
# Insight: Clear negative correlation — as downtime rises, throughput
# falls, confirming downtime is a direct productivity drag.
# =============================================================
plt.figure()
sns.scatterplot(data=df, x="downtime_mins", y="throughput_units",
                 hue="machine_type", s=120, palette="magma")
plt.title("Throughput vs Downtime")
plt.xlabel("Downtime (mins)")
plt.ylabel("Throughput (units)")
plt.legend(title="Machine Type", bbox_to_anchor=(1.02, 1), loc="upper left")
savefig("16_scatter_throughput_vs_downtime.png")

# =============================================================
# VISUALIZATION 17: Scatter Plot - Energy Consumption vs Downtime
# Shows whether energy-hungry machines also break down more.
# Insight: Weak/negative relationship — high-energy Heatwave machines
# actually have the LOWEST downtime, disproving "more power = more failure."
# =============================================================
plt.figure()
sns.scatterplot(data=df, x="energy_consumed_kwh", y="downtime_mins",
                 hue="machine_type", s=120, palette="crest")
plt.title("Energy Consumption vs Downtime")
plt.xlabel("Energy Consumed (kWh)")
plt.ylabel("Downtime (mins)")
plt.legend(title="Machine Type", bbox_to_anchor=(1.02, 1), loc="upper left")
savefig("17_scatter_energy_vs_downtime.png")

# =============================================================
# VISUALIZATION 18: Correlation Heatmap
# Shows pairwise correlation strength between all numeric variables.
# Insight: Throughput and downtime are strongly negatively correlated
# (~-0.9), reinforcing that uptime is the biggest lever for output.
# =============================================================
plt.figure(figsize=(7, 5))
numeric_cols = ["throughput_units", "energy_consumed_kwh", "downtime_mins",
                "energy_efficiency", "downtime_rate_pct"]
corr = df[numeric_cols].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5, square=True)
plt.title("Correlation Heatmap of Numeric Variables")
savefig("18_correlation_heatmap.png")

# =============================================================
# VISUALIZATION 19: Pair Plot
# Shows scatter relationships and distributions for every variable pair,
# split by machine type.
# Insight: The Heatwave cluster is visibly separated from the rest across
# almost every variable pair — it behaves as a distinct performance class.
# =============================================================
pp = sns.pairplot(df, vars=["throughput_units", "energy_consumed_kwh", "downtime_mins"],
                   hue="machine_type", palette="Set2", height=2.5)
pp.fig.suptitle("Pair Plot of Key Metrics by Machine Type", y=1.02)
pp.savefig(os.path.join(OUT_DIR, "19_pairplot.png"), dpi=150, bbox_inches="tight")
plt.close()

# =============================================================
# VISUALIZATION 20: Violin Plot - Throughput by Machine Type
# Shows full distribution shape (density) of throughput per machine type.
# Insight: Violin width confirms Heatwave and Blizzard each have tight,
# consistent output patterns, meaning performance is predictable per unit.
# =============================================================
plt.figure()
sns.violinplot(data=df, x="machine_type", y="throughput_units",
                hue="machine_type", palette="cool", legend=False)
plt.title("Throughput Distribution by Machine Type (Violin Plot)")
plt.xlabel("Machine Type")
plt.ylabel("Throughput (units)")
savefig("20_violin_throughput.png")

# =============================================================
# VISUALIZATION 21: Swarm Plot - Throughput by Machine Type
# Shows every individual data point without overlap, grouped by type.
# Insight: With only 10 machines total, the swarm plot makes it easy to
# see each specific station's exact output value at a glance.
# =============================================================
plt.figure()
sns.swarmplot(data=df, x="machine_type", y="throughput_units",
              hue="machine_type", size=10, palette="Dark2", legend=False)
plt.title("Individual Machine Throughput (Swarm Plot)")
plt.xlabel("Machine Type")
plt.ylabel("Throughput (units)")
savefig("21_swarm_throughput.png")

# =============================================================
# VISUALIZATION 22: Bar Chart - Energy Efficiency by Station
# Efficiency = Throughput / Energy Consumed (units produced per kWh).
# Insight: Heatwave stations top the efficiency ranking, proving they are
# not just high-output but also the best value-per-kWh investment.
# =============================================================
eff_sorted = df.sort_values("energy_efficiency", ascending=False)
plt.figure(figsize=(9, 5))
ax = sns.barplot(data=eff_sorted, x="station_id", y="energy_efficiency",
                  hue="machine_type", dodge=False, palette="viridis")
add_bar_labels(ax, "{:.2f}")
plt.title("Energy Efficiency by Station (Throughput per kWh)")
plt.xlabel("Station ID")
plt.ylabel("Energy Efficiency (units/kWh)")
plt.legend(title="Machine Type", bbox_to_anchor=(1.02, 1), loc="upper left")
savefig("22_bar_energy_efficiency.png")

# =============================================================
# VISUALIZATION 23: Bar Chart - Downtime Rate (%) by Station
# Downtime Rate = downtime minutes as % of a 1440-min (24-hr) shift.
# Insight: Station 6004 (Tornado) has the highest downtime rate (~12.5%),
# flagging it as the single biggest reliability risk in the fleet.
# =============================================================
dt_sorted = df.sort_values("downtime_rate_pct", ascending=False)
plt.figure(figsize=(9, 5))
ax = sns.barplot(data=dt_sorted, x="station_id", y="downtime_rate_pct",
                  hue="machine_type", dodge=False, palette="rocket")
add_bar_labels(ax, "{:.1f}")
plt.title("Downtime Rate (%) by Station")
plt.xlabel("Station ID")
plt.ylabel("Downtime Rate (%)")
plt.legend(title="Machine Type", bbox_to_anchor=(1.02, 1), loc="upper left")
savefig("23_bar_downtime_rate.png")

# =============================================================
# VISUALIZATION 24: Production Ranking (Throughput, all stations)
# Insight: Ranks every station from best to worst producer — useful for
# management to instantly identify top and bottom performers.
# =============================================================
rank_sorted = df.sort_values("production_rank")
plt.figure(figsize=(9, 5))
ax = sns.barplot(data=rank_sorted, x="station_id", y="throughput_units",
                  hue="machine_type", dodge=False, palette="crest")
add_bar_labels(ax, "{:.0f}")
plt.title("Production Ranking by Station (Highest to Lowest Throughput)")
plt.xlabel("Station ID (ordered by rank)")
plt.ylabel("Throughput (units)")
plt.legend(title="Machine Type", bbox_to_anchor=(1.02, 1), loc="upper left")
savefig("24_production_ranking.png")

# =============================================================
# VISUALIZATION 25: Machine Efficiency Ranking (all stations)
# Insight: Combines throughput and energy into one ranked view, showing
# efficiency doesn't always match raw production ranking (worth cross-checking).
# =============================================================
eff_rank_sorted = df.sort_values("efficiency_rank")
plt.figure(figsize=(9, 5))
ax = sns.barplot(data=eff_rank_sorted, x="station_id", y="energy_efficiency",
                  hue="machine_type", dodge=False, palette="flare")
add_bar_labels(ax, "{:.2f}")
plt.title("Machine Efficiency Ranking by Station")
plt.xlabel("Station ID (ordered by efficiency rank)")
plt.ylabel("Energy Efficiency (units/kWh)")
plt.legend(title="Machine Type", bbox_to_anchor=(1.02, 1), loc="upper left")
savefig("25_efficiency_ranking.png")

print("\nAll charts saved successfully in the 'outputs' folder.")
print("Total visualizations generated: 25")
