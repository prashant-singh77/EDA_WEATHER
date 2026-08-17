# EDA_WEATHER

## 📊 Exploratory Data Analysis — Factory Machine Performance

A Python-based **Exploratory Data Analysis (EDA)** project that analyzes factory machine performance using throughput, energy consumption, and downtime data.

The project cleans the dataset, creates additional performance metrics, performs grouped analysis, and generates **25 visualizations** to identify machine-level and factory-zone performance patterns. 

## 🎯 Project Objectives

- Explore and understand factory machine performance data
- Check dataset structure, data types, missing values, and duplicates
- Clean and prepare the data for analysis
- Compare machine types and floor zones
- Analyze throughput, energy consumption, and downtime
- Calculate energy efficiency and downtime rate
- Rank machines by production and efficiency
- Study relationships between operational metrics
- Generate visual insights for decision-making

## 🛠️ Technologies Used

- **Python**
- **Pandas**
- **NumPy**
- **Matplotlib**
- **Seaborn**

The project specifically uses Pandas, NumPy, Matplotlib, and Seaborn for data analysis and visualization. 

## 📂 Project Structure

```text
EDA_WEATHER/
│
├── eda_analysis.py
├── data.csv
├── outputs/
│   ├── 01_count_machine_type.png
│   ├── 02_count_floor_zone.png
│   ├── ...
│   └── 25_efficiency_ranking.png
│
└── README.md
```

## 🔍 Analysis Workflow

### 1. Data Loading

The dataset is loaded using Pandas:

```python
df = pd.read_csv("data.csv")
```

The script examines:

- First 5 rows
- Last 5 rows
- Dataset shape
- Column names
- Data types
- Missing values
- Duplicate rows
- Summary statistics

### 2. Data Cleaning

The project performs standard cleaning operations:

- Removes duplicate records
- Removes extra spaces from `machine_type`
- Removes extra spaces from `floor_zone`
- Removes missing records

### 3. Feature Engineering

The project creates additional metrics to evaluate machine performance.

#### Energy Efficiency

```text
Energy Efficiency = Throughput Units / Energy Consumed (kWh)
```

This measures how many units are produced per kWh of energy.

#### Downtime Rate

```text
Downtime Rate (%) = Downtime Minutes / 1440 × 100
```

The calculation uses a standard 24-hour period of 1,440 minutes.

#### Rankings

The project also calculates:

- `production_rank`
- `efficiency_rank`

## 📈 Visualizations

The project generates **25 visualizations**:

1. Count of machines by type
2. Count of machines by floor zone
3. Average throughput by machine type
4. Average energy consumption by machine type
5. Average downtime by machine type
6. Total throughput by floor zone
7. Total energy consumption by floor zone
8. Total downtime by floor zone
9. Throughput distribution
10. Energy consumption distribution
11. Downtime distribution
12. Throughput spread by machine type
13. Energy consumption spread by machine type
14. Downtime spread by machine type
15. Throughput vs Energy Consumption
16. Throughput vs Downtime
17. Energy Consumption vs Downtime
18. Correlation Heatmap
19. Pair Plot
20. Violin Plot of Throughput
21. Swarm Plot of Throughput
22. Energy Efficiency by Station
23. Downtime Rate by Station
24. Production Ranking by Station
25. Machine Efficiency Ranking by Station

All generated charts are saved automatically in the `outputs` folder.

## 💡 Key Insights

Based on the analysis included in the project:

- **Heatwave** machines have the highest average throughput and form a distinct high-performance group.
- Heatwave machines consume more energy, but their throughput results in strong energy efficiency.
- **Tornado** machines have high downtime combined with comparatively low throughput, making them candidates for maintenance review.
- **Zone C** has the highest accumulated downtime and can be prioritized for maintenance scheduling.
- Throughput and downtime show a strong negative relationship, indicating that higher downtime is associated with lower production.
- Throughput and energy consumption show a strong positive relationship.
- Heatwave machines achieve high output while also showing low downtime.
- Station-level rankings help identify the strongest and weakest production and efficiency performers.

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/EDA_WEATHER.git
cd EDA_WEATHER
```

### 2. Install dependencies

```bash
pip install pandas numpy matplotlib seaborn
```

### 3. Keep the dataset in the project folder

Make sure `data.csv` is located in the same directory as `eda_analysis.py`.

### 4. Run the analysis

```bash
python eda_analysis.py
```

After execution, the generated charts will be available inside:

```text
outputs/
```

## 📌 Important Note

The Python script expects the input dataset to be named:

```text
data.csv
```

and expects it to contain the columns used by the analysis, including:

```text
station_id
machine_type
floor_zone
throughput_units
energy_consumed_kwh
downtime_mins
```

## 🎓 Learning Outcomes

This project demonstrates practical experience with:

- Exploratory Data Analysis
- Data cleaning
- Feature engineering
- Grouped data analysis
- Statistical visualization
- Correlation analysis
- Performance ranking
- Data-driven insights
- Python data science libraries

## 👨‍💻 Author

**Prashant**

---

⭐ If you find this project useful, consider giving the repository a star!
