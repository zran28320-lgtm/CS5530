import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

FIG_WIDTH = 800 / 300
FIG_HEIGHT = 600 / 300
DPI = 300

# 1.Ingest & Preprocessing
df = pd.read_csv('data/StudentsPerformance.csv')
initial_len = len(df)
df = df.dropna()
df['overall_avg'] = df[['math score', 'reading score', 'writing score']].mean(axis=1)

# 2.Adjust font and element size
sns.set_theme(style="whitegrid")
plt.rcParams.update({
    'font.size': 5,
    'axes.titlesize': 6,
    'axes.labelsize': 5,
    'xtick.labelsize': 4.5,
    'ytick.labelsize': 4.5,
    'legend.fontsize': 4,
    'legend.title_fontsize': 4.5,
    'lines.linewidth': 1,
    'lines.markersize': 3
})

# V1 — Gender boxplots (math vs reading)
df_melted = df.melt(id_vars=['gender'], value_vars=['math score', 'reading score'],
                    var_name='subject', value_name='score')

fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT), dpi=DPI)
sns.boxplot(data=df_melted, x='gender', y='score', hue='subject', ax=ax, linewidth=0.8, fliersize=2)
ax.set_title('Math and Reading Scores by Gender')
ax.set_xlabel('Gender')
ax.set_ylabel('Score (Points)')
ax.legend(title='Subject')
plt.tight_layout()
fig.savefig('images/V1_gender_boxplots.png')
plt.close(fig)

# V2 — Test prep impact on math
fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT), dpi=DPI)
sns.boxplot(data=df, x='test preparation course', y='math score', hue='test preparation course',
            ax=ax, palette='Set2', legend=False, linewidth=0.8, fliersize=2)
ax.set_title('Impact of Test Preparation on Math Scores')
ax.set_xlabel('Test Preparation Course')
ax.set_ylabel('Math Score (Points)')
plt.tight_layout()
fig.savefig('images/V2_test_prep_math.png')
plt.close(fig)

# V3 — Lunch type and average performance
fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT), dpi=DPI)
sns.barplot(data=df, x='lunch', y='overall_avg', hue='lunch',
            ax=ax, palette='Pastel1', errorbar='sd', legend=False, err_kws={'linewidth': 1})
ax.set_title('Average Overall Performance by Lunch Type')
ax.set_xlabel('Lunch Type')
ax.set_ylabel('Overall Average Score (Points)')
plt.tight_layout()
fig.savefig('images/V3_lunch_performance.png')
plt.close(fig)

# V4 — Subject correlations
fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT), dpi=DPI)
corr_matrix = df[['math score', 'reading score', 'writing score']].corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", vmin=0, vmax=1,
            ax=ax, annot_kws={"size": 5})
ax.set_title('Correlation Heatmap of Subject Scores')
plt.tight_layout()
fig.savefig('images/V4_subject_correlations.png')
plt.close(fig)

# V5 — Math vs reading with trend lines by test prep
fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT), dpi=DPI)
prep_counts = df['test preparation course'].value_counts()
completed_n = prep_counts.get('completed', 0)
none_n = prep_counts.get('none', 0)
df['prep_legend'] = df['test preparation course'].map({
    'completed': f'completed (n={completed_n})',
    'none': f'none (n={none_n})'
})
sns.scatterplot(data=df, x='reading score', y='math score', hue='prep_legend',
                alpha=0.6, ax=ax, s=8)
colors = sns.color_palette()
groups = df['test preparation course'].unique()
for i, group in enumerate(groups):
    subset = df[df['test preparation course'] == group]
    if len(subset) > 1:
        m, b = np.polyfit(subset['reading score'], subset['math score'], 1)
        x_vals = np.array([subset['reading score'].min(), subset['reading score'].max()])
        y_vals = m * x_vals + b
        ax.plot(x_vals, y_vals, color=colors[i], linewidth=1)
ax.set_title('Math vs Reading Scores by Test Preparation')
ax.set_xlabel('Reading Score (Points)')
ax.set_ylabel('Math Score (Points)')
ax.legend(title='Test Preparation Course')
plt.tight_layout()
fig.savefig('images/V5_math_vs_reading_trend.png')
plt.close(fig)