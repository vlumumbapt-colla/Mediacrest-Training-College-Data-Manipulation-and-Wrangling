#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data Visualization & Correlation Analysis
Comprehensive EDA with GSS Dataset
Instructor: Lumumba Wandera Victor
Mediacrest Training College
Date: 20th April 2026
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from pandas.plotting import scatter_matrix
from mpl_toolkits.mplot3d import Axes3D
import warnings
warnings.filterwarnings('ignore')

# Set visualization style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = [10, 6]
plt.rcParams['font.size'] = 10

# =============================================================================
# 1. DATA LOADING & PREPROCESSING
# =============================================================================
print("=" * 60)
print("LOADING DATASET")
print("=" * 60)

# Load the dataset
df = pd.read_csv('Clean_GSSsubset.csv')

# Display basic information
print(f"\nDataset shape: {df.shape}")
print(f"\nColumn names: {list(df.columns)}")
print(f"\nData types:\n{df.dtypes}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nMissing values:\n{df.isnull().sum()}")

# =============================================================================
# 2. UNIVARIATE ANALYSIS
# =============================================================================
print("\n" + "=" * 60)
print("SECTION 2: UNIVARIATE ANALYSIS")
print("=" * 60)

# 2.1 Distribution of Income - Histogram with KDE
print("\n[2.1] Creating Income Distribution Histogram...")
plt.figure(figsize=(10, 6))
sns.histplot(df['income'], bins=50, kde=True, 
             color='skyblue', edgecolor='black')
plt.title('Distribution of Income', fontsize=14, fontweight='bold')
plt.xlabel('Income ($)')
plt.ylabel('Frequency')
plt.axvline(df['income'].median(), color='red', 
            linestyle='--', label=f'Median: ${df["income"].median():,.0f}')
plt.legend()
plt.tight_layout()
plt.savefig('figures/income_histogram.png', dpi=300, bbox_inches='tight')
plt.show()

# 2.2 Income Distribution - Box Plot
print("\n[2.2] Creating Income Box Plot...")
plt.figure(figsize=(8, 6))
sns.boxplot(y=df['income'], color='lightcoral')
plt.title('Income Distribution - Box Plot', fontsize=14, fontweight='bold')
plt.ylabel('Income ($)')
plt.axhline(df['income'].mean(), color='blue', 
            linestyle='-', alpha=0.7, label='Mean')
plt.axhline(df['income'].median(), color='green', 
            linestyle='--', label='Median')
plt.legend()
plt.tight_layout()
plt.savefig('figures/income_boxplot.png', dpi=300, bbox_inches='tight')
plt.show()

# Calculate and print outlier information
Q1 = df['income'].quantile(0.25)
Q3 = df['income'].quantile(0.75)
IQR = Q3 - Q1
outliers = df[df['income'] > Q3 + 1.5*IQR]
print(f"Outliers in income: {len(outliers)} ({len(outliers)/len(df)*100:.2f}%)")

# 2.3 Age Distribution - Multiple Visualizations
print("\n[2.3] Creating Age Distribution Visualizations...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.histplot(df['age'], bins=20, kde=True, ax=axes[0], 
             color='steelblue', edgecolor='black')
axes[0].set_title('Age Distribution - Histogram', fontweight='bold')
axes[0].axvline(df['age'].mean(), color='red', linestyle='--')

sns.violinplot(y=df['age'], ax=axes[1], color='lightgreen')
axes[1].set_title('Age Distribution - Violin Plot', fontweight='bold')
axes[1].axhline(df['age'].mean(), color='red', linestyle='--')

plt.tight_layout()
plt.savefig('figures/age_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

# 2.4 Height and Weight - Joint Distribution
print("\n[2.4] Creating Height-Weight Joint Plot...")
joint_plot = sns.jointplot(data=df, x='height', y='weight', 
              kind='scatter', alpha=0.6, color='purple',
              marginal_kws=dict(bins=50, fill=True))
joint_plot.fig.suptitle('Height vs Weight Distribution', 
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('figures/height_weight_joint.png', dpi=300, bbox_inches='tight')
plt.show()

corr_hw = df['height'].corr(df['weight'])
print(f"Height-Weight Correlation: {corr_hw:.3f}")

# =============================================================================
# 3. CATEGORICAL VARIABLES ANALYSIS
# =============================================================================
print("\n" + "=" * 60)
print("SECTION 3: CATEGORICAL VARIABLES")
print("=" * 60)

# 3.1 Gender Distribution
print("\n[3.1] Creating Gender Distribution Plot...")
plt.figure(figsize=(8, 6))
ax = sns.countplot(data=df, x='sex', palette='Set2', 
                   edgecolor='black', linewidth=1.5)
plt.title('Gender Distribution', fontsize=14, fontweight='bold')
plt.xlabel('Gender')
plt.ylabel('Count')

total = len(df)
for p in ax.patches:
    percentage = f'{100 * p.get_height() / total:.1f}%'
    x = p.get_x() + p.get_width() / 2
    y = p.get_height() + 10
    ax.annotate(percentage, (x, y), ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig('figures/gender_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

# 3.2 Education Level Distribution
print("\n[3.2] Creating Education Level Distribution Plot...")
plt.figure(figsize=(10, 6))
degree_counts = df['degree'].value_counts()
ax = sns.barplot(x=degree_counts.values, y=degree_counts.index, 
                 palette='viridis', edgecolor='black')
plt.title('Education Level Distribution', fontsize=14, fontweight='bold')
plt.xlabel('Count')
plt.ylabel('Degree Level')

for i, v in enumerate(degree_counts.values):
    ax.text(v + 10, i, str(v), va='center', fontweight='bold')
plt.tight_layout()
plt.savefig('figures/education_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

# 3.3 Marital Status - Pie Chart & Count Plot
print("\n[3.3] Creating Marital Status Visualizations...")
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

marital_counts = df['marital'].value_counts()
colors = plt.cm.Set3(np.linspace(0, 1, len(marital_counts)))
axes[0].pie(marital_counts.values, labels=marital_counts.index, 
            autopct='%1.1f%%', colors=colors, startangle=90,
            explode=[0.05]*len(marital_counts))
axes[0].set_title('Marital Status - Pie Chart', fontweight='bold')

sns.countplot(data=df, x='marital', ax=axes[1], 
              palette='pastel', edgecolor='black')
axes[1].set_title('Marital Status - Count Plot', fontweight='bold')
axes[1].tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig('figures/marital_status.png', dpi=300, bbox_inches='tight')
plt.show()

# =============================================================================
# 4. BIVARIATE ANALYSIS
# =============================================================================
print("\n" + "=" * 60)
print("SECTION 4: BIVARIATE ANALYSIS")
print("=" * 60)

# 4.1 Income by Gender
print("\n[4.1] Creating Income by Gender Box Plot...")
plt.figure(figsize=(10, 6))
sns.boxplot(data=df, x='sex', y='income', palette='Set1')
plt.title('Income Distribution by Gender', fontsize=14, fontweight='bold')
plt.xlabel('Gender')
plt.ylabel('Income ($)')

means = df.groupby('sex')['income'].mean()
plt.scatter(range(len(means)), means.values, color='red', 
            s=100, zorder=10, marker='*', label='Mean')
plt.legend()
plt.tight_layout()
plt.savefig('figures/income_by_gender.png', dpi=300, bbox_inches='tight')
plt.show()

print("\nIncome Statistics by Gender:")
print(df.groupby('sex')['income'].describe())

# 4.2 Income by Education Level
print("\n[4.2] Creating Income by Education Violin Plot...")
plt.figure(figsize=(12, 7))
sns.violinplot(data=df, x='degree', y='income', 
               palette='coolwarm', inner='box')
plt.title('Income Distribution by Education Level', 
          fontsize=14, fontweight='bold')
plt.xlabel('Education Level')
plt.ylabel('Income ($)')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('figures/income_by_education.png', dpi=300, bbox_inches='tight')
plt.show()

print("\nIncome Statistics by Education:")
print(df.groupby('degree')['income'].agg(['mean', 'median', 'std']))

# 4.3 Age vs Income - Scatter Plot with Trend
print("\n[4.3] Creating Age vs Income Scatter Plot...")
plt.figure(figsize=(10, 6))
sns.regplot(data=df, x='age', y='income', scatter_kws={'alpha':0.3}, 
            line_kws={'color':'red', 'linewidth':2})
plt.title('Age vs Income Relationship', fontsize=14, fontweight='bold')
plt.xlabel('Age (years)')
plt.ylabel('Income ($)')

corr_age_income = df['age'].corr(df['income'])
plt.text(0.05, 0.95, f'Correlation: {corr_age_income:.3f}', 
         transform=plt.gca().transAxes, fontsize=12,
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
plt.tight_layout()
plt.savefig('figures/age_income_scatter.png', dpi=300, bbox_inches='tight')
plt.show()

# 4.4 Hours Worked vs Income - Hexbin Plot
print("\n[4.4] Creating Hours Worked vs Income Hexbin Plot...")
plt.figure(figsize=(10, 6))
plt.hexbin(df['hrswrk'], df['income'], gridsize=30, 
           cmap='Blues', mincnt=1)
plt.colorbar(label='Count')
plt.title('Hours Worked vs Income (Hexbin)', 
          fontsize=14, fontweight='bold')
plt.xlabel('Hours per Week')
plt.ylabel('Income ($)')

sns.regplot(data=df, x='hrswrk', y='income', scatter=False, 
            color='red', linewidth=2)
plt.tight_layout()
plt.savefig('figures/hrswrk_income_hexbin.png', dpi=300, bbox_inches='tight')
plt.show()

# =============================================================================
# 5. MULTIVARIATE ANALYSIS
# =============================================================================
print("\n" + "=" * 60)
print("SECTION 5: MULTIVARIATE ANALYSIS")
print("=" * 60)

# 5.1 Pair Plot - Continuous Variables
print("\n[5.1] Creating Pair Plot for Continuous Variables...")
cols_to_plot = ['age', 'height', 'weight', 'hrswrk', 'income']
pair_plot = sns.pairplot(df[cols_to_plot].dropna(), diag_kind='kde', 
             plot_kws={'alpha':0.5}, corner=True)
pair_plot.fig.suptitle('Pair Plot - Continuous Variables', 
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('figures/pairplot_continuous.png', dpi=300, bbox_inches='tight')
plt.show()

# 5.2 Pair Plot with Categorical Hue
print("\n[5.2] Creating Pair Plot by Gender...")
cols_subset = ['age', 'income', 'hrswrk', 'weight']
pair_plot_hue = sns.pairplot(df, vars=cols_subset, hue='sex', 
                 plot_kws={'alpha':0.6}, diag_kind='hist',
                 palette='Set1')
pair_plot_hue.fig.suptitle('Pair Plot by Gender', 
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('figures/pairplot_by_gender.png', dpi=300, bbox_inches='tight')
plt.show()

# 5.3 Correlation Heatmap
print("\n[5.3] Creating Correlation Heatmap...")
plt.figure(figsize=(10, 8))
numeric_cols = ['age', 'height', 'weight', 'hrswrk', 'income']
corr_matrix = df[numeric_cols].corr()

sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', 
            center=0, square=True, linewidths=1,
            fmt='.3f', cbar_kws={"shrink": .8})
plt.title('Correlation Matrix - Continuous Variables', 
          fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/correlation_heatmap.png', dpi=300, bbox_inches='tight')
plt.show()

# =============================================================================
# 6. COMPARATIVE ANALYSIS
# =============================================================================
print("\n" + "=" * 60)
print("SECTION 6: COMPARATIVE ANALYSIS")
print("=" * 60)

# 6.1 Income by Gender and Education (Grouped Bar)
print("\n[6.1] Creating Income by Education and Gender Bar Plot...")
plt.figure(figsize=(12, 7))
pivot_data = df.groupby(['degree', 'sex'])['income'].mean().unstack()
pivot_data.plot(kind='bar', ax=plt.gca(), 
                colormap='Set2', edgecolor='black',
                width=0.8)
plt.title('Average Income by Education and Gender', 
          fontsize=14, fontweight='bold')
plt.xlabel('Education Level')
plt.ylabel('Average Income ($)')
plt.xticks(rotation=45, ha='right')
plt.legend(title='Gender')
plt.tight_layout()
plt.savefig('figures/income_education_gender.png', dpi=300, bbox_inches='tight')
plt.show()

# 6.2 Stacked Bar: Marital Status by Gender
print("\n[6.2] Creating Marital Status by Gender Stacked Bar...")
plt.figure(figsize=(10, 6))
marital_gender = pd.crosstab(df['sex'], df['marital'])
marital_gender.plot(kind='bar', stacked=True, 
                    colormap='Pastel1', ax=plt.gca(),
                    edgecolor='black', linewidth=0.5)
plt.title('Marital Status Distribution by Gender', 
          fontsize=14, fontweight='bold')
plt.xlabel('Gender')
plt.ylabel('Count')
plt.xticks(rotation=0)
plt.legend(title='Marital Status', bbox_to_anchor=(1.05, 1))
plt.tight_layout()
plt.savefig('figures/marital_by_gender_stacked.png', dpi=300, bbox_inches='tight')
plt.show()

# 6.3 Age Distribution by Marital Status
print("\n[6.3] Creating Age by Marital Status Box Plot...")
plt.figure(figsize=(12, 7))
sns.boxplot(data=df, x='marital', y='age', 
            palette='Set3', order=df['marital'].value_counts().index)
plt.title('Age Distribution by Marital Status', 
          fontsize=14, fontweight='bold')
plt.xlabel('Marital Status')
plt.ylabel('Age (years)')
plt.xticks(rotation=45, ha='right')

sns.pointplot(data=df, x='marital', y='age', 
              color='red', markers='*', scale=1.5, capsize=0.1)
plt.tight_layout()
plt.savefig('figures/age_by_marital.png', dpi=300, bbox_inches='tight')
plt.show()

# =============================================================================
# 7. ADVANCED VISUALIZATIONS
# =============================================================================
print("\n" + "=" * 60)
print("SECTION 7: ADVANCED VISUALIZATIONS")
print("=" * 60)

# 7.1 Faceted Income Distribution by Gender
print("\n[7.1] Creating Faceted Income Distribution...")
g = sns.FacetGrid(df, col='sex', height=5, aspect=1.2)
g.map_dataframe(sns.histplot, x='income', bins=40, 
                kde=True, color='steelblue')
g.set_axis_labels('Income ($)', 'Frequency')
g.set_titles('Gender: {col_name}')
plt.suptitle('Income Distribution by Gender', 
             y=1.03, fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/income_faceted_gender.png', dpi=300, bbox_inches='tight')
plt.show()

# 7.2 Age-Income by Education (LM Plot Facets)
print("\n[7.2] Creating Age-Income by Education LM Plot...")
g = sns.lmplot(data=df, x='age', y='income', 
               col='degree', col_wrap=3,
               scatter_kws={'alpha':0.4, 's':20},
               line_kws={'color':'red', 'linewidth':2},
               height=4, aspect=1.2)
g.set_axis_labels('Age', 'Income ($)')
g.set_titles('Education: {col_name}')
plt.suptitle('Age vs Income by Education Level', 
             y=1.02, fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/age_income_by_education.png', dpi=300, bbox_inches='tight')
plt.show()

# 7.3 KDE Plots - Income by Education
print("\n[7.3] Creating Income KDE by Education...")
plt.figure(figsize=(10, 6))
for degree in df['degree'].unique():
    subset = df[df['degree'] == degree]['income']
    sns.kdeplot(subset, label=degree, linewidth=2)

plt.title('Income Density by Education Level', 
          fontsize=14, fontweight='bold')
plt.xlabel('Income ($)')
plt.ylabel('Density')
plt.legend(title='Education', bbox_to_anchor=(1.05, 1))
plt.tight_layout()
plt.savefig('figures/income_kde_by_education.png', dpi=300, bbox_inches='tight')
plt.show()

# 7.4 Ridge Plot - Weight by Gender
print("\n[7.4] Creating Weight Ridge Plot by Gender...")
plt.figure(figsize=(10, 8))
sns.kdeplot(data=df, x='weight', y='sex', 
            fill=True, common_norm=False, 
            palette='viridis', alpha=0.7)
plt.title('Weight Distribution by Gender - Ridge Plot', 
          fontsize=14, fontweight='bold')
plt.xlabel('Weight (lbs)')
plt.ylabel('Gender')
plt.tight_layout()
plt.savefig('figures/weight_ridge_gender.png', dpi=300, bbox_inches='tight')
plt.show()

# =============================================================================
# 8. CORRELATION & STATISTICAL ANALYSIS
# =============================================================================
print("\n" + "=" * 60)
print("SECTION 8: CORRELATION & STATISTICAL ANALYSIS")
print("=" * 60)

# 8.1 Scatter Matrix with Correlations
print("\n[8.1] Creating Scatter Matrix with Correlations...")
cols = ['age', 'height', 'weight', 'hrswrk', 'income']
axes = scatter_matrix(df[cols].dropna(), alpha=0.4, 
                      figsize=(12, 12), diagonal='kde')

# Add correlation annotations (simplified for display)
plt.suptitle('Scatter Matrix with Correlations', 
             y=0.95, fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/scatter_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

# 8.2 Partial Correlation: Income vs Hours (controlling for Age)
print("\n[8.2] Computing Partial Correlation (Income vs Hours, controlling for Age)...")
slope, intercept, r_value, p_value, std_err = \
    stats.linregress(df['age'].dropna(), df['income'].dropna())
income_residuals = df['income'] - (intercept + slope * df['age'])

slope2, intercept2, r_value2, p_value2, std_err2 = \
    stats.linregress(df['age'].dropna(), df['hrswrk'].dropna())
hrswrk_residuals = df['hrswrk'] - (intercept2 + slope2 * df['age'])

plt.figure(figsize=(10, 6))
plt.scatter(hrswrk_residuals, income_residuals, alpha=0.5)
plt.axhline(0, color='red', linestyle='--', alpha=0.5)
plt.axvline(0, color='red', linestyle='--', alpha=0.5)
plt.title('Income vs Hours Worked (Controlling for Age)', 
          fontsize=14, fontweight='bold')
plt.xlabel('Hours Worked Residuals')
plt.ylabel('Income Residuals')
plt.tight_layout()
plt.savefig('figures/partial_correlation.png', dpi=300, bbox_inches='tight')
plt.show()

# Calculate partial correlation
partial_corr = stats.pearsonr(income_residuals.dropna(), hrswrk_residuals.dropna())
print(f"Partial Correlation (Income-Hours | Age): {partial_corr[0]:.3f}, p={partial_corr[1]:.4f}")

# 8.3 Correlation with Significance Testing
print("\n[8.3] Computing Correlation Matrix with P-values...")
from scipy.stats import pearsonr

corr_matrix_sig = pd.DataFrame(index=cols, columns=cols)
pval_matrix = pd.DataFrame(index=cols, columns=cols)

for i in cols:
    for j in cols:
        if i == j:
            corr_matrix_sig.loc[i, j] = '1.000'
            pval_matrix.loc[i, j] = '0.000'
        else:
            valid_data = df[[i, j]].dropna()
            if len(valid_data) > 2:
                corr, pval = pearsonr(valid_data[i], valid_data[j])
                corr_matrix_sig.loc[i, j] = f'{corr:.3f}'
                pval_matrix.loc[i, j] = f'{pval:.3f}'
            else:
                corr_matrix_sig.loc[i, j] = 'N/A'
                pval_matrix.loc[i, j] = 'N/A'

print("\nCorrelation Coefficients:")
print(corr_matrix_sig)
print("\nP-values:")
print(pval_matrix)

# =============================================================================
# 9. DERIVED VARIABLES & SPECIAL ANALYSES
# =============================================================================
print("\n" + "=" * 60)
print("SECTION 9: DERIVED VARIABLES & SPECIAL ANALYSES")
print("=" * 60)

# 9.1 BMI Calculation and Visualization
print("\n[9.1] Calculating BMI and Creating Visualizations...")
df['BMI'] = (df['weight'] * 0.453592) / ((df['height'] * 0.0254) ** 2)

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.histplot(df['BMI'], bins=30, kde=True, color='teal')
plt.title('BMI Distribution', fontweight='bold')
plt.axvline(df['BMI'].mean(), color='red', linestyle='--', 
            label=f'Mean: {df["BMI"].mean():.1f}')
plt.legend()

plt.subplot(1, 2, 2)
sns.boxplot(x='sex', y='BMI', data=df, palette='Set2')
plt.title('BMI by Gender', fontweight='bold')
plt.tight_layout()
plt.savefig('figures/bmi_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# 9.2 Income vs BMI Relationship
print("\n[9.2] Creating Income vs BMI Scatter Plot...")
plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x='BMI', y='income', 
                hue='sex', alpha=0.6, s=60)
plt.title('Income vs BMI', fontsize=14, fontweight='bold')
plt.xlabel('Body Mass Index (BMI)')
plt.ylabel('Income ($)')

# Add BMI category reference lines
plt.axvline(18.5, color='green', linestyle=':', alpha=0.5)
plt.axvline(25, color='orange', linestyle=':', alpha=0.5)
plt.axvline(30, color='red', linestyle=':', alpha=0.5)
plt.text(16, df['income'].max()*0.9, 'Underweight', rotation=90, fontsize=8)
plt.text(22, df['income'].max()*0.9, 'Normal', rotation=90, fontsize=8)
plt.text(27, df['income'].max()*0.9, 'Overweight', rotation=90, fontsize=8)
plt.text(32, df['income'].max()*0.9, 'Obese', rotation=90, fontsize=8)
plt.legend(bbox_to_anchor=(1.05, 1))
plt.tight_layout()
plt.savefig('figures/income_vs_bmi.png', dpi=300, bbox_inches='tight')
plt.show()

# 9.3 Work Hours Analysis
print("\n[9.3] Creating Work Hours Distribution Analysis...")
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.histplot(df['hrswrk'], bins=40, kde=True, color='coral')
plt.title('Hours Worked per Week Distribution', fontweight='bold')
plt.xlabel('Hours per Week')
plt.axvline(df['hrswrk'].mean(), color='blue', linestyle='--', 
            label=f'Mean: {df["hrswrk"].mean():.1f}')
plt.axvline(40, color='green', linestyle='--', label='Full-time (40h)')
plt.legend()

plt.subplot(1, 2, 2)
sns.boxplot(data=df, x='marital', y='hrswrk', palette='Set3')
plt.title('Work Hours by Marital Status', fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('figures/work_hours_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# 9.4 Age Cohorts Analysis
print("\n[9.4] Creating Age Cohort Income Analysis...")
df['age_group'] = pd.cut(df['age'], bins=[20, 30, 40, 50, 60, 70, 80],
                         labels=['20-29', '30-39', '40-49', 
                                '50-59', '60-69', '70-79'])

plt.figure(figsize=(10, 6))
sns.boxplot(data=df, x='age_group', y='income', 
            palette='coolwarm', order=['20-29', '30-39', '40-49', 
                                       '50-59', '60-69', '70-79'])
plt.title('Income Distribution by Age Cohort', 
          fontsize=14, fontweight='bold')
plt.xlabel('Age Group')
plt.ylabel('Income ($)')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('figures/income_by_age_cohort.png', dpi=300, bbox_inches='tight')
plt.show()

# =============================================================================
# 10. ADVANCED: LORENZ CURVE & GINI COEFFICIENT
# =============================================================================
print("\n" + "=" * 60)
print("SECTION 10: INEQUALITY ANALYSIS (LORENZ CURVE)")
print("=" * 60)

print("\n[10.1] Computing Lorenz Curve and Gini Coefficient...")

def lorenz_curve(data):
    """Compute Lorenz curve for inequality analysis"""
    sorted_data = np.sort(data)
    n = len(sorted_data)
    cumulative_population = np.arange(1, n+1) / n
    cumulative_income = np.cumsum(sorted_data) / np.sum(sorted_data)
    return cumulative_population, cumulative_income

def gini_coefficient(data):
    """Compute Gini coefficient"""
    sorted_data = np.sort(data)
    n = len(sorted_data)
    index = np.arange(1, n+1)
    return (np.sum((2 * index - n - 1) * sorted_data)) / (n * np.sum(sorted_data))

income_clean = df['income'].dropna()
pop, income_cum = lorenz_curve(income_clean)
gini = gini_coefficient(income_clean)

plt.figure(figsize=(8, 8))
plt.plot(pop, pop, 'k--', label='Perfect Equality', linewidth=2)
plt.plot(pop, income_cum, 'b-', label=f'Actual (Gini: {gini:.3f})', linewidth=2)
plt.fill_between(pop, pop, income_cum, alpha=0.3, color='red')
plt.title('Lorenz Curve - Income Inequality', fontsize=14, fontweight='bold')
plt.xlabel('Cumulative Population')
plt.ylabel('Cumulative Income')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figures/lorenz_curve.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"\nGini Coefficient: {gini:.3f}")
print("Interpretation: 0 = perfect equality, 1 = perfect inequality")
print(f"Typical range: 0.3-0.5 for most developed countries")

# =============================================================================
# 11. DISTRIBUTION TESTING: Q-Q PLOTS
# =============================================================================
print("\n" + "=" * 60)
print("SECTION 11: DISTRIBUTION TESTING (Q-Q PLOTS)")
print("=" * 60)

print("\n[11.1] Creating Q-Q Plots for Normality Assessment...")
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
stats.probplot(income_clean, dist="norm", plot=plt)
plt.title('Q-Q Plot: Income', fontweight='bold')
plt.xlabel('Theoretical Quantiles')
plt.ylabel('Sample Quantiles')

plt.subplot(1, 2, 2)
stats.probplot(df['age'].dropna(), dist="norm", plot=plt)
plt.title('Q-Q Plot: Age', fontweight='bold')
plt.xlabel('Theoretical Quantiles')
plt.ylabel('Sample Quantiles')
plt.tight_layout()
plt.savefig('figures/qq_plots.png', dpi=300, bbox_inches='tight')
plt.show()

# Shapiro-Wilk test for normality
print("\nNormality Tests (Shapiro-Wilk):")
for var in ['income', 'age', 'height', 'weight', 'hrswrk']:
    stat, p = stats.shapiro(df[var].dropna())
    print(f"{var:10s}: W={stat:.4f}, p={p:.4f} {'(Not Normal)' if p < 0.05 else '(Normal)'}")

# =============================================================================
# 12. LIFECYCLE PROFILE ANALYSIS
# =============================================================================
print("\n" + "=" * 60)
print("SECTION 12: LIFECYCLE PROFILE ANALYSIS")
print("=" * 60)

print("\n[12.1] Creating Income Lifecycle Profile...")
age_income = df.groupby('age')['income'].agg(['mean', 'median', 'std']).reset_index()

plt.figure(figsize=(12, 6))
plt.plot(age_income['age'], age_income['mean'], 
         'b-', linewidth=2, label='Mean Income')
plt.fill_between(age_income['age'], 
                 age_income['mean'] - age_income['std'],
                 age_income['mean'] + age_income['std'],
                 alpha=0.3, color='blue', label='±1 SD')
plt.plot(age_income['age'], age_income['median'], 
         'r--', linewidth=2, label='Median Income')
plt.title('Income Lifecycle Profile by Age', fontsize=14, fontweight='bold')
plt.xlabel('Age (years)')
plt.ylabel('Income ($)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('figures/income_lifecycle.png', dpi=300, bbox_inches='tight')
plt.show()

# Find peak earning age
peak_age = age_income.loc[age_income['mean'].idxmax(), 'age']
peak_income = age_income['mean'].max()
print(f"\nPeak Earning Age: {peak_age:.0f} years")
print(f"Peak Mean Income: ${peak_income:,.2f}")

# =============================================================================
# 13. SUMMARY STATISTICS EXPORT
# =============================================================================
print("\n" + "=" * 60)
print("SECTION 13: EXPORT SUMMARY STATISTICS")
print("=" * 60)

# Create comprehensive summary
summary_stats = df.describe(include='all')
summary_stats.to_csv('output/summary_statistics.csv')
print("\n✓ Summary statistics exported to 'output/summary_statistics.csv'")

# Correlation matrix export
corr_matrix.to_csv('output/correlation_matrix.csv')
print("✓ Correlation matrix exported to 'output/correlation_matrix.csv'")

# Grouped statistics
grouped_stats = df.groupby('degree')['income'].agg(['count', 'mean', 'median', 'std', 'min', 'max'])
grouped_stats.to_csv('output/income_by_education.csv')
print("✓ Income by education exported to 'output/income_by_education.csv'")

# =============================================================================
# FINAL SUMMARY
# =============================================================================
print("\n" + "=" * 60)
print("ANALYSIS COMPLETE - KEY FINDINGS")
print("=" * 60)

print(f"""
Dataset Overview:
  • Total Records: {len(df):,}
  • Variables: {len(df.columns)}
  • Numeric Variables: {df.select_dtypes(include=[np.number]).shape[1]}
  • Categorical Variables: {df.select_dtypes(include=['object']).shape[1]}

Key Correlations:
  • Height-Weight: {df['height'].corr(df['weight']):.3f}
  • Age-Income: {df['age'].corr(df['income']):.3f}
  • Hours-Income: {df['hrswrk'].corr(df['income']):.3f}

Income Statistics:
  • Mean: ${df['income'].mean():,.2f}
  • Median: ${df['income'].median():,.2f}
  • Std Dev: ${df['income'].std():,.2f}
  • Range: ${df['income'].min():,.2f} - ${df['income'].max():,.2f}

Inequality Measure:
  • Gini Coefficient: {gini:.3f}

Distribution Tests:
  • Income: {'Normal' if stats.shapiro(df['income'].dropna())[1] > 0.05 else 'Non-Normal (Right-Skewed)'}
  • Age: {'Normal' if stats.shapiro(df['age'].dropna())[1] > 0.05 else 'Non-Normal'}

All visualizations saved to 'figures/' directory.
All data exports saved to 'output/' directory.
""")

print("=" * 60)
print("Thank you for using this EDA script!")
print("Instructor: Lumumba Wandera Victor")
print("Mediacrest Training College")
print("=" * 60)