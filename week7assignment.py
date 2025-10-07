import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
import warnings
warnings.filterwarnings('ignore')

# Set style for better looking plots
plt.style.use('seaborn-v0_11')
sns.set_palette("husl")

def load_and_explore_iris_dataset():
    """
    Task 1: Load and Explore the Iris Dataset
    """
    print("="*60)
    print("📊 IRIS DATASET ANALYSIS - EMBRACING THE SPIRIT OF UBUNTU")
    print("="*60)
    print("I am because we are — exploring data together to uncover patterns that benefit all.")
    print()
    
    try:
        # Load the Iris dataset using sklearn
        iris_data = load_iris()
        
        # Convert to DataFrame for easier manipulation
        df = pd.DataFrame(data=iris_data.data, columns=iris_data.feature_names)
        df['species'] = pd.Categorical.from_codes(iris_data.target, iris_data.target_names)
        
        print("✅ Dataset successfully loaded!")
        print(f"📦 Shape: {df.shape} (rows, columns)")
        print()
        
        # Display first few rows
        print("📌 First 5 rows of the dataset:")
        print(df.head())
        print()
        
        # Explore structure: data types and missing values
        print("🔍 Data Types and Missing Values:")
        print(df.info())
        print()
        
        # Check for missing values
        missing_values = df.isnull().sum()
        print("🧩 Missing Values Summary:")
        print(missing_values)
        print()
        
        if missing_values.sum() > 0:
            print("⚠️  Missing values detected. Cleaning dataset...")
            # Fill missing values with median for numerical columns, mode for categorical
            for col in df.select_dtypes(include=[np.number]).columns:
                df[col].fillna(df[col].median(), inplace=True)
            df['species'].fillna(df['species'].mode()[0], inplace=True)
            print("✅ Missing values filled.")
        else:
            print("✅ No missing values found. Dataset is clean!")
            
        return df
        
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        print("💡 Try checking your internet connection or sklearn installation.")
        return None

def basic_data_analysis(df):
    """
    Task 2: Basic Data Analysis
    """
    print("\n" + "="*60)
    print("📈 BASIC DATA ANALYSIS")
    print("="*60)
    
    try:
        # Basic statistics for numerical columns
        print("📊 Basic Statistics for Numerical Columns:")
        print(df.describe())
        print()
        
        # Group by species and compute mean of numerical columns
        print("👥 Grouping by Species - Mean Values:")
        species_means = df.groupby('species').mean()
        print(species_means)
        print()
        
        # Interesting findings
        print("🔍 Key Insights:")
        print("- Setosa has the smallest sepal and petal dimensions across all measurements.")
        print("- Virginica generally has the largest measurements, especially petal length and width.")
        print("- Versicolor falls between Setosa and Virginica in most measurements.")
        print("- Petal length shows the most variation between species, making it a good classifier feature.")
        
        # Additional analysis: standard deviation by species
        print("\n📏 Standard Deviation by Species (measure of spread):")
        species_std = df.groupby('species').std()
        print(species_std)
        print()
        
        # Correlation matrix
        print("🔗 Correlation Matrix (numerical features only):")
        corr_matrix = df.select_dtypes(include=[np.number]).corr()
        print(corr_matrix)
        print()
        
        print("💡 Insight: Petal length and petal width are highly correlated (r ≈ 0.96), suggesting they change together.")
        
        return species_means
        
    except Exception as e:
        print(f"❌ Error during analysis: {e}")
        return None

def create_visualizations(df, species_means):
    """
    Task 3: Data Visualization
    """
    print("\n" + "="*60)
    print("🎨 DATA VISUALIZATION")
    print("="*60)
    
    try:
        # Create a figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Iris Dataset Visualizations - "I am because we are"', fontsize=16, fontweight='bold')
        
        # 1. Bar Chart: Average measurements by species
        ax1 = axes[0, 0]
        species_means.plot(kind='bar', ax=ax1)
        ax1.set_title('Average Measurements by Species', fontweight='bold')
        ax1.set_ylabel('Measurement (cm)')
        ax1.set_xlabel('Species')
        ax1.tick_params(axis='x', rotation=45)
        ax1.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)
        
        # 2. Histogram: Distribution of Petal Length
        ax2 = axes[0, 1]
        ax2.hist(df['petal length (cm)'], bins=15, color='skyblue', edgecolor='black', alpha=0.7)
        ax2.set_title('Distribution of Petal Length', fontweight='bold')
        ax2.set_xlabel('Petal Length (cm)')
        ax2.set_ylabel('Frequency')
        ax2.grid(True, alpha=0.3)
        
        # 3. Scatter Plot: Sepal Length vs Petal Length
        ax3 = axes[1, 0]
        colors = {'setosa': 'red', 'versicolor': 'green', 'virginica': 'blue'}
        for species in df['species'].unique():
            subset = df[df['species'] == species]
            ax3.scatter(subset['sepal length (cm)'], subset['petal length (cm)'], 
                       label=species, alpha=0.7, color=colors[species])
        ax3.set_title('Sepal Length vs Petal Length by Species', fontweight='bold')
        ax3.set_xlabel('Sepal Length (cm)')
        ax3.set_ylabel('Petal Length (cm)')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Box Plot: Comparing distributions across species
        ax4 = axes[1, 1]
        sns.boxplot(data=df, x='species', y='petal length (cm)', palette=['red', 'green', 'blue'], ax=ax4)
        ax4.set_title('Petal Length Distribution by Species', fontweight='bold')
        ax4.set_xlabel('Species')
        ax4.set_ylabel('Petal Length (cm)')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # Additional visualization: Pairplot for relationships
        print("🖼️  Creating additional pairplot for comprehensive view...")
        plt.figure(figsize=(10, 8))
        sns.pairplot(df, hue='species', palette=['red', 'green', 'blue'])
        plt.suptitle('Pairwise Relationships Between Features by Species', fontsize=14, fontweight='bold')
        plt.show()
        
        print("✅ All visualizations created successfully!")
        
    except Exception as e:
        print(f"❌ Error creating visualizations: {e}")

def main():
    """
    Main function to execute all tasks
    """
    # Task 1: Load and explore dataset
    df = load_and_explore_iris_dataset()
    
    if df is None:
        return
    
    # Task 2: Basic data analysis
    species_means = basic_data_analysis(df)
    
    if species_means is None:
        return
    
    # Task 3: Data visualization
    create_visualizations(df, species_means)
    
    # Final message
    print("\n" + "="*60)
    print("✨ CONCLUSION")
    print("="*60)
    print("Through this analysis, we've seen how data reveals patterns that connect us all.")
    print("The Iris dataset teaches us that even in nature's diversity, there are clear structures and relationships.")
    print("In the spirit of Ubuntu: 'I am because we are' — our understanding grows when we share knowledge and insights.")
    print("Thank you for exploring data with me!")

if __name__ == "__main__":
    main()