import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class ChurnVisualizer:
    def __init__(self):
        self.colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD']
        
    def plot_churn_distribution(self, df):
        """Plot churn distribution"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Pie chart
        churn_counts = df['churn'].value_counts()
        ax1.pie(churn_counts.values, labels=['No Churn', 'Churn'], autopct='%1.1f%%',
                colors=self.colors[:2], startangle=90)
        ax1.set_title('Churn Distribution', fontsize=14, fontweight='bold')
        
        # Bar chart
        sns.countplot(data=df, x='churn', ax=ax2, palette=self.colors[:2])
        ax2.set_title('Churn Count', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Churn')
        ax2.set_ylabel('Count')
        
        # Add count labels
        for i, count in enumerate(churn_counts.values):
            ax2.text(i, count + 50, str(count), ha='center', fontweight='bold')
        
        plt.tight_layout()
        return fig
    
    def plot_demographic_analysis(self, df):
        """Plot demographic analysis by churn"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Age distribution
        sns.histplot(data=df, x='age', hue='churn', multiple='stack', 
                    bins=20, ax=axes[0,0], palette=self.colors[:2])
        axes[0,0].set_title('Age Distribution by Churn', fontweight='bold')
        
        # Income distribution
        sns.boxplot(data=df, x='churn', y='income', ax=axes[0,1], 
                   palette=self.colors[:2])
        axes[0,1].set_title('Income Distribution by Churn', fontweight='bold')
        
        # Tenure distribution
        sns.histplot(data=df, x='tenure_months', hue='churn', multiple='stack',
                    bins=20, ax=axes[1,0], palette=self.colors[:2])
        axes[1,0].set_title('Tenure Distribution by Churn', fontweight='bold')
        
        # Contract type
        contract_churn = pd.crosstab(df['contract_type'], df['churn'])
        contract_churn_pct = contract_churn.div(contract_churn.sum(axis=1), axis=0) * 100
        contract_churn_pct.plot(kind='bar', stacked=True, ax=axes[1,1], 
                               color=self.colors[:2])
        axes[1,1].set_title('Churn Rate by Contract Type', fontweight='bold')
        axes[1,1].set_ylabel('Percentage')
        axes[1,1].legend(title='Churn', labels=['No', 'Yes'])
        
        plt.tight_layout()
        return fig
    
    def plot_service_usage_analysis(self, df):
        """Plot service usage patterns"""
        service_cols = ['phone_service', 'multiple_lines', 'online_security', 
                       'online_backup', 'device_protection', 'tech_support', 
                       'streaming_tv', 'streaming_movies']
        
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        axes = axes.ravel()
        
        for i, service in enumerate(service_cols):
            if i < len(axes):
                service_churn = pd.crosstab(df[service], df['churn'])
                service_churn_pct = service_churn.div(service_churn.sum(axis=1), axis=0) * 100
                service_churn_pct.plot(kind='bar', ax=axes[i], color=self.colors[:2])
                axes[i].set_title(f'{service.replace("_", " ").title()}', fontweight='bold')
                axes[i].set_ylabel('Churn Rate (%)')
                axes[i].legend(['No Churn', 'Churn'])
        
        plt.tight_layout()
        return fig
    
    def plot_financial_analysis(self, df):
        """Plot financial metrics analysis"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Monthly charges distribution
        sns.boxplot(data=df, x='churn', y='monthly_charges', ax=axes[0,0],
                   palette=self.colors[:2])
        axes[0,0].set_title('Monthly Charges by Churn', fontweight='bold')
        
        # Total charges distribution
        sns.boxplot(data=df, x='churn', y='total_charges', ax=axes[0,1],
                   palette=self.colors[:2])
        axes[0,1].set_title('Total Charges by Churn', fontweight='bold')
        
        # Payment method
        payment_churn = pd.crosstab(df['payment_method'], df['churn'])
        payment_churn_pct = payment_churn.div(payment_churn.sum(axis=1), axis=0) * 100
        payment_churn_pct.plot(kind='bar', ax=axes[1,0], color=self.colors[:2])
        axes[1,0].set_title('Churn Rate by Payment Method', fontweight='bold')
        axes[1,0].tick_params(axis='x', rotation=45)
        
        # Late payments
        late_churn = pd.crosstab(df['late_payments'], df['churn'])
        late_churn_pct = late_churn.div(late_churn.sum(axis=1), axis=0) * 100
        late_churn_pct.plot(kind='bar', ax=axes[1,1], color=self.colors[:2])
        axes[1,1].set_title('Churn Rate by Late Payments', fontweight='bold')
        axes[1,1].set_xlabel('Number of Late Payments')
        
        plt.tight_layout()
        return fig
    
    def plot_customer_satisfaction(self, df):
        """Plot customer satisfaction metrics"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # Satisfaction score distribution
        sns.histplot(data=df, x='satisfaction_score', hue='churn', multiple='stack',
                    bins=10, ax=axes[0,0], palette=self.colors[:2])
        axes[0,0].set_title('Satisfaction Score Distribution', fontweight='bold')
        
        # Complaints analysis
        complaint_churn = pd.crosstab(df['complaints_last_6m'], df['churn'])
        complaint_churn_pct = complaint_churn.div(complaint_churn.sum(axis=1), axis=0) * 100
        complaint_churn_pct.plot(kind='bar', ax=axes[0,1], color=self.colors[:2])
        axes[0,1].set_title('Churn Rate by Complaints (Last 6 Months)', fontweight='bold')
        axes[0,1].set_xlabel('Number of Complaints')
        
        # Support tickets
        sns.boxplot(data=df, x='churn', y='support_tickets', ax=axes[1,0],
                   palette=self.colors[:2])
        axes[1,0].set_title('Support Tickets by Churn', fontweight='bold')
        
        # Risk score (check if column exists)
        if 'risk_score' in df.columns:
            sns.histplot(data=df, x='risk_score', hue='churn', multiple='stack',
                        bins=20, ax=axes[1,1], palette=self.colors[:2])
            axes[1,1].set_title('Risk Score Distribution', fontweight='bold')
        else:
            axes[1,1].text(0.5, 0.5, 'Risk Score\nNot Available', 
                          ha='center', va='center', transform=axes[1,1].transAxes,
                          fontsize=12)
            axes[1,1].set_title('Risk Score Distribution', fontweight='bold')
        
        plt.tight_layout()
        return fig
    
    def plot_model_performance(self, performance_df):
        """Create interactive model performance comparison"""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Accuracy', 'Precision', 'Recall', 'F1 Score'),
            specs=[[{"type": "bar"}, {"type": "bar"}],
                   [{"type": "bar"}, {"type": "bar"}]]
        )
        
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
        positions = [(1,1), (1,2), (2,1), (2,2)]
        
        for metric, (row, col) in zip(metrics, positions):
            fig.add_trace(
                go.Bar(
                    x=performance_df['Model'],
                    y=performance_df[metric],
                    name=metric,
                    marker_color=self.colors[metrics.index(metric)],
                    text=performance_df[metric].round(4),
                    textposition='auto',
                ),
                row=row, col=col
            )
        
        fig.update_layout(
            title_text="Model Performance Comparison",
            showlegend=False,
            height=600
        )
        
        return fig
    
    def plot_feature_importance(self, feature_importance_df, top_n=15):
        """Plot feature importance"""
        fig = px.bar(
            feature_importance_df.head(top_n),
            x='importance',
            y='feature',
            orientation='h',
            title=f'Top {top_n} Feature Importance',
            color='importance',
            color_continuous_scale='viridis'
        )
        
        fig.update_layout(
            yaxis={'categoryorder': 'total ascending'},
            height=max(400, top_n * 30)
        )
        
        return fig
    
    def create_correlation_heatmap(self, df):
        """Create correlation heatmap"""
        # Select numerical columns
        numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns
        corr_matrix = df[numerical_cols].corr()
        
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Create mask for upper triangle
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        
        # Plot heatmap
        sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
                   square=True, ax=ax, fmt='.2f')
        ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        return fig
    
    def save_all_plots(self, df, performance_df, feature_importance_df, save_dir='plots'):
        """Generate and save all visualization plots"""
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        print("Generating visualizations...")
        
        # Static plots
        plots = [
            (self.plot_churn_distribution(df), 'churn_distribution.png'),
            (self.plot_demographic_analysis(df), 'demographic_analysis.png'),
            (self.plot_service_usage_analysis(df), 'service_usage_analysis.png'),
            (self.plot_financial_analysis(df), 'financial_analysis.png'),
            (self.plot_customer_satisfaction(df), 'customer_satisfaction.png'),
            (self.create_correlation_heatmap(df), 'correlation_heatmap.png')
        ]
        
        for fig, filename in plots:
            fig.savefig(f'{save_dir}/{filename}', dpi=300, bbox_inches='tight')
            plt.close(fig)
            print(f"✓ Saved {filename}")
        
        # Interactive plots
        interactive_plots = [
            (self.plot_model_performance(performance_df), 'model_performance.html'),
            (self.plot_feature_importance(feature_importance_df), 'feature_importance.html')
        ]
        
        for fig, filename in interactive_plots:
            fig.write_html(f'{save_dir}/{filename}')
            print(f"✓ Saved {filename}")
        
        print(f"All plots saved to {save_dir}/ directory")

if __name__ == "__main__":
    # Test visualizations
    import pandas as pd
    
    # Load data
    df = pd.read_csv('data/customer_churn.csv')
    performance_df = pd.read_csv('results/model_performance.csv')
    feature_importance_df = pd.read_csv('results/feature_importance.csv')
    
    # Create visualizations
    visualizer = ChurnVisualizer()
    visualizer.save_all_plots(df, performance_df, feature_importance_df)
