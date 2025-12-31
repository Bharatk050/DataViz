"""
LLM-Powered Dynamic Visualization Generator
Creates beautiful, insightful visualizations based on AI analysis.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
import warnings
import requests
from dotenv import load_dotenv

load_dotenv()
warnings.filterwarnings('ignore')

# =============================================================================
# STYLE CONFIGURATION - Modern Teal & Coral Theme
# =============================================================================
COLORS = ['#0d9488', '#f97316', '#8b5cf6', '#ec4899', '#06b6d4', '#84cc16', '#f43f5e', '#6366f1']

# Set matplotlib style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'figure.facecolor': '#0f172a',
    'axes.facecolor': '#1e293b',
    'axes.edgecolor': '#334155',
    'axes.labelcolor': '#e2e8f0',
    'axes.titlecolor': '#f8fafc',
    'xtick.color': '#94a3b8',
    'ytick.color': '#94a3b8',
    'text.color': '#e2e8f0',
    'grid.color': '#334155',
    'grid.alpha': 0.3,
    'font.family': 'sans-serif',
    'font.size': 10,
    'axes.titlesize': 14,
    'axes.labelsize': 11,
})


def format_number(value, is_currency=False):
    """Format large numbers for readability."""
    if pd.isna(value):
        return 'N/A'
    try:
        if abs(value) >= 1_000_000:
            formatted = f'{value/1_000_000:.1f}M'
        elif abs(value) >= 1_000:
            formatted = f'{value/1_000:.1f}K'
        else:
            formatted = f'{value:.1f}'
        return f'${formatted}' if is_currency else formatted
    except:
        return str(value)


def get_comprehensive_data_profile(data: pd.DataFrame) -> str:
    """Generate a detailed data profile for LLM to analyze."""
    
    profile = []
    profile.append("=" * 70)
    profile.append("COMPREHENSIVE DATA PROFILE FOR LLM ANALYSIS")
    profile.append("=" * 70)
    
    # 1. Basic Info
    profile.append(f"\n[1] DATASET OVERVIEW")
    profile.append(f"    Rows: {data.shape[0]}, Columns: {data.shape[1]}")
    
    # 2. Column Details
    profile.append(f"\n[2] COLUMN INFORMATION")
    for col in data.columns:
        dtype = str(data[col].dtype)
        null_count = data[col].isnull().sum()
        unique = data[col].nunique()
        profile.append(f"    - {col}: type={dtype}, nulls={null_count}, unique={unique}")
    
    # 3. Numeric Analysis
    numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    profile.append(f"\n[3] NUMERIC COLUMNS ({len(numeric_cols)}): {', '.join(numeric_cols[:8])}")
    for col in numeric_cols[:6]:
        stats = data[col].describe()
        profile.append(f"    {col}: min={stats['min']:.2f}, max={stats['max']:.2f}, mean={stats['mean']:.2f}")
    
    # 4. Categorical Analysis
    cat_cols = data.select_dtypes(include=['object', 'category']).columns.tolist()
    profile.append(f"\n[4] CATEGORICAL COLUMNS ({len(cat_cols)}): {', '.join(cat_cols[:8])}")
    for col in cat_cols[:6]:
        unique_count = data[col].nunique()
        top_vals = data[col].value_counts().head(3).index.tolist()
        profile.append(f"    {col}: {unique_count} unique, top: {', '.join(str(v) for v in top_vals)}")
    
    # 5. Date Analysis
    date_cols = data.select_dtypes(include=['datetime64']).columns.tolist()
    if date_cols:
        profile.append(f"\n[5] DATE COLUMNS: {', '.join(date_cols)}")
        for col in date_cols:
            profile.append(f"    {col}: {data[col].min().date()} to {data[col].max().date()}")
    
    return "\n".join(profile)


def get_llm_visualization_plan(data_profile: str, api_key: str = None) -> tuple:
    """LLM analyzes data and creates a visualization plan."""
    
    api_key = api_key or os.environ.get('GROQ_API_KEY')
    
    if not api_key:
        return None, "No API key provided. Please enter your Groq API key."
    
    try:
        prompt = f"""You are an expert data visualization specialist. Analyze this data and recommend visualizations.

{data_profile}

Create 6-8 visualizations. Return ONLY valid JSON:

{{
    "data_insights": [
        "Key insight 1 about the data",
        "Key insight 2 about patterns",
        "Key insight 3 about relationships"
    ],
    "recommended_visualizations": [
        {{
            "type": "bar",
            "title": "Chart title",
            "x_column": "exact_column_name",
            "y_column": "exact_numeric_column",
            "aggregation": "sum",
            "reason": "Why this chart is useful"
        }}
    ]
}}

RULES:
1. Use EXACT column names from above (copy-paste them)
2. For bar/boxplot: x_column must be categorical, y_column must be numeric
3. For histogram: use only numeric column as x_column
4. For pie: x_column is categorical, y_column is numeric (for aggregation)
5. For line: x_column should be a date column if available
6. For heatmap: no columns needed, shows correlations
7. For scatter: both x_column and y_column must be numeric
8. aggregation can be: sum, mean, count, median

Chart types: bar, pie, line, histogram, boxplot, heatmap, scatter

Return ONLY JSON."""

        response = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            },
            json={
                "model": "llama-3.1-8b-instant",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.3,
                "max_tokens": 2500
            },
            timeout=60
        )
        
        if response.status_code != 200:
            error_data = response.json() if response.text else {}
            error_msg = error_data.get('error', {}).get('message', response.text)
            if response.status_code == 401:
                return None, "Invalid API key. Please check your Groq API key."
            elif response.status_code == 429:
                return None, "Rate limit exceeded. Please wait and try again."
            else:
                return None, f"API Error ({response.status_code}): {error_msg}"
        
        result = response.json()
        response_text = result['choices'][0]['message']['content'].strip()
        
        # Extract JSON
        if "```json" in response_text:
            response_text = response_text.split("```json")[1].split("```")[0]
        elif "```" in response_text:
            response_text = response_text.split("```")[1].split("```")[0]
        
        return json.loads(response_text), None
        
    except json.JSONDecodeError:
        return None, "Failed to parse AI response. Please try again."
    except requests.exceptions.Timeout:
        return None, "Request timed out. Please try again."
    except requests.exceptions.ConnectionError:
        return None, "Network error. Please check your internet connection."
    except Exception as e:
        return None, f"Error: {str(e)}"


def generate_dynamic_visualization(data: pd.DataFrame, viz_config: dict) -> plt.Figure:
    """Generate a visualization. Always returns a valid figure with content."""
    
    viz_type = viz_config.get('type', 'bar').lower().strip()
    title = viz_config.get('title', 'Data Visualization')
    x_col = viz_config.get('x_column', '').strip() if viz_config.get('x_column') else None
    y_col = viz_config.get('y_column', '').strip() if viz_config.get('y_column') else None
    agg = viz_config.get('aggregation', 'sum').lower()
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 6), facecolor='#0f172a')
    ax.set_facecolor('#1e293b')
    
    # Get available columns
    numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = data.select_dtypes(include=['object', 'category']).columns.tolist()
    date_cols = data.select_dtypes(include=['datetime64']).columns.tolist()
    
    # Validate columns - use fallbacks if not found
    if x_col and x_col not in data.columns:
        x_col = cat_cols[0] if cat_cols else (numeric_cols[0] if numeric_cols else None)
    if y_col and y_col not in data.columns:
        y_col = numeric_cols[0] if numeric_cols else None
    
    chart_drawn = False
    
    try:
        # =================================================================
        # BAR CHART
        # =================================================================
        if viz_type == 'bar':
            # Find valid columns
            if not x_col:
                x_col = cat_cols[0] if cat_cols else None
            if not y_col:
                y_col = numeric_cols[0] if numeric_cols else None
            
            if x_col and y_col and x_col in data.columns and y_col in data.columns:
                if agg == 'sum':
                    plot_data = data.groupby(x_col)[y_col].sum()
                elif agg == 'mean':
                    plot_data = data.groupby(x_col)[y_col].mean()
                elif agg == 'count':
                    plot_data = data[x_col].value_counts()
                else:
                    plot_data = data.groupby(x_col)[y_col].median()
                
                plot_data = plot_data.sort_values(ascending=False).head(10)
                
                if len(plot_data) > 0:
                    n = len(plot_data)
                    colors = plt.cm.viridis(np.linspace(0.3, 0.9, n))
                    
                    plot_data = plot_data.sort_values(ascending=True)
                    bars = ax.barh(range(n), plot_data.values, color=colors, height=0.7)
                    ax.set_yticks(range(n))
                    ax.set_yticklabels([str(x)[:25] for x in plot_data.index], fontsize=9)
                    ax.set_xlabel(f'{agg.title()} of {y_col}', color='#e2e8f0')
                    
                    for bar, val in zip(bars, plot_data.values):
                        ax.text(val + plot_data.max() * 0.01, bar.get_y() + bar.get_height()/2,
                               format_number(val), va='center', fontsize=9, color='#94a3b8')
                    chart_drawn = True
        
        # =================================================================
        # PIE CHART
        # =================================================================
        elif viz_type == 'pie':
            if not x_col:
                x_col = cat_cols[0] if cat_cols else None
            
            if x_col and x_col in data.columns:
                if y_col and y_col in data.columns and y_col != x_col:
                    plot_data = data.groupby(x_col)[y_col].sum().sort_values(ascending=False)
                else:
                    plot_data = data[x_col].value_counts()
                
                # Limit slices
                if len(plot_data) > 6:
                    other_val = plot_data[6:].sum()
                    plot_data = plot_data.head(6)
                    if other_val > 0:
                        plot_data['Other'] = other_val
                
                if len(plot_data) > 0:
                    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(plot_data)))
                    wedges, texts, autotexts = ax.pie(
                        plot_data.values, labels=None, autopct='%1.1f%%',
                        colors=colors, startangle=90, pctdistance=0.75,
                        wedgeprops={'edgecolor': '#0f172a', 'linewidth': 2}
                    )
                    for at in autotexts:
                        at.set_color('white')
                        at.set_fontweight('bold')
                    ax.legend(wedges, [str(x)[:20] for x in plot_data.index],
                             loc='center left', bbox_to_anchor=(1, 0.5),
                             fontsize=9, frameon=False, labelcolor='#e2e8f0')
                    ax.axis('equal')
                    chart_drawn = True
        
        # =================================================================
        # LINE CHART
        # =================================================================
        elif viz_type == 'line':
            if not y_col:
                y_col = numeric_cols[0] if numeric_cols else None
            
            # Try with date column first
            if date_cols and y_col and y_col in data.columns:
                date_col = date_cols[0]
                temp = data[[date_col, y_col]].dropna()
                temp = temp.set_index(date_col).sort_index()
                
                if agg == 'sum':
                    plot_data = temp.resample('ME')[y_col].sum()
                else:
                    plot_data = temp.resample('ME')[y_col].mean()
                
                plot_data = plot_data[plot_data > 0].dropna()
                
                if len(plot_data) > 1:
                    ax.plot(plot_data.index, plot_data.values, color='#14b8a6', linewidth=2.5,
                           marker='o', markersize=5, markerfacecolor='#0d9488')
                    ax.fill_between(plot_data.index, plot_data.values, alpha=0.2, color='#14b8a6')
                    ax.set_xlabel('Date', color='#e2e8f0')
                    ax.set_ylabel(f'{agg.title()} of {y_col}', color='#e2e8f0')
                    plt.xticks(rotation=45, ha='right')
                    chart_drawn = True
            
            # Fallback: line chart of numeric values
            if not chart_drawn and y_col and y_col in data.columns:
                values = data[y_col].dropna().head(50)
                if len(values) > 1:
                    ax.plot(range(len(values)), values.values, color='#14b8a6', linewidth=2)
                    ax.fill_between(range(len(values)), values.values, alpha=0.2, color='#14b8a6')
                    ax.set_xlabel('Index', color='#e2e8f0')
                    ax.set_ylabel(y_col, color='#e2e8f0')
                    chart_drawn = True
        
        # =================================================================
        # HISTOGRAM
        # =================================================================
        elif viz_type == 'histogram':
            col = x_col if x_col and x_col in data.columns else (y_col if y_col and y_col in data.columns else None)
            if not col and numeric_cols:
                col = numeric_cols[0]
            
            if col and col in data.columns:
                values = data[col].dropna()
                if len(values) > 0:
                    n, bins, patches = ax.hist(values, bins=30, color='#0d9488', edgecolor='#1e293b', alpha=0.8)
                    
                    # Color gradient
                    cm = plt.cm.viridis
                    for i, p in enumerate(patches):
                        p.set_facecolor(cm(0.3 + 0.6 * i / len(patches)))
                    
                    mean_val = values.mean()
                    median_val = values.median()
                    ax.axvline(mean_val, color='#f97316', linestyle='--', linewidth=2, label=f'Mean: {format_number(mean_val)}')
                    ax.axvline(median_val, color='#ec4899', linestyle='--', linewidth=2, label=f'Median: {format_number(median_val)}')
                    ax.legend(frameon=False, labelcolor='#e2e8f0')
                    ax.set_xlabel(col, color='#e2e8f0')
                    ax.set_ylabel('Frequency', color='#e2e8f0')
                    chart_drawn = True
        
        # =================================================================
        # BOXPLOT
        # =================================================================
        elif viz_type == 'boxplot':
            if not x_col and cat_cols:
                x_col = cat_cols[0]
            if not y_col and numeric_cols:
                y_col = numeric_cols[0]
            
            if x_col and y_col and x_col in data.columns and y_col in data.columns:
                top_cats = data[x_col].value_counts().head(6).index.tolist()
                plot_df = data[data[x_col].isin(top_cats)]
                
                if len(plot_df) > 0:
                    box_data = [plot_df[plot_df[x_col] == cat][y_col].dropna().values for cat in top_cats]
                    box_data = [d for d in box_data if len(d) > 0]
                    labels = [str(cat)[:15] for cat, d in zip(top_cats, box_data) if len(d) > 0]
                    
                    if box_data:
                        bp = ax.boxplot(box_data, labels=labels, patch_artist=True,
                                       medianprops={'color': '#f97316', 'linewidth': 2})
                        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(bp['boxes'])))
                        for patch, color in zip(bp['boxes'], colors):
                            patch.set_facecolor(color)
                        ax.set_xlabel(x_col, color='#e2e8f0')
                        ax.set_ylabel(y_col, color='#e2e8f0')
                        plt.xticks(rotation=30, ha='right')
                        chart_drawn = True
        
        # =================================================================
        # HEATMAP (Correlation)
        # =================================================================
        elif viz_type == 'heatmap':
            if len(numeric_cols) >= 2:
                corr_cols = numeric_cols[:8]
                corr = data[corr_cols].corr()
                
                im = ax.imshow(corr.values, cmap='RdYlGn', aspect='auto', vmin=-1, vmax=1)
                plt.colorbar(im, ax=ax, shrink=0.8)
                
                ax.set_xticks(range(len(corr_cols)))
                ax.set_yticks(range(len(corr_cols)))
                ax.set_xticklabels([str(x)[:10] for x in corr_cols], rotation=45, ha='right', fontsize=8)
                ax.set_yticklabels([str(x)[:10] for x in corr_cols], fontsize=8)
                
                for i in range(len(corr_cols)):
                    for j in range(len(corr_cols)):
                        val = corr.iloc[i, j]
                        color = 'white' if abs(val) > 0.5 else '#1e293b'
                        ax.text(j, i, f'{val:.2f}', ha='center', va='center', color=color, fontsize=8)
                chart_drawn = True
        
        # =================================================================
        # SCATTER PLOT
        # =================================================================
        elif viz_type == 'scatter':
            if not x_col and len(numeric_cols) >= 2:
                x_col = numeric_cols[0]
            if not y_col and len(numeric_cols) >= 2:
                y_col = numeric_cols[1] if numeric_cols[1] != x_col else numeric_cols[0]
            
            if x_col and y_col and x_col in data.columns and y_col in data.columns:
                sample = data[[x_col, y_col]].dropna()
                if len(sample) > 500:
                    sample = sample.sample(500)
                
                if len(sample) > 0:
                    ax.scatter(sample[x_col], sample[y_col], alpha=0.6, color='#14b8a6',
                              s=40, edgecolor='white', linewidth=0.5)
                    
                    # Trend line
                    try:
                        z = np.polyfit(sample[x_col], sample[y_col], 1)
                        p = np.poly1d(z)
                        x_line = np.linspace(sample[x_col].min(), sample[x_col].max(), 100)
                        ax.plot(x_line, p(x_line), '--', color='#f97316', linewidth=2, alpha=0.8)
                    except:
                        pass
                    
                    ax.set_xlabel(x_col, color='#e2e8f0')
                    ax.set_ylabel(y_col, color='#e2e8f0')
                    chart_drawn = True
        
        # =================================================================
        # FALLBACK - If nothing was drawn, show a basic chart
        # =================================================================
        if not chart_drawn:
            # Try bar chart with first categorical and numeric columns
            if cat_cols and numeric_cols:
                x = cat_cols[0]
                y = numeric_cols[0]
                plot_data = data.groupby(x)[y].sum().sort_values(ascending=False).head(10)
                
                if len(plot_data) > 0:
                    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(plot_data)))
                    plot_data = plot_data.sort_values(ascending=True)
                    ax.barh(range(len(plot_data)), plot_data.values, color=colors, height=0.7)
                    ax.set_yticks(range(len(plot_data)))
                    ax.set_yticklabels([str(x)[:25] for x in plot_data.index], fontsize=9)
                    ax.set_xlabel(f'Sum of {y}', color='#e2e8f0')
                    chart_drawn = True
            
            # If still nothing, show histogram of first numeric column
            elif numeric_cols:
                col = numeric_cols[0]
                values = data[col].dropna()
                if len(values) > 0:
                    ax.hist(values, bins=30, color='#0d9488', edgecolor='#1e293b')
                    ax.set_xlabel(col, color='#e2e8f0')
                    ax.set_ylabel('Frequency', color='#e2e8f0')
                    chart_drawn = True
            
            # Last resort: show value counts of first column
            if not chart_drawn:
                col = data.columns[0]
                counts = data[col].value_counts().head(10)
                if len(counts) > 0:
                    counts = counts.sort_values(ascending=True)
                    ax.barh(range(len(counts)), counts.values, color='#0d9488')
                    ax.set_yticks(range(len(counts)))
                    ax.set_yticklabels([str(x)[:25] for x in counts.index], fontsize=9)
                    ax.set_xlabel('Count', color='#e2e8f0')
                    chart_drawn = True
        
        # =================================================================
        # STYLING
        # =================================================================
        ax.set_title(title, fontsize=13, fontweight='bold', color='#f8fafc', pad=15)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#334155')
        ax.spines['bottom'].set_color('#334155')
        ax.tick_params(colors='#94a3b8')
        ax.grid(True, alpha=0.2, color='#334155')
        
    except Exception as e:
        # Error fallback - show message
        ax.text(0.5, 0.5, f'Error generating chart:\n{str(e)[:80]}',
               ha='center', va='center', transform=ax.transAxes,
               fontsize=10, color='#f87171', wrap=True)
        ax.set_title(title, fontsize=13, fontweight='bold', color='#f87171', pad=15)
    
    plt.tight_layout()
    return fig


def generate_all_visualizations(data: pd.DataFrame, api_key: str = None) -> tuple:
    """Generate all LLM-recommended visualizations."""
    profile = get_comprehensive_data_profile(data)
    plan, error = get_llm_visualization_plan(profile, api_key)
    
    if plan is None:
        return [], [], error
    
    visualizations = []
    insights = plan.get('data_insights', [])
    
    for config in plan.get('recommended_visualizations', []):
        try:
            fig = generate_dynamic_visualization(data, config)
            visualizations.append({
                'title': config.get('title', 'Visualization'),
                'figure': fig,
                'reason': config.get('reason', ''),
                'type': config.get('type', 'unknown')
            })
        except Exception as e:
            print(f"Error: {e}")
    
    return visualizations, insights, None
